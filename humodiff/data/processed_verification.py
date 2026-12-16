"""CPU checks against the saved tensors and their original annotated CSV intervals."""

from dataclasses import asdict, replace
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from humodiff.data.annotation import CLASS_IDS, read_json
from humodiff.data.dataloader import create_dataloaders
from humodiff.data.dataset import SPLITS
from humodiff.data.normalization import check_training_statistics, fit_normalization
from humodiff.data.representation import NUM_FEATURES
from humodiff.data.splitting import make_split_manifest, split_segments
from humodiff.data.verification import RECONSTRUCTION_TOLERANCE, check_reconstruction, load_verified_segments
from humodiff.data.windowing import window_segment


def class_counts(labels):
    counts = torch.bincount(labels, minlength=len(CLASS_IDS)).tolist()
    return {name: counts[class_id] for name, class_id in CLASS_IDS.items()}


def inspect_sampling(directory, config, epochs=100):
    """Check the index sampler over repeatable, independently constructed runs."""
    if type(epochs) is not int or epochs < 2:
        raise ValueError("Sampling verification needs at least two epochs")
    report = {}
    for mode in ("standard", "balanced"):
        options = replace(config, train_sampling=mode)
        train, validation = create_dataloaders(directory, options)
        repeat, _ = create_dataloaders(directory, options)
        labels = train.dataset.labels
        n = len(labels)
        accumulated = torch.zeros(len(CLASS_IDS), dtype=torch.int64)
        first_epoch, changed = None, False
        for _ in range(epochs):
            indices = list(train.sampler)
            if len(indices) != n or indices != list(repeat.sampler):
                raise ValueError(f"{mode} sampling is not reproducible at the requested epoch length")
            if mode == "standard" and sorted(indices) != list(range(n)):
                raise ValueError("Standard sampling must visit every train window exactly once per epoch")
            if first_epoch is None:
                first_epoch = indices
            changed |= indices != first_epoch
            accumulated += torch.bincount(labels[indices], minlength=len(CLASS_IDS))

        if not changed:
            raise ValueError(f"{mode} sampling repeats the same order every epoch")
        counts = {name: int(accumulated[class_id]) for name, class_id in CLASS_IDS.items()}
        probabilities = {name: count / (n * epochs) for name, count in counts.items()}
        expected = {name: count / n for name, count in class_counts(labels).items()}
        checks = {}
        if mode == "balanced":
            uniform = 1 / len(CLASS_IDS)
            expected = dict.fromkeys(CLASS_IDS, uniform)
            tolerance = max(0.01, 5 * sqrt(uniform * (1 - uniform) / (n * epochs)))
            error = max(abs(value - uniform) for value in probabilities.values())
            if error > tolerance:
                raise ValueError(f"Balanced sampling frequencies exceed tolerance {tolerance}: {probabilities}")
            checks = {"max_probability_error": error, "probability_tolerance": tolerance}
        report[mode] = {
            "counts": counts, "probabilities": probabilities, "expected_probabilities": expected,
            "same_seed_reproducible": True, "varies_by_epoch": True, "draws_per_epoch": n, **checks,
        }
    return {
        "epochs": epochs, "seed": config.seed, "train_sampling": config.train_sampling,
        "original_distribution": {"train": class_counts(labels), "validation": class_counts(validation.dataset.labels)},
        "training_samplers": report, "counts_measured_before_drop_last": True,
    }


def _validate_batch(motion, labels, count, horizon):
    if (
        motion.shape != (count, horizon, NUM_FEATURES) or motion.dtype != torch.float32
        or labels.shape != (count,) or labels.dtype != torch.int64
    ):
        raise ValueError("Invalid DataLoader batch shapes or dtypes")
    if not np.isfinite(motion.numpy()).all() or not np.isin(labels.numpy(), list(CLASS_IDS.values())).all():
        raise ValueError("Invalid DataLoader batch values or class IDs")


def _check_batches(loader):
    dataset = loader.dataset
    count = len(dataset)
    is_validation = dataset.split == "validation"
    if is_validation and (not isinstance(loader.sampler, SequentialSampler) or loader.drop_last):
        raise ValueError("Validation must use sequential sampling and retain its final batch")
    seen, motion_shapes, label_shapes, labels = 0, [], [], []
    for motion, classes in loader:
        _validate_batch(motion, classes, min(loader.batch_size, count - seen), dataset.horizon)
        if is_validation:
            expected = torch.stack([dataset[index][0] for index in range(seen, seen + len(motion))])
            if not np.array_equal(motion.numpy(), expected.numpy()):
                raise ValueError("Validation batches do not follow dataset order")
        seen += len(motion)
        motion_shapes.append(list(motion.shape))
        label_shapes.append(list(classes.shape))
        labels.append(classes)
    expected_seen = count - (count % loader.batch_size if loader.drop_last else 0)
    if not labels or seen != expected_seen or len(motion_shapes) != len(loader):
        raise ValueError("DataLoader coverage differs from its expected batch count")
    labels = torch.cat(labels)
    if is_validation and not torch.equal(labels, dataset.labels):
        raise ValueError("Validation loader labels differ from the sequential dataset labels")
    return {
        "batches": len(motion_shapes), "samples": seen, "motion_shapes": motion_shapes, "label_shapes": label_shapes,
        "motion_dtype": "torch.float32", "label_dtype": "torch.int64", "epoch_class_counts": class_counts(labels),
    }


def _check_windows(dataset, segments, motions):
    expected = (
        (local, record)
        for segment in segments
        for local, record in window_segment(
            segment, motions[segment.segment_id], dataset.horizon, dataset.stride, dataset.split,
        )
    )
    normalized, training_local = [], []
    for index, (local, provenance) in enumerate(expected):
        if index >= len(dataset) or dataset.provenance_at(index) != provenance:
            raise ValueError(f"Provenance disagrees with the original CSV interval at {dataset.split}[{index}]")
        motion, label = dataset[index]
        _validate_batch(motion.unsqueeze(0), label.unsqueeze(0), 1, dataset.horizon)
        if label.item() != provenance.class_id:
            raise ValueError(f"Class ID disagrees with provenance at {dataset.split}[{index}]")
        normalized.append(motion.numpy())
        if dataset.split == "train":
            training_local.append(local)
    if len(normalized) != len(dataset):
        raise ValueError(f"Wrong number of {dataset.split} windows for the recorded horizon and stride")
    tensor = np.stack(normalized)
    reconstruction = check_reconstruction(
        tensor, dataset.provenance, dataset.normalization, {s.segment_id: s for s in segments}, motions,
    )
    fit_report = None
    if training_local:
        fit = fit_normalization(np.stack(training_local), dataset.normalization.min_std)
        actual = dataset.normalization
        if (
            fit.frame_count != actual.frame_count
            or not np.allclose(fit.mean, actual.mean, atol=1e-12, rtol=1e-10)
            or not np.allclose(fit.std, actual.std, atol=1e-12, rtol=1e-10)
        ):
            raise ValueError("Stored normalization statistics disagree with a fit on original train windows")
        fit_report = {
            "fit_split": "train", "train_frames": fit.frame_count, "min_std": actual.min_std,
            "max_refit_mean_error": float(np.max(np.abs(fit.mean - actual.mean))),
            "max_refit_std_error": float(np.max(np.abs(fit.std - actual.std))),
            "normalized_training_statistics": check_training_statistics(tensor, actual),
        }
    return {
        "tensor_shape": list(tensor.shape), "windows_checked": len(tensor),
        "world_reconstruction_max_errors": reconstruction,
    }, fit_report


def verify_processed_dataset(directory, manifest_path, config, epochs=100):
    directory, manifest_path = Path(directory), Path(manifest_path)
    dataset_files = (
        "preprocessing.json", "split_manifest.json", "normalization.json", "preparation_report.json",
        *(f"{split}_{suffix}" for split in SPLITS for suffix in ("motion.npy", "labels.npy", "provenance.json")),
    )
    checksums = {name: sha256((directory / name).read_bytes()).hexdigest() for name in dataset_files}
    manifest_checksum = sha256(manifest_path.read_bytes()).hexdigest()
    manifest = read_json(manifest_path, None)
    fps, frozen = load_verified_segments(manifest_path)
    if sha256(manifest_path.read_bytes()).hexdigest() != manifest_checksum:
        raise ValueError("Dataset V0.1 manifest changed during verification")
    train, validation = create_dataloaders(directory, config)
    preprocessing = train.dataset.preprocessing
    if (
        fps != train.dataset.fps or preprocessing["source_manifest_sha256"] != manifest_checksum
        or preprocessing["source_annotation_sha256"] != manifest["annotation_sha256"]
        or preprocessing["source_csvs"] != manifest["sources"]
        or preprocessing["source_dataset_revision"] != manifest["dataset_revision"]
        or preprocessing["source_dataset_version"] != manifest["dataset_version"]
    ):
        raise ValueError("Processed dataset checksums or metadata disagree with the source manifest")
    source_splits = split_segments((segment for segment, _ in frozen), **preprocessing["split"])
    split_manifest = make_split_manifest(source_splits, manifest_checksum)
    if any(loader.dataset.split_manifest != split_manifest for loader in (train, validation)):
        raise ValueError("Saved split manifest disagrees with the frozen Dataset V0.1 assignments")
    motions = {segment.segment_id: motion for segment, motion in frozen}
    checks, normalization = {}, None
    for loader in (train, validation):
        split = loader.dataset.split
        checks[split], fit = _check_windows(loader.dataset, source_splits[split], motions)
        checks[split]["batches"] = _check_batches(loader)
        if fit:
            normalization = fit

    sampling = inspect_sampling(directory, config, epochs)
    if any(sha256((directory / name).read_bytes()).hexdigest() != digest for name, digest in checksums.items()):
        raise ValueError("A processed dataset file changed during verification")
    overlap = max(0.0, 1 - train.dataset.stride / train.dataset.horizon)
    shared = split_manifest["shared_source_takes_by_class"]
    return {
        "status": "passed", "device": "cpu", "dataset_version": manifest["dataset_version"],
        "representation": preprocessing["representation"], "fps": fps,
        "horizon": train.dataset.horizon, "stride": train.dataset.stride,
        "source_manifest_sha256": manifest_checksum, "processed_file_sha256": checksums,
        "dataloader_config": asdict(config), "splits": checks, "split_manifest": split_manifest,
        "normalization": normalization, "sampling": sampling, "reconstruction_tolerance": RECONSTRUCTION_TOLERANCE,
        "limitations": [
            f"Train and validation subjects are disjoint. Shared recording takes: {shared}.",
            f"Adjacent windows have {overlap:.0%} overlap and are correlated samples.",
            "Oversampling repeats existing motions and adds zero new motion diversity.",
            "Validation is imbalanced. Report overall, per-class, and macro-average validation losses.",
            "Kinematic reconstruction leaves dynamic feasibility unverified.",
        ],
    }
