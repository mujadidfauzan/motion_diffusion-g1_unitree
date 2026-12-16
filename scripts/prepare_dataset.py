import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from humodiff.data.annotation import CLASS_IDS, lock_annotation_directory, write_json_atomic
from humodiff.data.loader import ROOT
from humodiff.data.normalization import (
    NORMALIZATION_TOLERANCE, check_training_statistics, fit_normalization, normalize,
)
from humodiff.data.representation import load_representation_config
from humodiff.data.splitting import make_split_manifest, split_segments
from humodiff.data.verification import (
    DEFAULT_MANIFEST, HORIZONS, RECONSTRUCTION_TOLERANCE, STRIDES,
    candidate_windows, check_reconstruction, load_verified_segments,
)
from humodiff.data.windowing import validate_window_config, window_segment

DEFAULT_CONFIG = ROOT / "configs/preprocessing.yaml"


def load_preprocessing_config(path):
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)["preprocessing"]
    if set(config) != {"representation", "split", "window", "normalization"}:
        raise ValueError("Expected representation, split, window and normalization in preprocessing config")
    if config["representation"] != load_representation_config()["name"]:
        raise ValueError("Preprocessing representation must match representation.yaml")
    if set(config["split"]) != {"train_subjects", "validation_subjects"}:
        raise ValueError("Expected train_subjects and validation_subjects only")
    if any(not isinstance(subjects, list) for subjects in config["split"].values()):
        raise ValueError("Subject assignments must be lists")
    if set(config["window"]) != {"horizon", "stride"} or set(config["normalization"]) != {"min_std"}:
        raise ValueError("Expected horizon, stride and normalization min_std")
    validate_window_config(**config["window"])
    return config


def split_statistics(segments, fps, horizon, stride):
    by_class = {}
    for label in CLASS_IDS:
        lengths = [s.num_frames for s in segments if s.class_name == label]
        by_class[label] = {
            "segments": len(lengths), "frames": sum(lengths), "duration_seconds": sum(lengths) / fps,
            "candidate_windows": sum(candidate_windows(length, horizon, stride) for length in lengths),
            "short_segments": sum(length < horizon for length in lengths),
        }
    frames = sum(s.num_frames for s in segments)
    return {
        "segments": len(segments), "frames": frames, "duration_seconds": frames / fps,
        "candidate_windows": sum(stats["candidate_windows"] for stats in by_class.values()),
        "short_segments": sum(stats["short_segments"] for stats in by_class.values()),
        "by_class": by_class,
    }


def window_grid(splits, horizon, stride):
    horizon_values = sorted({horizon, *HORIZONS})
    configs = {(h, s) for h in HORIZONS for s in STRIDES}
    configs.add((horizon, stride))
    return {
        "short_segment_ids_by_horizon": {
            str(h): {split: [s.segment_id for s in items if s.num_frames < h] for split, items in splits.items()}
            for h in horizon_values
        },
        "candidate_counts": [
            {
                "horizon": h, "stride": s,
                "splits": {
                    split: {
                        label: sum(candidate_windows(item.num_frames, h, s)
                                   for item in items if item.class_name == label)
                        for label in CLASS_IDS
                    }
                    for split, items in splits.items()
                },
            }
            for h, s in sorted(configs)
        ],
    }


def extract_split(split, segments, motions, horizon, stride):
    poses, provenance = [], []
    for segment in segments:
        for local, record in window_segment(segment, motions[segment.segment_id], horizon, stride, split):
            poses.append(local)
            provenance.append(record)
    counts = Counter(record.class_id for record in provenance)
    missing = [label for label, class_id in CLASS_IDS.items() if not counts[class_id]]
    if missing:
        raise ValueError(f"{split} has no complete {horizon}-frame windows for: {', '.join(missing)}")
    return np.stack(poses), provenance


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_dataset(output, tensors, labels, provenance, documents):
    """Publish the complete directory atomically, or verify a byte-identical rerun."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary_dir:
        staging = Path(temporary_dir)
        for split in tensors:
            np.save(staging / f"{split}_motion.npy", tensors[split], allow_pickle=False)
            np.save(staging / f"{split}_labels.npy", labels[split], allow_pickle=False)
            write_json_atomic(staging / f"{split}_provenance.json", [asdict(row) for row in provenance[split]])
        for filename, document in documents.items():
            write_json_atomic(staging / filename, document)

        with lock_annotation_directory(output.parent):
            if output.exists() or output.is_symlink():
                if (
                    output.is_symlink() or not output.is_dir()
                    or {path.name for path in output.iterdir()} != {path.name for path in staging.iterdir()}
                    or any(
                        not (output / path.name).is_file() or (output / path.name).is_symlink()
                        or _file_digest(path) != _file_digest(output / path.name)
                        for path in staging.iterdir()
                    )
                ):
                    raise ValueError(f"{output} already contains a different dataset. Choose another output directory.")
                return False
            staging.rename(output)
            return True


def prepare_dataset(config_path=DEFAULT_CONFIG, manifest_path=DEFAULT_MANIFEST, output=None):
    config = load_preprocessing_config(config_path)
    manifest_bytes = manifest_path.read_bytes()
    source_manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    fps, frozen = load_verified_segments(manifest_path)
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError("Source manifest changed while reading segments")
    segments = {segment.segment_id: segment for segment, _ in frozen}
    motions = {segment.segment_id: motion for segment, motion in frozen}
    splits = split_segments((segment for segment, _ in frozen), **config["split"])
    split_manifest = make_split_manifest(splits, manifest_sha)
    horizon, stride = config["window"]["horizon"], config["window"]["stride"]
    if output is None:
        output = ROOT / "data/processed" / source_manifest["dataset_version"] / (
            f"{config['representation']}_h{horizon}_s{stride}"
        )

    local = {}
    provenance = {}
    split_report = {}
    for split, items in splits.items():
        split_report[split] = split_statistics(items, fps, horizon, stride)
        local[split], provenance[split] = extract_split(split, items, motions, horizon, stride)
        if local[split].shape[0] != split_report[split]["candidate_windows"]:
            raise ValueError(f"Window count disagrees with candidate count for {split}")

    stats = fit_normalization(local["train"], **config["normalization"])
    tensors, labels, reconstruction = {}, {}, {}
    for split, values in local.items():
        tensors[split] = normalize(values, stats).astype(np.float32)
        if not np.isfinite(tensors[split]).all():
            raise ValueError(f"{split} normalized motion contains non-finite values")
        labels[split] = np.array([row.class_id for row in provenance[split]], dtype=np.int64)
        reconstruction[split] = check_reconstruction(
            tensors[split], provenance[split], stats, segments, motions,
        )
        split_report[split]["tensor_shape"] = list(tensors[split].shape)

    warnings = [
        f"{label}: train and validation share recording takes {', '.join(takes)}. "
        "This is subject-disjoint validation within shared takes."
        for label, takes in split_manifest["shared_source_takes_by_class"].items() if takes
    ]
    warnings.extend(
        f"{split}: {summary['short_segments']} segments shorter than the {horizon}-frame horizon "
        "contribute zero windows."
        for split, summary in split_report.items() if summary["short_segments"]
    )
    report = {
        "splits": split_report, "window_grid": window_grid(splits, horizon, stride),
        "training_normalization": check_training_statistics(tensors["train"], stats),
        "constant_feature_count": int(stats.constant_mask.sum()),
        "normalization_tolerance": NORMALIZATION_TOLERANCE,
        "world_reconstruction_max_errors": reconstruction,
        "reconstruction_tolerance": RECONSTRUCTION_TOLERANCE,
        "warnings": warnings,
    }
    preprocessing = {
        "schema_version": 1, "source_dataset_version": source_manifest["dataset_version"],
        "source_dataset_revision": source_manifest["dataset_revision"], "source_manifest_sha256": manifest_sha,
        "source_annotation_sha256": source_manifest["annotation_sha256"],
        "source_csvs": source_manifest["sources"],
        "fps": fps, "class_mapping": CLASS_IDS, **config,
        "padding": False, "resampling": False, "motion_dtype": "float32", "label_dtype": "int64",
        "coordinate_transform": "world_to_local applied independently to each window",
    }
    created = publish_dataset(output, tensors, labels, provenance, {
        "preprocessing.json": preprocessing, "split_manifest.json": split_manifest,
        "normalization.json": stats.to_dict(), "preparation_report.json": report,
    })
    return output, report, created


def main():
    parser = argparse.ArgumentParser(description="Prepare subject-disjoint local_pose_36 training and validation windows.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, help="Override the versioned processed dataset directory")
    args = parser.parse_args()
    try:
        output, report, created = prepare_dataset(args.config, args.manifest, args.output)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Dataset preparation failed: {error}\n")

    for split, stats in report["splits"].items():
        print(f"{split}: {stats['segments']} segments, {stats['frames']:,} frames, shape {tuple(stats['tensor_shape'])}")
        for label, class_stats in stats["by_class"].items():
            print(f"  {label}: {class_stats['segments']} segments, {class_stats['frames']:,} frames, "
                  f"{class_stats['duration_seconds']:.2f} s, {class_stats['candidate_windows']} windows")
    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    print(f"Processed dataset {'created' if created else 'already matches'}: {output}")
    print(f"Report: {output / 'preparation_report.json'}")


if __name__ == "__main__":
    main()
