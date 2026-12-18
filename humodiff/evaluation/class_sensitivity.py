"""Compare labels on matched forward inputs and paired reverse trajectories."""

from dataclasses import asdict
from itertools import combinations

import numpy as np
import torch

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.dataset import MotionDataset
from humodiff.data.verification import distribution
from humodiff.evaluation.common import artifact_directory, experiment_title, required_json, rms, write_csv
from humodiff.evaluation.timestep_analysis import validation_batches
from humodiff.evaluation.visualization import class_difference_plot
from humodiff.models import AnalyticalSkipMLP
from humodiff.models.analytical_skip import ANALYTICAL_ONLY

CLASS_PAIRS = tuple(combinations(CLASS_IDS, 2))


def paired_trajectory_metrics(trajectories, classes, seeds):
    """Keep failed pairs visible with null numerical measurements."""
    rows = []
    pairs = [(a, b, seed, seed) for a, b in combinations(classes, 2) for seed in seeds]
    pairs += [(name, name, left, right) for name in classes for left, right in combinations(seeds, 2)]
    for a, b, left_seed, right_seed in pairs:
        x, y = trajectories.get((a, left_seed)), trajectories.get((b, right_seed))
        distance = correlation = identical = None
        if x is not None and y is not None and np.isfinite(x).all() and np.isfinite(y).all():
            x, y = x.astype(np.float64), y.astype(np.float64)
            distance, identical = rms(x - y), bool(np.array_equal(x, y))
            left, right = x.ravel() - x.mean(), y.ravel() - y.mean()
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            correlation = float(np.clip(np.dot(left, right) / denominator, -1, 1)) if denominator else None
        rows.append({"class_a": a, "class_b": b, "seed_a": left_seed, "seed_b": right_seed,
                     "rms_distance": distance, "correlation": correlation, "identical": identical})
    between = [row for row in rows if row["seed_a"] == row["seed_b"]]
    within = [row for row in rows if row["seed_a"] != row["seed_b"]]
    inter = distribution([row["rms_distance"] for row in between if row["rms_distance"] is not None])
    intra = distribution([row["rms_distance"] for row in within if row["rms_distance"] is not None])
    return rows, {
        "same_seed_inter_class_rms": inter, "different_seed_intra_class_rms": intra,
        "same_seed_inter_class_correlation": distribution(
            [row["correlation"] for row in between if row["correlation"] is not None]
        ),
        "median_inter_to_intra_ratio": inter["median"] / intra["median"]
        if inter["count"] and intra["median"] else None,
        "same_seed_equal_pairs": sum(row["identical"] is True for row in between),
        "same_seed_requested_pairs": len(between),
        "same_seed_unavailable_pairs": len(between) - inter["count"],
        "different_seed_unavailable_pairs": len(within) - intra["count"],
    }


@torch.inference_mode()
def matched_label_predictions(bundle, dataset, device, batch_size, seed, steps, repeats):
    model = bundle.model
    has_residual = isinstance(model, AnalyticalSkipMLP)
    has_zero_residual = bundle.architecture == ANALYTICAL_ONLY
    rows = []
    for timestep in steps:
        totals = torch.zeros((len(CLASS_PAIRS), 2), dtype=torch.float64, device=device)
        elements = 0
        for _, labels, x_t, t, _ in validation_batches(
            dataset, bundle.scheduler, device, batch_size, seed, timestep, repeats,
        ):
            predictions = {}
            for name, class_id in CLASS_IDS.items():
                labels_for_class = torch.full_like(labels, class_id)
                if has_residual:
                    analytical, residual = model.components(x_t, t, labels_for_class)
                    predictions[name] = (analytical + residual, residual)
                else:
                    predictions[name] = (model(x_t, t, labels_for_class), None)
            for index, (a, b) in enumerate(CLASS_PAIRS):
                prediction_a, residual_a = predictions[a]
                prediction_b, residual_b = predictions[b]
                totals[index, 0] += (prediction_a.double() - prediction_b.double()).square().sum()
                if has_residual:
                    totals[index, 1] += (residual_a.double() - residual_b.double()).square().sum()
            elements += x_t.numel()
        for (a, b), (eps, residual) in zip(CLASS_PAIRS, (totals / elements).sqrt().tolist(), strict=True):
            rows.append({"t": timestep, "pair": f"{a}/{b}", "epsilon_difference_rms": eps,
                         "residual_difference_rms": residual if has_residual or has_zero_residual else None})
    return rows


def reverse_class_pairs(trace_dir, seeds):
    rows = []
    for seed in seeds:
        snapshots = {}
        for name in CLASS_IDS:
            path = artifact_directory(trace_dir, name, seed) / "snapshots.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as saved:
                    snapshots[name] = {key: saved[key] for key in saved.files if key.startswith("x_t_")}
        for a, b in combinations(snapshots, 2):
            keys = sorted(snapshots[a].keys() & snapshots[b].keys(), key=lambda key: int(key[4:]), reverse=True)
            for key in keys:
                left, right = snapshots[a][key], snapshots[b][key]
                if np.isfinite(left).all() and np.isfinite(right).all():
                    rows.append({"seed": seed, "pair": f"{a}/{b}", "t": int(key[4:]),
                                 "distance_rms": rms(left.astype(np.float64) - right)})
    return rows


def evaluate_class_sensitivity(output, trace_dir, archive_dir, bundle, dataset_dir, device, config, batch_size):
    summary = required_json(archive_dir / "summary.json")
    trajectories = {}
    for sample in summary["samples"]:
        name, seed = sample["class_name"], sample["seed"]
        if sample["generated"]:
            path = artifact_directory(archive_dir, name, seed) / "normalized_motion.npy"
            trajectories[name, seed] = np.load(path, allow_pickle=False)
    pairs, result = paired_trajectory_metrics(trajectories, summary["classes"], summary["seeds"])
    control = bundle.architecture == ANALYTICAL_ONLY
    if control and result["same_seed_equal_pairs"] != result["same_seed_requested_pairs"]:
        raise ValueError("Analytical-only archive lacks identical outputs across labels for a seed")
    embedding = getattr(bundle.model, "class_embedding", None)
    result["embedding_pair_l2"] = {
        f"{a}/{b}": (embedding.weight[CLASS_IDS[a]] - embedding.weight[CLASS_IDS[b]]).norm().item()
        for a, b in CLASS_PAIRS
    } if embedding is not None else None
    matched = matched_label_predictions(
        bundle, MotionDataset(dataset_dir, "validation"), device, batch_size,
        config["diagnostic_seed"], config["fixed_timesteps"], config["noise_realizations"],
    )
    if control and any(row["epsilon_difference_rms"] for row in matched):
        raise ValueError("Analytical-only predictor responded to class IDs")
    reverse = reverse_class_pairs(trace_dir, summary["seeds"])
    result.update(checkpoint=bundle.checkpoint, architecture=bundle.architecture,
                  class_conditioned=not control, comparison_uses_paired_noise=True,
                  matched_input_bank={"seed": config["diagnostic_seed"], "repeats": config["noise_realizations"],
                                      "distribution": "forward-noised validation windows"},
                  matched_prediction=matched, reverse_snapshot_pairs=reverse)
    write_json_atomic(output / "class_sensitivity.json", result)
    if pairs:
        write_csv(output / "trajectory_pair_metrics.csv", pairs)
    if reverse:
        write_csv(output / "reverse_class_differences.csv", reverse)
    class_difference_plot(output / "class_differences.png", matched, reverse, experiment_title(
        bundle.architecture, bundle.checkpoint, asdict(bundle.model.config),
    ))
