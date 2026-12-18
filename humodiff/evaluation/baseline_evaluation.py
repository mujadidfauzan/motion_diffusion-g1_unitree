"""Compare archived generated trajectories against actual train and validation windows."""

from collections import defaultdict

import numpy as np
from scipy.spatial.distance import pdist

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.dataset import MotionDataset
from humodiff.data.decoding import decode_motion
from humodiff.data.motion_validity import motion_validity_report
from humodiff.data.representation import JOINT_ANGLES
from humodiff.data.verification import distribution
from humodiff.evaluation.common import artifact_directory, experiment_title, required_json, rms, write_csv
from humodiff.evaluation.visualization import baseline_plot
from humodiff.models.analytical_skip import VANILLA_MLP
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot
from humodiff.training.config import dataset_fingerprint


def metric_row(report, normalized):
    k = report["kinematics"]
    q = report["quaternion_before"] or {}
    limits = k.get("joint_limits", {})
    frames = report["frame_count"]
    valid = normalized is not None and np.isfinite(normalized).all()
    height = k.get("root_height_range_m") or [None, None]
    return {
        "generated": normalized is not None,
        "decoded": report["decoding_succeeded"],
        "playable": report["playback_allowed"],
        "nonfinite_trajectory": (report.get("first_nonfinite_timestep") is not None or any(
            sum(counts.values()) > 0 for counts in report.get("nonfinite_counts", {}).values() if counts
        ) or any("finite" in error.get("message", "").lower() for error in report.get("numerical_errors", []))),
        "numerical_failure": report["status"] == "numerical_failure",
        "with_kinematic_warnings": bool(report["kinematic_warnings"]),
        "frames_screened": frames if limits else None,
        "joint_values_screened": frames * (JOINT_ANGLES.stop - JOINT_ANGLES.start) if limits else None,
        "violating_frames": limits.get("violating_frames"),
        "violating_joint_values": limits.get("violating_joint_values"),
        "joint_limit_max_excess_rad": limits.get("max_excess_rad"),
        "root_height_min_m": height[0], "root_height_max_m": height[1],
        "root_xy_displacement_m": k.get("root_xy_displacement_m"),
        "root_linear_speed_max_m_s": (k.get("root_linear_speed_m_s") or {}).get("max"),
        "root_angular_speed_max_rad_s": (k.get("root_angular_speed_rad_s") or {}).get("max"),
        "joint_velocity_max_rad_s": k.get("max_joint_angular_velocity_rad_s"),
        "joint_acceleration_max_rad_s2": k.get("max_joint_angular_acceleration_rad_s2"),
        "raw_quaternion_norm_mean": q.get("norm", {}).get("mean"),
        "raw_quaternion_norm_max": q.get("norm", {}).get("max"),
        "normalized_rms": rms(normalized) if valid else None,
        "normalized_max_abs": float(np.max(np.abs(normalized))) if valid else None,
        "sampling_elapsed_seconds": report["sampling_elapsed_seconds"],
    }


METRICS = (
    "joint_limit_max_excess_rad", "root_height_min_m", "root_height_max_m", "root_xy_displacement_m",
    "root_linear_speed_max_m_s", "root_angular_speed_max_rad_s", "joint_velocity_max_rad_s",
    "joint_acceleration_max_rad_s2", "raw_quaternion_norm_mean", "raw_quaternion_norm_max",
    "normalized_rms", "normalized_max_abs", "sampling_elapsed_seconds",
)


def summarize(rows):
    counts = {key: sum(row[key] for row in rows) for key in (
        "generated", "decoded", "playable", "numerical_failure", "with_kinematic_warnings",
    )}
    totals = {key: sum(row[key] or 0 for row in rows) for key in (
        "frames_screened", "joint_values_screened", "violating_frames", "violating_joint_values",
    )}
    return {
        "requested": len(rows), **counts, **totals,
        "nonfinite_trajectories": sum(row.get("nonfinite_trajectory", False) for row in rows),
        "fully_joint_valid_clips": sum(row["decoded"] and row["violating_frames"] == 0 for row in rows),
        "numerical_failure_rate": counts["numerical_failure"] / len(rows) if rows else None,
        "violating_frame_percent": (100 * totals["violating_frames"] / totals["frames_screened"]
                                    if totals["frames_screened"] else None),
        "joint_limit_violation_rate": (totals["violating_joint_values"] / totals["joint_values_screened"]
                                       if totals["joint_values_screened"] else None),
        "metrics": {metric: distribution([row[metric] for row in rows if row[metric] is not None])
                    for metric in METRICS},
    }


def pairwise_summary(motions):
    if len(motions) < 2:
        return distribution([])
    values = np.stack(motions).reshape(len(motions), -1).astype(np.float64)
    return distribution(pdist(values, metric="euclidean") / np.sqrt(values.shape[1]))


def archived_metrics(sampling_run, sampling, resolved, summary):
    rows, motions = [], defaultdict(list)
    for item in summary["samples"]:
        name, seed = item["class_name"], item["seed"]
        path = artifact_directory(sampling_run, name, seed)
        report = required_json(path / "validity_report.json")
        metadata = required_json(path / "metadata.json")
        if (
            metadata["class_name"] != name or metadata["seed"] != seed
            or metadata["class_id"] != CLASS_IDS[name]
            or (metadata["checkpoint"] or {}).get("sha256") != (resolved["checkpoint"] or {}).get("sha256")
            or metadata.get("architecture", VANILLA_MLP) != resolved.get("architecture", VANILLA_MLP)
            or (metadata["representation"], metadata["fps"], metadata["horizon"])
            != (sampling.representation, sampling.fps, sampling.horizon)
            or (report["status"], report["playback_allowed"]) != (item["status"], item["playback_allowed"])
        ):
            raise ValueError(f"Inconsistent sample identity or report: {name}, seed {seed}")
        normalized = np.load(path / "normalized_motion.npy", allow_pickle=False) if item["generated"] else None
        if normalized is not None:
            if normalized.shape != (sampling.horizon, sampling.features):
                raise ValueError(f"Unexpected stored trajectory shape: {name}, seed {seed}")
            if np.isfinite(normalized).all():
                motions["generated", name].append(normalized)
        row = metric_row(report, normalized)
        if item.get("reused_from") is not None:
            row["sampling_elapsed_seconds"] = None
        rows.append({"source": "generated", "class": name, "seed": seed, "window_index": None,
                     "reused_from": item.get("reused_from"), **row})

    return rows, motions


def evaluate_baseline(output, sampling_run, dataset_dir, sampling, resolved, summary):
    if dataset_fingerprint(dataset_dir) != resolved["dataset"]:
        raise ValueError("Real reference dataset does not match the archived sampling run")
    g1, _ = load_robot()
    mapping = JointMapping(g1)
    rows, motions = archived_metrics(sampling_run, sampling, resolved, summary)
    architecture = resolved.get("architecture", VANILLA_MLP)
    title = experiment_title(architecture, resolved["checkpoint"], resolved["model"])

    for split in ("train", "validation"):
        dataset = MotionDataset(dataset_dir, split)
        if (dataset.horizon, dataset.fps) != (sampling.horizon, sampling.fps):
            raise ValueError("Reference horizon or FPS differs from sampling")
        by_id = {class_id: name for name, class_id in CLASS_IDS.items()}
        for index, (motion, label) in enumerate(dataset):
            provenance = dataset.provenance_at(index)
            label_name = by_id[label.item()]
            array = motion.numpy()
            result = decode_motion(array, dataset.normalization, horizon=sampling.horizon)
            report = motion_validity_report(array, result, horizon=sampling.horizon,
                                            fps=sampling.fps, mapping=mapping, elapsed_seconds=0.0)
            row = metric_row(report, array)
            row["sampling_elapsed_seconds"] = None
            rows.append({"source": split, "class": label_name, "seed": None, "window_index": index,
                         "segment_id": provenance.segment_id, **row})
            motions[split, label_name].append(array)
    groups, flat, diversity = {}, [], {}
    for source in ("generated", "train", "validation"):
        source_rows = [row for row in rows if row["source"] == source]
        groups[source] = {"overall": summarize(source_rows)}
        diversity[source] = {}
        for name in sampling.classes:
            group = [row for row in source_rows if row["class"] == name]
            groups[source][name] = summarize(group)
            diversity[source][name] = pairwise_summary(motions[source, name])
        for name, data in groups[source].items():
            flat.append({"source": source, "class": name,
                         **{key: value for key, value in data.items() if key != "metrics"},
                         **{f"{metric}_{stat}": value for metric, values in data["metrics"].items()
                            for stat, value in values.items()}})
    write_json_atomic(output / "baseline_summary.json", {
        "checkpoint": resolved["checkpoint"], "architecture": architecture, "experiment_title": title,
        "class_conditioned": summary.get("class_conditioned", True),
        "independent_draws_requested": summary.get("independent_draws_requested", summary["requested"]),
        "dataset_fingerprint": resolved["dataset"]["sha256"], "groups": groups, "fps": sampling.fps,
        "representation": sampling.representation,
        "joint_rate_denominator": "all articulated joint values in screened frames",
    })
    write_json_atomic(output / "diversity_summary.json", {
        "metric": "within-class pairwise normalized trajectory RMSE, inclusive of numerical divergence",
        "class_conditioned": summary.get("class_conditioned", True),
        "groups": diversity,
    })
    write_csv(output / "per_sample_metrics.csv", rows)
    write_csv(output / "per_class_metrics.csv", flat)
    baseline_plot(output / "baseline_comparison.png", rows, title)
