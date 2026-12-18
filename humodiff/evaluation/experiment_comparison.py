"""Compare archived experiments without imputing missing results."""

import csv

import numpy as np

from humodiff.data.verification import distribution
from humodiff.diffusion.sampling import SAMPLING_DIR
from humodiff.evaluation.baseline_evaluation import archived_metrics, summarize
from humodiff.evaluation.class_sensitivity import paired_trajectory_metrics
from humodiff.evaluation.common import OUTPUT_ROOT, artifact_directory, experiment_title, required_json, sampling_records
from humodiff.models.analytical_skip import ANALYTICAL_ONLY, VANILLA_MLP
from humodiff.training.config import RUNS_DIR


def optional_json(path):
    return required_json(path) if path.is_file() else None


def parameter_count(model, architecture):
    if architecture == ANALYTICAL_ONLY:
        return 0
    motion_dim = model["horizon"] * model["motion_dim"]
    input_dim = motion_dim + model["timestep_embedding_dim"] + model["class_embedding_dim"]
    widths = [input_dim, *model["hidden_dims"], motion_dim]
    return (len(model["class_names"]) * model["class_embedding_dim"]
            + sum((incoming + 1) * outgoing for incoming, outgoing in zip(widths[:-1], widths[1:], strict=True)))


def _kinematics(group):
    metrics = group["metrics"]
    return {
        "median_normalized_rms": metrics["normalized_rms"]["median"],
        "max_normalized_rms": metrics["normalized_rms"]["max"],
        "median_root_xy_displacement_m": metrics["root_xy_displacement_m"]["median"],
        "root_height_min_m": metrics["root_height_min_m"],
        "root_height_max_m": metrics["root_height_max_m"],
        "joint_limit_violation_percent": 100 * group["joint_limit_violation_rate"]
        if group["joint_limit_violation_rate"] is not None else None,
        "peak_joint_velocity_rad_s": metrics["joint_velocity_max_rad_s"],
        "peak_joint_acceleration_rad_s2": metrics["joint_acceleration_max_rad_s2"],
        "sampling_runtime_s": metrics["sampling_elapsed_seconds"],
    }


def _evaluation_metadata(eval_dir, archive):
    record = optional_json(eval_dir / "resolved_config.json")
    if record is None:
        return
    saved, identity = record["sampling_checkpoint"] or {}, archive["checkpoint"] or {}
    if (saved.get("sha256"), record["sampling_dataset_fingerprint"]) != (
        identity.get("sha256"), archive["dataset"]["sha256"],
    ):
        raise ValueError(f"Evaluation belongs to a different checkpoint or dataset: {eval_dir}")


def experiment_row(run, threshold, eval_id=None):
    archive_dir = SAMPLING_DIR / run
    if not (archive_dir / "summary.json").is_file():
        return {"run_id": run, "status": "pending"}
    sampling, resolved, summary = sampling_records(archive_dir)
    archive_rows, _ = archived_metrics(archive_dir, sampling, resolved, summary)
    architecture = resolved.get("architecture", VANILLA_MLP)
    checkpoint = resolved["checkpoint"]
    control = architecture == ANALYTICAL_ONLY
    eval_dir = OUTPUT_ROOT / (eval_id or run)
    _evaluation_metadata(eval_dir, resolved)
    fixed = optional_json(eval_dir / "timestep_analysis/matched_predictors.json")
    replay = optional_json(eval_dir / "predictor_comparison/predictor_comparison.json")
    trace = optional_json(eval_dir / "denoising/trace_summary.json")
    training = None
    if checkpoint and checkpoint["source_training_run"]:
        training = optional_json(RUNS_DIR / checkpoint["source_training_run"] / "summary.json")
        if training and training["dataset_fingerprint"] != resolved["dataset"]["sha256"]:
            raise ValueError(f"Training and sampling dataset fingerprints disagree: {run}")

    trajectories = {}
    outliers = []
    for row in archive_rows:
        key = (row["class"], row["seed"])
        if row["normalized_rms"] is not None:
            folder = artifact_directory(archive_dir, *key)
            trajectories[key] = np.load(folder / "normalized_motion.npy", allow_pickle=False)
        if (row["normalized_rms"] or 0) > threshold:
            outliers.append({"class": key[0], "seed": key[1], "rms": row["normalized_rms"]})
    _, pairing = paired_trajectory_metrics(trajectories, sampling.classes, sampling.seeds)
    fixed_row = next((row for row in fixed["rows"] if row["t"] == 1000), None) if fixed else None
    predictor = "gaussian" if control else "mlp"
    measured_macro = replay["random_replay"]["predictors"][predictor]["macro_mse"] if replay else None
    group = summarize(archive_rows)
    unique = [row for row in archive_rows if row["reused_from"] is None]
    trace_rows = trace["samples"] if trace else []
    budget = training if training and training["status"] == "completed" else {}
    count = resolved.get("trainable_parameters", parameter_count(resolved["model"], architecture))
    return {
        "run_id": run, "status": "measured", "architecture": architecture,
        "title": experiment_title(architecture, checkpoint, resolved["model"]),
        "dataset_fingerprint": resolved["dataset"]["sha256"],
        "sampling_protocol": {"classes": list(sampling.classes), "seeds": list(sampling.seeds),
                              "sampler": sampling.sampler, "diffusion": resolved["diffusion"],
                              "horizon": sampling.horizon, "fps": sampling.fps, "device": sampling.device},
        "completed_training_epochs": 0 if control else budget.get("completed_epochs"),
        "completed_optimizer_updates": 0 if control else budget.get("global_step"),
        "checkpoint_epoch": checkpoint["epoch"] if checkpoint else None,
        "checkpoint_optimizer_updates": checkpoint["global_step"] if checkpoint else None,
        "trainable_parameters": count,
        "validation_macro_epsilon_mse": checkpoint["best_val_macro_mse"] if checkpoint else measured_macro,
        "cpu_replayed_macro_epsilon_mse": measured_macro,
        "macro_epsilon_mse_t1000": fixed_row["predictors"][predictor]["macro_mse"] if fixed_row else None,
        "timestep_noise_bank": fixed["protocol"] if fixed else None,
        "requested_trajectories": len(archive_rows), "independent_draws": len(unique),
        "fully_joint_valid_clips": sum(row["decoded"] and row["violating_frames"] == 0 for row in unique),
        "divergent_trajectories_final_rms": sum(
            (row["normalized_rms"] or 0) > threshold for row in unique
        ),
        "outlier_labels": outliers,
        "nonfinite_trajectories": sum(row["nonfinite_trajectory"] for row in unique),
        "numerical_failures": sum(row["numerical_failure"] for row in unique),
        "trace_entries": len(trace_rows), "trace_first_crossings": [
            {"class": row["class"], "seed": row["seed"], "failure": row.get("failure"),
             "first_threshold_crossing": row.get("first_threshold_crossing")} for row in trace_rows
        ],
        "total_sampling_runtime_s": sum(row["sampling_elapsed_seconds"] for row in unique),
        **_kinematics(group), **pairing,
    }


def validation_row(experiments, threshold):
    for row in experiments:
        if row.get("status") != "measured":
            continue
        directory = OUTPUT_ROOT / row["run_id"]
        baseline = optional_json(directory / "baseline/baseline_summary.json")
        record = optional_json(directory / "resolved_config.json")
        if baseline is None or record is None:
            continue
        if row["dataset_fingerprint"] != record["sampling_dataset_fingerprint"]:
            continue
        group = baseline["groups"]["validation"]["overall"]
        sample_path = directory / "baseline/per_sample_metrics.csv"
        with sample_path.open(encoding="utf-8", newline="") as file:
            windows = [sample for sample in csv.DictReader(file) if sample["source"] == "validation"]
        if len(windows) != group["requested"]:
            raise ValueError(f"Validation CSV and report disagree: {directory}")
        return {
            "run_id": "validation", "status": "measured", "title": "Original validation windows",
            "dataset_fingerprint": row["dataset_fingerprint"], "requested_trajectories": group["requested"],
            "fully_joint_valid_clips": sum(window["decoded"] == "True" and window["violating_frames"] == "0"
                                          for window in windows),
            "divergent_trajectories_final_rms": sum(float(window["normalized_rms"] or 0) > threshold
                                                  for window in windows),
            "nonfinite_trajectories": group.get("nonfinite_trajectories", group["numerical_failure"]),
            "numerical_failures": group["numerical_failure"],
            **_kinematics(group),
        }
    return {"run_id": "validation", "status": "pending"}
