"""Input contracts and isolated output directories for the baseline diagnostics."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from humodiff.data.annotation import CLASS_IDS, read_json
from humodiff.data.loader import ROOT
from humodiff.diffusion.sampling import SamplingConfig, validate_seed
from humodiff.models.analytical_skip import ANALYTICAL_ONLY, ANALYTICAL_SKIP

DEFAULT_CONFIG = ROOT / "configs/evaluation.yaml"
OUTPUT_ROOT = ROOT / "results/evaluation/mlp_ddpm/v0.1"


def required_json(path):
    value = read_json(path, None)
    if value is None:
        raise FileNotFoundError(f"Required report is missing: {path}")
    return value


def load_config(path):
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("evaluation"), dict):
        raise ValueError("Expected an evaluation mapping")
    config = document["evaluation"]
    for key in ("sampling_run", "dataset"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} requires a local path")
    checkpoint, epoch = config["checkpoint"], config["expected_epoch"]
    if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
        raise ValueError("checkpoint requires a local path or null")
    if (checkpoint is None) != (epoch is None) or (epoch is not None and (type(epoch) is not int or epoch < 0)):
        raise ValueError("expected_epoch must be nonnegative for checkpoint evaluation or null for the control")
    if type(config["noise_realizations"]) is not int or config["noise_realizations"] < 1:
        raise ValueError("noise_realizations must be a positive integer")
    validate_seed(config["diagnostic_seed"])
    check_selection(config["trace_classes"], config["trace_seeds"])
    return config


def check_selection(classes, seeds):
    if not classes or any(name not in CLASS_IDS for name in classes) or len(set(classes)) != len(classes):
        raise ValueError("Select distinct Walk, Jump, and Run classes")
    if not seeds:
        raise ValueError("Select at least one seed")
    for seed in seeds:
        validate_seed(seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Select distinct seeds")


def sampling_records(directory):
    resolved = required_json(directory / "resolved_config.json")
    summary = required_json(directory / "summary.json")
    config = resolved["sampling"]
    check_selection(config["classes"], config["seeds"])
    config = SamplingConfig(**{**config, "classes": tuple(config["classes"]), "seeds": tuple(config["seeds"])})
    rows = summary["samples"]
    keys = {(row["class_name"], row["seed"]) for row in rows}
    expected = {(name, seed) for name in config.classes for seed in config.seeds}
    if (
        summary["status"] not in ("completed", "completed_with_numerical_failures")
        or keys != expected or len(rows) != len(expected) or summary["requested"] != len(expected)
    ):
        raise ValueError("Sampling run must contain a finished report for each requested class and seed")
    return config, resolved, summary


def artifact_directory(run, name, seed):
    validate_seed(seed)
    if name not in CLASS_IDS:
        raise ValueError(f"Unknown class: {name}")
    return run / name / f"seed_{seed:04d}"


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def stage_output(run, stage):
    """Publish a stage after complete output, with directory-level overwrite protection."""
    destination = run / stage
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Evaluation stage already exists: {destination}")
    with TemporaryDirectory(dir=run, prefix=f".{stage}-") as tmp:
        working = Path(tmp)
        yield working
        working.rename(destination)


def rms(array):
    return float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))


def error_measures(error):
    return {"rmse": rms(error), "max_abs": float(np.max(np.abs(error)))}


def canonical_json(value):
    return json.loads(json.dumps(value))


def experiment_title(architecture, checkpoint, model_config=None):
    if architecture == ANALYTICAL_ONLY:
        return "Analytical-only control"
    label = "Analytical-skip residual MLP" if architecture == ANALYTICAL_SKIP else "Vanilla MLP"
    widths = (model_config or {}).get("hidden_dims")
    if widths:
        label += " [" + ", ".join(map(str, widths)) + "]"
    return f"{label} · epoch {checkpoint['epoch']}" if checkpoint else label
