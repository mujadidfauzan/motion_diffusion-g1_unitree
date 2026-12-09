import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    path = ROOT / "configs/dataset.yaml"

    with path.open("r") as file:
        return yaml.safe_load(file)["dataset"]


def load_motion(path):
    motion = np.loadtxt(
        path,
        delimiter=",",
        dtype=np.float64,
        ndmin=2,
    )

    if motion.shape[0] == 0:
        raise ValueError(f"Empty motion: {path}")

    if motion.shape[1] != 36:
        raise ValueError(f"Invalid shape: {path}: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError(f"Non-finite values: {path}")

    return motion


def parse_filename(path):
    name = Path(path).stem

    match = re.fullmatch(
        r"([A-Za-z]+)(\d+)_subject(\d+)",
        name,
    )

    if match is None:
        raise ValueError(f"Invalid filename: {name}")

    category, motion_id, subject = match.groups()

    return {
        "category": category,
        "motion_id": int(motion_id),
        "subject": int(subject),
    }


def list_motions():
    config = load_config()
    directory = ROOT / config["path"]

    return sorted(directory.glob("*.csv"))
