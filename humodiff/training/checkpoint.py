"""Atomic checkpoint publication and resume compatibility checks."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from humodiff.models.analytical_skip import VANILLA_MLP

SCHEMA_VERSION = 1


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    """Read a trusted local training checkpoint, including Python and NumPy RNG."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular, trusted local checkpoint file: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unknown training checkpoint schema: {path}")
    return state


def validate_resume(state: dict, expected: dict, target_epochs: int) -> None:
    actual = state["compatibility"]
    if checkpoint_architecture(state) != expected.get("architecture", VANILLA_MLP):
        raise ValueError("Incompatible resume architecture: checkpoint does not match the current model")
    for field, values in expected.items():
        if field != "architecture" and actual.get(field) != values:
            raise ValueError(f"Incompatible resume {field}: checkpoint does not match the current run")
    if state["completed_epoch"] > target_epochs:
        raise ValueError("Target epochs precede the completed checkpoint epoch")


def checkpoint_architecture(state: dict) -> str:
    architecture = state["compatibility"].get("architecture", VANILLA_MLP)
    if state.get("architecture", VANILLA_MLP) != architecture:
        raise ValueError("Checkpoint architecture metadata is inconsistent")
    return architecture
