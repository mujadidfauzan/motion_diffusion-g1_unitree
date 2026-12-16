"""Resolve training settings and fingerprint processed inputs."""

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import yaml

from humodiff.data.dataloader import DataLoaderConfig, load_dataloader_config
from humodiff.data.dataset import MotionDataset
from humodiff.data.loader import ROOT
from humodiff.diffusion import DiffusionConfig
from humodiff.models import ConditionalMLPConfig

DEFAULT_TRAINING_CONFIG = ROOT / "configs/training.yaml"
RUNS_DIR = ROOT / "results/training/mlp_ddpm/v0.1"


@dataclass(frozen=True)
class TrainingConfig:
    experiment_name: str = "mlp_ddpm_v0.1"
    dataset_version: str = "v0.1"
    batch_size: int = 64
    epochs: int = 500
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    lr_scheduler: None = None
    precision: str = "fp32"
    seed: int = 42
    validation_seed: int = 1234
    train_sampling: str = "balanced"
    validation_sampling: str = "sequential"
    validation_every: int = 1
    checkpoint_every: int = 50
    best_metric: str = "val_macro_mse"
    early_stopping: bool = False
    device: str = "cuda"

    def __post_init__(self) -> None:
        for name in ("experiment_name", "dataset_version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("batch_size", "epochs", "checkpoint_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "validation_seed"):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) < 2**32:
                raise ValueError(f"{name} must be an unsigned 32-bit integer")
        for name in ("learning_rate", "adam_epsilon", "max_grad_norm", "weight_decay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value < math.inf or (name != "weight_decay" and value == 0):
                raise ValueError(f"Invalid {name}: {value!r}")
        if (
            not isinstance(self.adam_betas, tuple) or len(self.adam_betas) != 2
            or any(type(value) not in (int, float) or not 0 <= value < 1 for value in self.adam_betas)
        ):
            raise ValueError("adam_betas must contain two numbers in [0, 1)")
        fixed = {
            "optimizer": "adamw", "lr_scheduler": None, "precision": "fp32",
            "validation_sampling": "sequential", "validation_every": 1,
            "best_metric": "val_macro_mse", "early_stopping": False,
        }
        for name, expected in fixed.items():
            value = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"{name} must be {expected!r}")
        if self.train_sampling not in ("balanced", "standard"):
            raise ValueError("train_sampling must be 'balanced' or 'standard'")
        if not isinstance(self.device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be cpu, cuda, or cuda:N")


def load_training_config(path: Path = DEFAULT_TRAINING_CONFIG, **overrides) -> TrainingConfig:
    with Path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    values = document.get("training") if isinstance(document, dict) else None
    if not isinstance(values, dict):
        raise ValueError("Expected a training mapping in the YAML configuration")
    values = {**values, **{key: value for key, value in overrides.items() if value is not None}}
    if isinstance(values.get("adam_betas"), list):
        values["adam_betas"] = tuple(values["adam_betas"])
    try:
        return TrainingConfig(**values)
    except TypeError as error:
        raise ValueError(f"Invalid training configuration: {error}") from error


def training_loader_config(config: TrainingConfig) -> DataLoaderConfig:
    return replace(load_dataloader_config(), batch_size=config.batch_size, seed=config.seed,
                   train_sampling=config.train_sampling, drop_last=False)


def validate_dataset_contract(
    dataset: MotionDataset, model: ConditionalMLPConfig, diffusion: DiffusionConfig, config: TrainingConfig,
) -> None:
    metadata = dataset.preprocessing
    if (
        metadata["source_dataset_version"] != config.dataset_version
        or metadata["representation"] != model.representation
        or dataset.fps != model.fps or dataset.horizon != model.horizon
        or metadata["class_mapping"] != model.class_mapping
        or diffusion.num_timesteps != model.num_timesteps or diffusion.prediction_type != "epsilon"
    ):
        raise ValueError(f"{dataset.split} dataset, model, or scheduler configuration is incompatible")
    # MotionDataset validates every stored row against the representation's feature count.
    if model.motion_dim != dataset[0][0].shape[-1]:
        raise ValueError("Model feature dimension differs from the processed dataset")


def new_run_directory(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run-id must start with a letter or digit and contain only letters, digits, _, - or .")
    path = root / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint_mapping(files: dict) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dataset_fingerprint(directory: Path) -> dict:
    keys = ("preprocessing.json", "split_manifest.json", "normalization.json", "preparation_report.json")
    split_files = tuple(
        f"{split}_{name}" for split in ("train", "validation")
        for name in ("motion.npy", "labels.npy", "provenance.json")
    )
    files = {name: file_sha256(directory / name) for name in (*keys, *split_files)}
    return {"sha256": fingerprint_mapping(files), "files": files}


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cpu":
        return device
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"Requested {name}, but CUDA is unavailable in the current PyTorch environment")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"Requested cuda:{index}, but that device is not visible")
    return torch.device("cuda", index)
