"""Reproducible training and sequential validation batch loaders."""

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset
from humodiff.data.loader import ROOT

DEFAULT_DATALOADER_CONFIG = ROOT / "configs/dataloader.yaml"


@dataclass(frozen=True)
class DataLoaderConfig:
    batch_size: int = 64
    seed: int = 42
    num_workers: int = 0
    drop_last: bool = False
    pin_memory: bool = False
    train_sampling: str = "balanced"

    def __post_init__(self):
        for name, minimum in (("batch_size", 1), ("seed", 0), ("num_workers", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**64:
            raise ValueError("seed must fit an unsigned 64-bit integer")
        if type(self.drop_last) is not bool or type(self.pin_memory) is not bool:
            raise ValueError("drop_last and pin_memory must be boolean")
        if self.train_sampling not in ("balanced", "standard"):
            raise ValueError("train_sampling must be 'balanced' or 'standard'")


def load_dataloader_config(path=DEFAULT_DATALOADER_CONFIG):
    with Path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("dataloader"), dict):
        raise ValueError("Expected a dataloader mapping in the YAML configuration")
    return DataLoaderConfig(**document["dataloader"])


def training_sample_weights(train):
    """Assign each training window the reciprocal of its class frequency."""
    if train.split != "train":
        raise ValueError("Sampling weights require the training split")
    labels = train.labels
    counts = torch.bincount(labels, minlength=len(CLASS_IDS))
    if (counts == 0).any():
        raise ValueError("Balanced sampling requires every class in training")
    return counts[labels].to(torch.float64).reciprocal()


def create_dataloaders(directory=DEFAULT_PROCESSED_DIR, config=None):
    """Create train and validation loaders. drop_last applies to training only."""
    config = load_dataloader_config() if config is None else config
    train = MotionDataset(directory, "train")
    validation = MotionDataset(directory, "validation")
    balanced = config.train_sampling == "balanced"
    sampler = None
    if balanced:
        sampler = WeightedRandomSampler(
            training_sample_weights(train), num_samples=len(train), replacement=True,
            generator=torch.Generator().manual_seed(config.seed),
        )
    options = dict(batch_size=config.batch_size, num_workers=config.num_workers, pin_memory=config.pin_memory)
    train_loader = DataLoader(
        train, shuffle=not balanced, sampler=sampler, drop_last=config.drop_last,
        generator=torch.Generator().manual_seed(config.seed), **options,
    )
    validation_loader = DataLoader(
        validation, shuffle=False, drop_last=False,
        generator=torch.Generator().manual_seed(config.seed), **options,
    )
    return train_loader, validation_loader
