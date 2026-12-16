"""Flattened class-conditioned MLP for DDPM epsilon prediction."""

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.loader import ROOT, load_config
from humodiff.data.representation import DEFAULT_REPRESENTATION_CONFIG, load_representation_config
from humodiff.data.windowing import validate_window_config
from humodiff.diffusion.scheduler import DEFAULT_DIFFUSION_CONFIG, load_diffusion_config
from humodiff.models.embeddings import (
    FLOAT_DTYPES,
    INDEX_DTYPES,
    SinusoidalTimestepEmbedding,
    validate_embedding_settings,
)

DEFAULT_MODEL_CONFIG = ROOT / "configs/model.yaml"
DEFAULT_PREPROCESSING_CONFIG = ROOT / "configs/preprocessing.yaml"


@dataclass(frozen=True)
class ConditionalMLPConfig:
    """Resolved tensor contract, diffusion convention, and architecture."""

    representation: str
    horizon: int
    fps: int
    motion_dim: int
    class_names: tuple[str, ...]
    num_timesteps: int
    timestep_embedding_dim: int
    timestep_frequency_base: float
    class_embedding_dim: int
    hidden_dims: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in ("horizon", "fps", "motion_dim", "num_timesteps", "class_embedding_dim"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.hidden_dims, tuple) or not self.hidden_dims
            or any(type(width) is not int or width < 1 for width in self.hidden_dims)
        ):
            raise ValueError("hidden_dims must contain positive integers")
        if not isinstance(self.class_names, tuple) or not self.class_names:
            raise ValueError("class_names must contain names in class ID order")
        if any(not isinstance(name, str) or not name for name in self.class_names):
            raise ValueError("class_names must contain nonempty strings")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be unique")
        validate_embedding_settings(self.timestep_embedding_dim, self.timestep_frequency_base)

    @property
    def class_mapping(self) -> dict[str, int]:
        return {name: class_id for class_id, name in enumerate(self.class_names)}

    @property
    def motion_size(self) -> int:
        return self.horizon * self.motion_dim

    @property
    def conditioned_size(self) -> int:
        return self.motion_size + self.timestep_embedding_dim + self.class_embedding_dim


def load_model_config(
    path: str | Path = DEFAULT_MODEL_CONFIG,
    *,
    preprocessing_path: str | Path = DEFAULT_PREPROCESSING_CONFIG,
    representation_path: str | Path = DEFAULT_REPRESENTATION_CONFIG,
    diffusion_path: str | Path = DEFAULT_DIFFUSION_CONFIG,
) -> ConditionalMLPConfig:
    """Read architecture settings and resolve shared dimensions from their sources."""
    with Path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    architecture = document.get("model") if isinstance(document, dict) else None
    expected = {"timestep_embedding_dim", "timestep_frequency_base", "class_embedding_dim", "hidden_dims"}
    if not isinstance(architecture, dict) or set(architecture) != expected:
        raise ValueError(f"Expected the model architecture fields {', '.join(sorted(expected))}")
    if not isinstance(architecture["hidden_dims"], list):
        raise ValueError("hidden_dims must be a YAML list")

    dataset = load_config()
    representation = load_representation_config(representation_path)
    diffusion = load_diffusion_config(diffusion_path)
    with Path(preprocessing_path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    preprocessing = document.get("preprocessing") if isinstance(document, dict) else None
    if not isinstance(preprocessing, dict) or preprocessing.get("representation") != representation["name"]:
        raise ValueError("Preprocessing representation must match the motion representation configuration")
    window = preprocessing.get("window")
    if not isinstance(window, dict) or set(window) != {"horizon", "stride"}:
        raise ValueError("Expected horizon and stride in preprocessing.window")
    validate_window_config(**window)

    if (
        any(type(value) is not int for value in CLASS_IDS.values())
        or set(CLASS_IDS.values()) != set(range(len(CLASS_IDS)))
    ):
        raise ValueError("Dataset class IDs must be contiguous integers starting at zero")
    class_names = tuple(sorted(CLASS_IDS, key=CLASS_IDS.__getitem__))
    return ConditionalMLPConfig(
        representation=representation["name"],
        horizon=window["horizon"],
        fps=dataset["fps"],
        motion_dim=representation["num_features"],
        class_names=class_names,
        num_timesteps=diffusion.num_timesteps,
        timestep_embedding_dim=architecture["timestep_embedding_dim"],
        timestep_frequency_base=architecture["timestep_frequency_base"],
        class_embedding_dim=architecture["class_embedding_dim"],
        hidden_dims=tuple(architecture["hidden_dims"]),
    )


class ConditionalMLP(nn.Module):
    """Predict an epsilon tensor with the same (B, H, D) shape as noisy motion."""

    def __init__(self, config: ConditionalMLPConfig | None = None) -> None:
        super().__init__()
        self.config = load_model_config() if config is None else config
        self.flatten_motion = nn.Flatten(start_dim=1)
        self.timestep_embedding = SinusoidalTimestepEmbedding(
            self.config.timestep_embedding_dim, self.config.timestep_frequency_base,
        )
        self.class_embedding = nn.Embedding(len(self.config.class_names), self.config.class_embedding_dim)
        widths = (self.config.conditioned_size, *self.config.hidden_dims)
        layers: list[nn.Module] = []
        for in_features, out_features in zip(widths[:-1], widths[1:], strict=True):
            layers.extend((nn.Linear(in_features, out_features), nn.SiLU()))
        layers.append(nn.Linear(widths[-1], self.config.motion_size))
        self.denoiser = nn.Sequential(*layers)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, class_id: torch.Tensor) -> torch.Tensor:
        """Use integer diffusion timesteps in 1..T and integer class IDs of shape (B,)."""
        self._validate_inputs(x_t, t, class_id)
        motion = self.flatten_motion(x_t)
        time = self.timestep_embedding(t, dtype=x_t.dtype, validate_values=False)
        condition = self.class_embedding(class_id)
        return self.denoiser(torch.cat((motion, time, condition), dim=-1)).reshape_as(x_t)

    def _validate_inputs(self, x_t: torch.Tensor, t: torch.Tensor, class_id: torch.Tensor) -> None:
        config = self.config
        if (
            not isinstance(x_t, torch.Tensor) or x_t.layout != torch.strided or x_t.ndim != 3
            or not len(x_t) or x_t.shape[1:] != (config.horizon, config.motion_dim)
        ):
            raise ValueError(f"x_t must have shape (B, {config.horizon}, {config.motion_dim}) with B > 0")
        weight = self.class_embedding.weight
        if x_t.dtype not in FLOAT_DTYPES or x_t.dtype != weight.dtype or x_t.device != weight.device:
            raise ValueError("x_t must match the model device and floating-point dtype")
        for name, values in (("t", t), ("class_id", class_id)):
            if (
                not isinstance(values, torch.Tensor) or values.layout != torch.strided
                or values.shape != (len(x_t),) or values.dtype not in INDEX_DTYPES
            ):
                raise ValueError(f"{name} must be an int32 or int64 tensor of shape (B,)")
            if values.device != x_t.device:
                raise ValueError(f"{name} must be on the same device as x_t")

        # Read all value checks together for actionable errors with one CUDA sync.
        checks = torch.stack((
            ((t < 1) | (t > config.num_timesteps)).any(),
            ((class_id < 0) | (class_id >= len(config.class_names))).any(),
            ~torch.isfinite(x_t).all(),
        )).tolist()
        if checks[0]:
            raise ValueError(f"t must contain diffusion timesteps in [1, {config.num_timesteps}]")
        if checks[1]:
            raise ValueError(f"class_id must be in [0, {len(config.class_names) - 1}]")
        if checks[2]:
            raise ValueError("x_t must contain finite values")
