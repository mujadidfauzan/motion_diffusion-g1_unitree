"""Checkpoint-bound inference and independently seeded ancestral DDPM sampling."""

import re
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch import nn

from humodiff.data.annotation import CLASS_IDS, read_json
from humodiff.data.loader import ROOT
from humodiff.data.normalization import NormalizationStats
from humodiff.data.representation import NUM_FEATURES, REPRESENTATION_NAME, load_representation_config
from humodiff.diffusion import DDPMScheduler, DiffusionConfig, load_diffusion_config
from humodiff.models import AnalyticalEpsilonPredictor, AnalyticalSkipMLP, ConditionalMLPConfig, build_mlp
from humodiff.models.analytical_skip import VANILLA_MLP
from humodiff.training.checkpoint import checkpoint_architecture, load_checkpoint
from humodiff.training.config import dataset_fingerprint, file_sha256

DEFAULT_SAMPLING_CONFIG = ROOT / "configs/sampling.yaml"
SAMPLING_DIR = ROOT / "results/sampling/mlp_ddpm/v0.1"


def validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Every seed must be an unsigned 64-bit integer")


@dataclass(frozen=True)
class SamplingConfig:
    checkpoint: str | None
    device: str
    sampler: str
    num_timesteps: int
    classes: tuple[str, ...]
    seeds: tuple[int, ...]
    fps: int
    horizon: int
    features: int
    representation: str

    def __post_init__(self) -> None:
        for name in ("num_timesteps", "fps", "horizon", "features"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.sampler != "ancestral_ddpm":
            raise ValueError("The supported sampler is ancestral_ddpm")
        if self.representation != REPRESENTATION_NAME or self.features != NUM_FEATURES:
            raise ValueError(f"Sampling requires {REPRESENTATION_NAME} with {NUM_FEATURES} features")
        if self.checkpoint is not None and (not isinstance(self.checkpoint, str) or not self.checkpoint.strip()):
            raise ValueError("Specify a local checkpoint path")
        if not isinstance(self.device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.device):
            raise ValueError("device must be cpu, cuda, or cuda:N")
        if (
            not isinstance(self.classes, tuple) or not self.classes
            or any(not isinstance(name, str) or name not in CLASS_IDS for name in self.classes)
            or len(set(self.classes)) != len(self.classes)
        ):
            raise ValueError("Select unique class names from walk, jump, and run")
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("Select at least one seed")
        for seed in self.seeds:
            validate_seed(seed)
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Select unique seeds")


def load_sampling_config(path: Path = DEFAULT_SAMPLING_CONFIG) -> SamplingConfig:
    with Path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    config = document.get("sampling") if isinstance(document, dict) else None
    if not isinstance(config, dict) or set(config) != {field.name for field in fields(SamplingConfig)}:
        raise ValueError("Sampling YAML must contain the sampling settings")
    if not isinstance(config["classes"], list) or not isinstance(config["seeds"], list):
        raise ValueError("classes and seeds must be YAML lists")
    return SamplingConfig(**{**config, "classes": tuple(config["classes"]), "seeds": tuple(config["seeds"])})


@dataclass(frozen=True)
class InferenceBundle:
    model: nn.Module
    scheduler: DDPMScheduler
    normalization: NormalizationStats
    checkpoint: dict | None
    dataset: dict

    @property
    def architecture(self):
        return getattr(self.model, "architecture", VANILLA_MLP)


@dataclass(frozen=True)
class AnalyticalMotionConfig:
    representation: str
    horizon: int
    motion_dim: int
    fps: int
    num_timesteps: int
    class_names: tuple[str, ...] = tuple(CLASS_IDS)

    @property
    def class_mapping(self):
        return {name: index for index, name in enumerate(self.class_names)}


def _validate_contract(model, diffusion, sampling, preprocessing) -> None:
    if not isinstance(preprocessing, dict):
        raise ValueError("Expected processed dataset metadata")
    representation = load_representation_config()
    if (
        model.representation != sampling.representation or model.horizon != sampling.horizon
        or model.motion_dim != sampling.features or model.fps != sampling.fps
        or model.class_mapping != CLASS_IDS
        or representation["name"] != model.representation
        or representation["num_features"] != model.motion_dim
    ):
        raise ValueError("Checkpoint architecture or class mapping disagrees with the sampling contract")
    if model.num_timesteps != diffusion.num_timesteps or diffusion.num_timesteps != sampling.num_timesteps:
        raise ValueError("Checkpoint model, diffusion schedule, and sampling timestep counts must agree")
    if (
        preprocessing["representation"] != model.representation or preprocessing["fps"] != model.fps
        or preprocessing["window"]["horizon"] != model.horizon or preprocessing["class_mapping"] != CLASS_IDS
        or preprocessing["motion_dtype"] != "float32"
    ):
        raise ValueError("Processed dataset metadata disagrees with the checkpoint")


def _load_inference_normalization(dataset_dir, sampling, model_config, diffusion, fingerprint):
    preprocessing = read_json(dataset_dir / "preprocessing.json", None)
    _validate_contract(model_config, diffusion, sampling, preprocessing)
    norm_path = dataset_dir / "normalization.json"
    record = read_json(norm_path, None)
    if not isinstance(record, dict):
        raise ValueError("Expected saved normalization statistics")
    stats = NormalizationStats.from_dict(record)
    if (
        record["fit_split"] != "train" or record["ddof"] != 0
        or stats.min_std != preprocessing["normalization"]["min_std"]
        or stats.frame_count % model_config.horizon
        or not np.array_equal(stats.scale, record["scale"])
        or file_sha256(norm_path) != fingerprint["files"]["normalization.json"]
        or file_sha256(dataset_dir / "preprocessing.json") != fingerprint["files"]["preprocessing.json"]
    ):
        raise ValueError("Saved training normalization metadata is incompatible")
    return stats


def load_analytical_bundle(dataset_dir, sampling, diffusion=None):
    """Build a parameter-free control. Dataset metadata is used for decoding."""
    if sampling.checkpoint is not None:
        raise ValueError("Analytical-only sampling requires checkpoint=null")
    diffusion = load_diffusion_config() if diffusion is None else diffusion
    config = AnalyticalMotionConfig(sampling.representation, sampling.horizon, sampling.features,
                                    sampling.fps, sampling.num_timesteps)
    fingerprint = dataset_fingerprint(dataset_dir)
    stats = _load_inference_normalization(dataset_dir, sampling, config, diffusion, fingerprint)
    scheduler = DDPMScheduler(diffusion)
    return InferenceBundle(AnalyticalEpsilonPredictor(config, scheduler).eval(), scheduler, stats, None, fingerprint)


def load_inference_bundle(path: Path, dataset_dir: Path, sampling: SamplingConfig,
                          device: torch.device, *, expected_architecture=None) -> InferenceBundle:
    """Load weights and saved settings from a trusted local training checkpoint."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular, trusted local checkpoint file: {path}")
    checksum = file_sha256(path)
    state = load_checkpoint(path)
    if file_sha256(path) != checksum:
        raise ValueError("Checkpoint changed while it was being read")
    compatibility = state["compatibility"]
    architecture = checkpoint_architecture(state)
    if expected_architecture is not None and architecture != expected_architecture:
        raise ValueError("Checkpoint architecture does not match the requested model")
    model_values = compatibility["model"]
    diffusion_values = compatibility["diffusion"]
    if model_values != state["model_config"] or set(model_values) != {f.name for f in fields(ConditionalMLPConfig)}:
        raise ValueError("Checkpoint model configuration is incomplete or inconsistent")
    if set(diffusion_values) != {f.name for f in fields(DiffusionConfig)}:
        raise ValueError("Checkpoint is missing resolved diffusion settings")
    model_config = ConditionalMLPConfig(**model_values)
    diffusion = DiffusionConfig(**diffusion_values)
    fingerprint = dataset_fingerprint(dataset_dir)
    if not fingerprint["sha256"] == state["dataset_fingerprint"] == compatibility["dataset_fingerprint"]:
        raise ValueError("Processed dataset fingerprint does not match the checkpoint")
    stats = _load_inference_normalization(dataset_dir, sampling, model_config, diffusion, fingerprint)

    # Model construction draws a CPU initializer. Keep that draw outside the caller's RNG stream.
    scheduler = DDPMScheduler(diffusion)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = build_mlp(model_config, scheduler, architecture).float()
    weights = state["model_state_dict"]
    for name, weight in weights.items():
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32 or not torch.isfinite(weight).all():
            raise ValueError(f"Checkpoint weight {name} must contain finite FP32 values")
    model.load_state_dict(weights, strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    identity = {
        "path": str(path.resolve()), "sha256": checksum,
        "epoch": state["completed_epoch"], "global_step": state["global_step"],
        "best_val_macro_mse": state["best_val_macro_mse"],
        "source_training_run": path.resolve().parent.parent.name if path.parent.name == "checkpoints" else None,
        "training_experiment": state["training_config"]["experiment_name"],
    }
    if architecture != VANILLA_MLP:
        identity["architecture"] = architecture
    return InferenceBundle(model, scheduler, stats, identity, fingerprint)


class SamplingError(RuntimeError):
    """An unsuccessful reverse transition, identified by its input timestep."""

    def __init__(self, step: int, message: str) -> None:
        self.step = step
        self.nonfinite = "finite" in message.lower()
        super().__init__(f"Reverse transition {step} -> {step - 1}: {message}")


@torch.inference_mode()
def sample_ddpm(
    model: nn.Module, scheduler: DDPMScheduler, class_id: int, seed: int,
    device: torch.device, progress: Callable[[int, int, float], None] | None = None,
) -> torch.Tensor:
    """Return one (1, H, D) normalized sample using one isolated RNG stream."""
    validate_seed(seed)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Sampling requires a CPU or CUDA device")
    config = model.config
    if type(class_id) is not int or not 0 <= class_id < len(config.class_names):
        raise ValueError("Invalid class ID")
    if config.num_timesteps != scheduler.num_timesteps:
        raise ValueError("Model and scheduler timestep counts must agree")
    if isinstance(model, (AnalyticalEpsilonPredictor, AnalyticalSkipMLP)) and model.scheduler.config != scheduler.config:
        raise ValueError("Analytical branch and sampler must use the same diffusion schedule")
    if any(param.device != device or param.dtype != torch.float32 for param in model.parameters()):
        raise ValueError("Model parameters must be FP32 on the sampling device")

    model.eval()
    start = perf_counter()
    generator = torch.Generator(device=device).manual_seed(seed)
    state = torch.randn((1, config.horizon, config.motion_dim), dtype=torch.float32,
                        device=device, generator=generator)
    label = torch.tensor([class_id], dtype=torch.long, device=device)
    total = scheduler.num_timesteps
    observe_branches = getattr(scheduler, "observe_branches", None)
    for step in range(total, 0, -1):
        timesteps = torch.full_like(label, step)
        try:
            if observe_branches is not None and isinstance(model, AnalyticalSkipMLP):
                analytical, residual = model.components(state, timesteps, label)
                observe_branches(analytical, residual)
                epsilon = analytical + residual
            else:
                epsilon = model(state, timesteps, label)
            state = scheduler.reverse_step(state, timesteps, epsilon, generator=generator)
        except (ValueError, RuntimeError) as error:
            raise SamplingError(step, str(error)) from error
        if progress is not None:
            progress(total - step + 1, total, perf_counter() - start)
    return state
