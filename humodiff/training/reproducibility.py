"""Independent RNG streams and full epoch-boundary RNG snapshots."""

import os
import platform
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_everything(seed: int, device: torch.device) -> None:
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def loader_generators(train: DataLoader, validation: DataLoader) -> dict[str, torch.Generator]:
    """Capture the streams used by both loaders and their samplers."""
    generators = {}
    for name, loader in (("train", train), ("validation", validation)):
        if loader.generator is None:
            raise ValueError(f"{name} DataLoader requires an explicit generator")
        generators[f"{name}_loader"] = loader.generator
        sampler = getattr(loader.sampler, "generator", None)
        if sampler is not None:
            generators[f"{name}_sampler"] = sampler
    return generators


def capture_rng(device: torch.device, generators: dict[str, torch.Generator]) -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "generators": {name: generator.get_state() for name, generator in generators.items()},
    }


def restore_rng(state: dict, device: torch.device, generators: dict[str, torch.Generator]) -> None:
    if set(generators) != set(state["generators"]):
        raise ValueError("Checkpoint RNG streams do not match the current loaders and trainer")
    if device.type == "cuda":
        if state["torch_cuda"] is None or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Checkpoint CUDA RNG states do not match the visible device count")
    elif state["torch_cuda"] is not None:
        raise ValueError("A CUDA RNG snapshot cannot be resumed on CPU")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])


def environment_info(device: torch.device) -> dict:
    info = {
        "python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "device": str(device), "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        info.update(gpu_name=torch.cuda.get_device_name(device),
                    gpu_capability=list(torch.cuda.get_device_capability(device)),
                    visible_cuda_devices=torch.cuda.device_count(),
                    cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    return info
