"""Manual CPU verification for Lesson 4.4."""

import argparse
import hashlib
import json
import math
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterator

import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from humodiff.data.annotation import write_json_atomic
from humodiff.data.dataloader import create_dataloaders
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR
from humodiff.data.loader import ROOT
from humodiff.diffusion import DDPMScheduler, load_diffusion_config
from humodiff.models import AnalyticalSkipMLP, ConditionalMLP, build_mlp, load_model_config
from humodiff.models.analytical_skip import load_model_architecture
from humodiff.training.config import load_training_config
from humodiff.training.trainer import Trainer

REPORT_PATH = ROOT / "results/models/mlp/v0.1/verification_report.json"
SEED = 42
EXPECTED_PARAMETERS = {
    "timestep_embedding": 0,
    "class_embedding": 192,
    "denoiser.0": 1_204_736,
    "denoiser.2": 262_656,
    "denoiser.4": 262_656,
    "denoiser.6": 1_108_080,
}
Batch = tuple[torch.Tensor, torch.Tensor]
ShapeTrace = dict[str, dict[str, list[int]]]


def file_digests(directory: Path) -> dict[str, str]:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"No processed dataset files found under {directory}")
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def architecture_report(model: ConditionalMLP) -> dict:
    measured = {
        name: sum(param.numel() for param in model.get_submodule(name).parameters() if param.requires_grad)
        for name in EXPECTED_PARAMETERS
    }
    parameters = [param for param in model.parameters() if param.requires_grad]
    count = sum(param.numel() for param in parameters)
    require(measured == EXPECTED_PARAMETERS and count == sum(EXPECTED_PARAMETERS.values()),
            f"Unexpected parameter count or breakdown. Observed {count:,}, {measured}")
    memory = sum(param.numel() * param.element_size() for param in parameters)
    return {"trainable_parameters": count, "breakdown": measured, "parameter_bytes": memory,
            "parameter_mib": memory / (1024 ** 2), "config": asdict(model.config),
            "class_mapping": model.config.class_mapping}


@contextmanager
def observe_shapes(model: ConditionalMLP) -> Iterator[ShapeTrace]:
    shapes: ShapeTrace = {}
    modules = [
        ("flatten_motion", model.flatten_motion),
        ("timestep_embedding", model.timestep_embedding),
        ("class_embedding", model.class_embedding),
        *((f"denoiser.{name}", module) for name, module in model.denoiser.named_children()),
    ]

    def capture(name: str):
        def hook(_module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            shapes[name] = {"input": list(args[0].shape), "output": list(output.shape)}
        return hook

    handles = [module.register_forward_hook(capture(name)) for name, module in modules]
    try:
        yield shapes
    finally:
        for handle in handles:
            handle.remove()


def expected_shapes(model: ConditionalMLP, size: int) -> ShapeTrace:
    config = model.config
    result = {
        "flatten_motion": {"input": [size, config.horizon, config.motion_dim], "output": [size, config.motion_size]},
        "timestep_embedding": {"input": [size], "output": [size, config.timestep_embedding_dim]},
        "class_embedding": {"input": [size], "output": [size, config.class_embedding_dim]},
    }
    incoming = config.conditioned_size
    for index, width in enumerate(config.hidden_dims):
        result[f"denoiser.{2 * index}"] = {"input": [size, incoming], "output": [size, width]}
        result[f"denoiser.{2 * index + 1}"] = {"input": [size, width], "output": [size, width]}
        incoming = width
    result[f"denoiser.{2 * len(config.hidden_dims)}"] = {
        "input": [size, incoming], "output": [size, config.motion_size],
    }
    return result


@torch.no_grad()
def inspect_loader(model: ConditionalMLP, scheduler: DDPMScheduler, loader: DataLoader, seed: int) -> tuple[dict, Batch]:
    model.eval()
    config = model.config
    dataset = loader.dataset
    require(
        dataset.horizon == config.horizon and dataset.fps == config.fps
        and dataset.preprocessing["representation"] == config.representation
        and dataset.preprocessing["class_mapping"] == config.class_mapping
        and scheduler.num_timesteps == config.num_timesteps
        and scheduler.config.prediction_type == "epsilon",
        f"{dataset.split} dataset or diffusion metadata disagrees with the model",
    )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    batch_sizes, traces_by_size, losses = [], {}, []
    classes = torch.zeros(len(config.class_names), dtype=torch.int64, device="cpu")
    first_batch = None
    with observe_shapes(model) as trace:
        for motion, class_id in loader:
            if first_batch is None:
                first_batch = (motion, class_id)
            size = len(motion)
            require(motion.shape == (size, config.horizon, config.motion_dim) and motion.dtype == torch.float32
                    and motion.device.type == class_id.device.type == "cpu"
                    and class_id.shape == (size,) and class_id.dtype == torch.int64,
                    f"Unexpected {dataset.split} batch shape, dtype or device")
            t = scheduler.sample_timesteps(size, device=motion.device, generator=generator)
            epsilon = torch.randn(motion.shape, dtype=motion.dtype, device=motion.device, generator=generator)
            x_t = scheduler.add_noise(motion, t, epsilon)
            trace.clear()
            predicted = model(x_t, t, class_id)
            require(trace == expected_shapes(model, size), f"Unexpected intermediate shapes for {dataset.split}")
            require(predicted.shape == epsilon.shape and predicted.dtype == epsilon.dtype
                    and predicted.device == epsilon.device and bool(torch.isfinite(predicted).all()),
                    f"Invalid epsilon prediction for {dataset.split}")
            loss = F.mse_loss(predicted, epsilon).item()
            require(math.isfinite(loss), f"Nonfinite epsilon MSE for {dataset.split}")
            traces_by_size[str(size)] = {
                **trace, "reshape_prediction": {"input": [size, config.motion_size], "output": list(predicted.shape)},
            }
            classes += torch.bincount(class_id, minlength=len(config.class_names))
            batch_sizes.append(size)
            losses.append(loss)

    if first_batch is None:
        raise ValueError(f"No batches for {dataset.split}")
    require(len(batch_sizes) == len(loader) and sum(batch_sizes) == len(dataset),
            f"{dataset.split} does not cover the configured split size")
    require(loader.batch_size in batch_sizes and any(size < loader.batch_size for size in batch_sizes),
            f"{dataset.split} must include full and incomplete batches in the pilot")
    require(bool((classes > 0).all()), f"{dataset.split} must cover every class")
    return {
        "status": "PASS", "examples": sum(batch_sizes), "batch_sizes": batch_sizes,
        "dtype": str(first_batch[0].dtype), "loss_by_batch": losses,
        "mean_epsilon_mse": sum(loss * size for loss, size in zip(losses, batch_sizes, strict=True)) / sum(batch_sizes),
        "class_counts": dict(zip(config.class_names, classes.tolist(), strict=True)),
        "shapes_by_batch_size": traces_by_size,
    }, first_batch


def inspect_temporary_step(model: ConditionalMLP, scheduler: DDPMScheduler, batch: Batch) -> dict:
    # A separate instance keeps the model used for the DataLoader checks read-only.
    torch.manual_seed(SEED + 3)
    probe = ConditionalMLP(model.config).cpu().train()
    motion, class_id = batch
    generator = torch.Generator(device="cpu").manual_seed(SEED + 4)
    step = min(500, scheduler.num_timesteps)
    t = torch.full_like(class_id, step)
    epsilon = torch.randn(motion.shape, dtype=motion.dtype, device=motion.device, generator=generator)
    x_t = scheduler.add_noise(motion, t, epsilon)
    optimizer = torch.optim.SGD(probe.parameters(), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    predicted = probe(x_t, t, class_id)
    loss = F.mse_loss(predicted, epsilon)
    require(bool(torch.isfinite(loss)), "Nonfinite loss in temporary model")
    loss.backward()

    parameters = {name: param for name, param in probe.named_parameters() if param.requires_grad}
    gradients = {}
    for name, param in parameters.items():
        grad = param.grad
        require(grad is not None and grad.shape == param.shape and bool(torch.isfinite(grad).all()),
                f"Missing or nonfinite gradient for {name}")
        gradients[name] = grad.abs().max().item()
    embedding_key = "class_embedding.weight"
    require(gradients[embedding_key] > 0, "Class embedding received zero gradient")

    with torch.no_grad():
        previous = scheduler.reverse_step(x_t, t, predicted.detach(), generator=generator)
        require(previous.shape == motion.shape and previous.dtype == motion.dtype
                and previous.device == motion.device and bool(torch.isfinite(previous).all()),
                "Reverse DDPM transition produced an invalid tensor")
        before = {name: param.detach().clone() for name, param in parameters.items()}
        optimizer.step()
        changes = {name: (param - before[name]).abs().max().item() for name, param in parameters.items()}
        require(all(math.isfinite(value) for value in changes.values()) and changes[embedding_key] > 0
                and any(changes[name] > 0 for name in changes if name.startswith("denoiser.")),
                "Temporary SGD step must update the class embedding and MLP using finite values")
    return {
        "status": "PASS", "device": "cpu", "epsilon_mse": loss.item(),
        "max_abs_gradient_by_parameter": gradients,
        "max_abs_parameter_change_by_parameter": changes,
        "reverse_timestep": step, "reverse_shape": list(previous.shape),
        "optimizer": "SGD", "learning_rate": 0.01, "optimizer_steps": 1,
    }


def inspect_epoch_zero(path):
    torch.manual_seed(SEED)
    scheduler = DDPMScheduler(load_diffusion_config())
    model = build_mlp(load_model_config(path), scheduler, load_model_architecture(path)).eval()
    if not isinstance(model, AnalyticalSkipMLP):
        raise ValueError("Epoch-zero comparison requires an analytical-skip model configuration")
    validation = create_dataloaders()[1]
    config = replace(load_training_config(), device="cpu")
    metrics = Trainer(model, scheduler, config, torch.device("cpu")).validate(validation)
    diagnostics = metrics["analytical_skip"]
    require(diagnostics["max_abs_residual_prediction"] == 0,
            "The epoch-zero residual is nonzero")
    require(metrics["macro_mse"] == diagnostics["analytical_macro_epsilon_mse"],
            "Epoch-zero validation does not match the analytical control")
    return {"architecture": model.architecture, **architecture_report(model), "validation": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch-zero", type=Path, metavar="MODEL_CONFIG",
                        help="Inspect the residual initializer and matched validation without writing an experiment")
    args = parser.parse_args()
    if args.epoch_zero is not None:
        try:
            print(json.dumps(inspect_epoch_zero(args.epoch_zero), indent=2))
            return 0
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, yaml.YAMLError) as error:
            print(f"Epoch-zero inspection failed: {error}", file=sys.stderr)
            return 1
    report = {"status": "FAIL", "device": "cpu", "seed": SEED}
    try:
        before = file_digests(DEFAULT_PROCESSED_DIR)
        torch.manual_seed(SEED)
        model = ConditionalMLP(load_model_config()).cpu()
        scheduler = DDPMScheduler(load_diffusion_config())
        report["architecture"] = architecture_report(model)
        print(f"[PASS] Architecture: {report['architecture']['trainable_parameters']:,} trainable parameters")
        train, validation = create_dataloaders()
        train_report, train_batch = inspect_loader(model, scheduler, train, SEED + 1)
        report["train"] = train_report
        print(f"[PASS] Train: batch sizes {train_report['batch_sizes']}, "
              f"class counts {train_report['class_counts']}, epsilon MSE {train_report['mean_epsilon_mse']:.6f}")
        validation_report, _ = inspect_loader(model, scheduler, validation, SEED + 2)
        report["validation"] = validation_report
        print(f"[PASS] Validation: batch sizes {validation_report['batch_sizes']}, "
              f"class counts {validation_report['class_counts']}, "
              f"epsilon MSE {validation_report['mean_epsilon_mse']:.6f}")
        report["temporary_step"] = inspect_temporary_step(model, scheduler, train_batch)
        print("[PASS] Backward, finite gradients, reverse transition, and one temporary SGD step")
        require(file_digests(DEFAULT_PROCESSED_DIR) == before, "Processed dataset files changed during inspection")
        report["processed_files"] = {"status": "PASS", "count": len(before), "sha256": before}
        print(f"[PASS] Processed dataset checksums: {len(before)} files")
        report["status"] = "PASS"
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, yaml.YAMLError) as error:
        report["error"] = str(error)
        print(f"[FAIL] {error}", file=sys.stderr)

    report["cuda_integration"] = {"status": "SKIPPED", "reason": "Lesson 4.4 integration runs on CPU"}
    print("[SKIPPED] CUDA integration in the CPU inspection")
    try:
        write_json_atomic(REPORT_PATH, report)
    except (OSError, ValueError) as error:
        print(f"[FAIL] Could not write the verification report: {error}", file=sys.stderr)
        return 1
    print(f"[{report['status']}] Lesson 4.4 report: {REPORT_PATH}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
