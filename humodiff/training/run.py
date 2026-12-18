"""Experiment logging and epoch-boundary checkpoint transactions."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.tensorboard import SummaryWriter

from humodiff.data.annotation import lock_annotation_directory, write_json_atomic
from humodiff.models.analytical_skip import ANALYTICAL_SKIP, VANILLA_MLP
from humodiff.training.checkpoint import SCHEMA_VERSION, load_checkpoint, save_checkpoint, validate_resume
from humodiff.training.config import dataset_fingerprint
from humodiff.training.reproducibility import capture_rng, environment_info, loader_generators, restore_rng
from humodiff.training.trainer import Trainer


def record_tensorboard(writer: SummaryWriter, row: dict) -> None:
    epoch, val = row["epoch"], row["validation"]
    writer.add_scalar("loss/val", val["mse"], epoch)
    writer.add_scalar("loss/val_macro", val["macro_mse"], epoch)
    for name, value in val["per_class_mse"].items():
        writer.add_scalar(f"loss/val_{name}", value, epoch)
        writer.add_scalar(f"counts/val_{name}", val["class_counts"][name], epoch)
    if row["train"] is not None:
        train = row["train"]
        writer.add_scalar("loss/train", train["mse"], epoch)
        writer.add_scalar("train/gradient_norm", train["gradient_norm"], epoch)
        writer.add_scalar("train/gradient_norm_max", train["gradient_norm_max"], epoch)
        writer.add_scalar("train/learning_rate", train["learning_rate"], epoch)
        writer.add_scalar("train/epoch_seconds", row["epoch_seconds"], epoch)
        for name, count in train["class_counts"].items():
            writer.add_scalar(f"counts/train_{name}", count, epoch)
    for split in ("train", "validation"):
        metrics = row[split]
        if metrics and "analytical_skip" in metrics:
            for name, value in metrics["analytical_skip"].items():
                if isinstance(value, (float, int)):
                    writer.add_scalar(f"analytical_skip/{split}/{name}", value, epoch)
    writer.add_scalar("train/global_step", row["global_step"], epoch)
    writer.flush()


def publish_epoch_files(checkpoints: Path, state: dict, periodic_every: int) -> None:
    epoch = state["completed_epoch"]
    if state["best_epoch"] == epoch:
        save_checkpoint(checkpoints / "best.pt", state)
    if epoch and not epoch % periodic_every:
        save_checkpoint(checkpoints / f"epoch_{epoch:04d}.pt", state)


def fit(
    trainer: Trainer,
    train: DataLoader,
    validation: DataLoader,
    directory: Path,
    dataset: dict,
    loader_config: dict,
    config_files: dict,
    *,
    resume: bool = False,
    dataset_directory: Path | None = None,
) -> dict:
    """Run or continue an experiment using last.pt as the committed epoch record."""
    if not isinstance(validation.sampler, SequentialSampler) or validation.drop_last:
        raise ValueError("Validation requires sequential sampling with every sample retained")
    generators = {**loader_generators(train, validation), **trainer.train_generators}
    train_streams = [generator for name, generator in generators.items() if name.startswith("train_")]
    if any(generators["validation_loader"] is generator for generator in train_streams):
        raise ValueError("Validation DataLoader must have its own generator")
    config = trainer.config
    training = asdict(config)
    resume_settings = {key: value for key, value in training.items() if key not in ("epochs", "device")}
    compatibility = {
        "model": asdict(trainer.model.config), "diffusion": asdict(trainer.scheduler.config),
        "training": resume_settings, "dataloader": loader_config,
        "dataset_fingerprint": dataset["sha256"], "device": str(trainer.device),
    }
    architecture = getattr(trainer.model, "architecture", VANILLA_MLP)
    compatibility["architecture"] = architecture
    checkpoints = directory / "checkpoints"
    last_path = checkpoints / "last.pt"
    metrics_path = directory / "metrics.json"
    summary_path = directory / "summary.json"
    expected_steps = len(train) * config.epochs
    summary = {
        "status": "running", "target_epochs": config.epochs,
        "expected_global_step": expected_steps, "device": str(trainer.device),
        "dataset_fingerprint": dataset["sha256"],
    }

    with lock_annotation_directory(directory):
        if not resume and last_path.exists():
            raise ValueError("This run already contains a checkpoint. Use --resume or a new run ID.")
        state = load_checkpoint(last_path) if resume else None
        if state is not None:
            validate_resume(state, compatibility, config.epochs)
            if state["global_step"] != len(train) * state["completed_epoch"]:
                raise ValueError("Resume checkpoint optimizer step count does not match its completed epoch")
            trainer.model.load_state_dict(state["model_state_dict"])
            # Optimizer.load_state_dict places moment tensors with their parameters.
            trainer.optimizer.load_state_dict(state["optimizer_state_dict"])
            trainer.global_step = state["global_step"]

        history = state["history"] if state is not None else []
        best = state["best_val_macro_mse"] if state is not None else None
        best_epoch = state["best_epoch"] if state is not None else None
        completed = state["completed_epoch"] if state is not None else -1
        writer = None
        try:
            write_json_atomic(directory / "resolved_config.json", {
                **compatibility, "training": training, "dataset": dataset, "config_files": config_files,
            })
            write_json_atomic(directory / "environment.json", environment_info(trainer.device))
            write_json_atomic(summary_path, summary)
            writer = SummaryWriter(log_dir=str(directory / "tensorboard"), purge_step=completed if resume else None)
            if state is not None:
                publish_epoch_files(checkpoints, state, config.checkpoint_every)
                write_json_atomic(metrics_path, history)
                record_tensorboard(writer, history[-1])
                restore_rng(state["rng"], trainer.device, generators)
            # Epoch zero measures the fresh initializer against the same evaluation noise bank.
            for epoch in range(completed + 1, config.epochs + 1):
                start = perf_counter()
                train_result = trainer.train_epoch(train) if epoch else None
                val = trainer.validate(validation)
                if not epoch and architecture == ANALYTICAL_SKIP:
                    if val["analytical_skip"]["max_abs_residual_prediction"] != 0:
                        raise ValueError("Epoch-zero prediction must match the analytical-only control")
                if best is None or val["macro_mse"] < best:
                    best, best_epoch = val["macro_mse"], epoch
                row = {
                    "epoch": epoch, "global_step": trainer.global_step, "train": train_result,
                    "validation": val, "epoch_seconds": perf_counter() - start,
                }
                history.append(row)
                state = {
                    "schema_version": SCHEMA_VERSION, "compatibility": compatibility, "architecture": architecture,
                    "training_config": training, "model_config": compatibility["model"],
                    "dataset_fingerprint": dataset["sha256"],
                    "model_state_dict": trainer.model.state_dict(),
                    "optimizer_state_dict": trainer.optimizer.state_dict(),
                    "completed_epoch": epoch, "global_step": trainer.global_step,
                    "best_epoch": best_epoch, "best_val_macro_mse": best, "history": history,
                    "rng": capture_rng(trainer.device, generators),
                }
                # Commit last.pt first. Its history can restore metrics and the current
                # best/periodic artifacts even after an interruption during publication.
                save_checkpoint(last_path, state)
                completed = epoch
                publish_epoch_files(checkpoints, state, config.checkpoint_every)
                write_json_atomic(metrics_path, history)
                record_tensorboard(writer, row)
                train_text = f"{train_result['mse']:.6f}" if train_result is not None else "baseline"
                print(f"epoch={epoch:04d} step={trainer.global_step:05d} train_mse={train_text} "
                      f"val_mse={val['mse']:.6f} val_macro={val['macro_mse']:.6f}", flush=True)

            if dataset_directory is not None and dataset_fingerprint(dataset_directory) != dataset:
                raise ValueError("Processed dataset fingerprint changed during training")
            if trainer.global_step != expected_steps:
                raise ValueError(f"Expected {expected_steps} optimizer steps, got {trainer.global_step}")
            if not (checkpoints / "best.pt").is_file() or not last_path.is_file():
                raise ValueError("Run is missing a best or last checkpoint")
            summary.update(status="completed", completed_epochs=completed, global_step=trainer.global_step,
                           best_epoch=best_epoch, best_val_macro_mse=best,
                           dataset_integrity="matched" if dataset_directory is not None else "not_checked")
            write_json_atomic(summary_path, summary)
        except (Exception, KeyboardInterrupt) as error:
            summary.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                           completed_epochs=completed, error=str(error))
            write_json_atomic(summary_path, summary)
            raise
        finally:
            if writer is not None:
                writer.close()
    return summary
