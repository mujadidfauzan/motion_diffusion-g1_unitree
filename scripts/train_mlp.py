"""Train the first HUMODIFF MLP DDPM or resume a trusted last.pt."""

import argparse
import sys
from pathlib import Path

import yaml

from humodiff.data.annotation import write_json_atomic
from humodiff.data.dataloader import create_dataloaders
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR
from humodiff.data.loader import ROOT
from humodiff.diffusion import DDPMScheduler, load_diffusion_config
from humodiff.models import build_mlp, load_model_config
from humodiff.models.analytical_skip import load_model_architecture
from humodiff.models.conditional_mlp import DEFAULT_MODEL_CONFIG
from humodiff.training.checkpoint import load_checkpoint
from humodiff.training.config import (
    DEFAULT_TRAINING_CONFIG, RUNS_DIR, dataset_fingerprint, file_sha256, fingerprint_mapping,
    load_training_config, new_run_directory, resolve_device, training_loader_config, validate_dataset_contract,
)
from humodiff.training.reproducibility import seed_everything
from humodiff.training.run import fit
from humodiff.training.trainer import Trainer

CONFIG_SOURCES = ("dataset", "representation", "preprocessing", "model", "diffusion", "dataloader")


def verify_smoke_checkpoints(directory: Path, summary: dict) -> None:
    checkpoints = directory / "checkpoints"
    latest = load_checkpoint(checkpoints / "last.pt")
    best = load_checkpoint(checkpoints / "best.pt")
    steps = latest["optimizer_state_dict"]["state"]
    if (
        summary["completed_epochs"] != 2 or latest["completed_epoch"] != 2
        or latest["global_step"] != summary["expected_global_step"]
        or len(steps) != len(latest["model_state_dict"])
        or any(state["step"].item() != latest["global_step"] for state in steps.values())
        or best["completed_epoch"] != summary["best_epoch"]
        or best["best_val_macro_mse"] != summary["best_val_macro_mse"]
        or not any((directory / "tensorboard").glob("events.out.tfevents.*"))
    ):
        raise ValueError("Smoke checkpoint, AdamW step count, or TensorBoard verification failed")
    summary["smoke_checkpoints"] = "verified"
    write_json_atomic(directory / "summary.json", summary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--run-id", help="Name of a new, unused experiment directory")
    parser.add_argument("--resume", type=Path, help="Continue the original run from its trusted checkpoints/last.pt")
    parser.add_argument("--device", help="cpu, cuda, or cuda:N")
    parser.add_argument("--epochs", type=int, help="Total target epochs, including epochs already completed")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validation-seed", type=int)
    parser.add_argument("--train-sampling", choices=("balanced", "standard"))
    parser.add_argument("--smoke", action="store_true", help="Check a fresh two-epoch run and reload its checkpoints")
    args = parser.parse_args()
    if (args.run_id is None) == (args.resume is None):
        parser.error("Supply a new --run-id or --resume path")
    if args.smoke and args.resume is not None:
        parser.error("--smoke requires a new run")
    try:
        config = load_training_config(
            args.config, device=args.device, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, seed=args.seed, validation_seed=args.validation_seed,
            train_sampling=args.train_sampling,
        )
        if args.smoke and config.epochs != 2:
            raise ValueError("--smoke requires --epochs 2")
        device = resolve_device(config.device)
        seed_everything(config.seed, device)
        model_config = load_model_config(args.model_config)
        architecture = load_model_architecture(args.model_config)
        diffusion = load_diffusion_config()
        dl_config = training_loader_config(config)
        dataset_path = args.dataset.resolve()
        snapshot = dataset_fingerprint(dataset_path)
        train, validation = create_dataloaders(dataset_path, dl_config)
        for loader in (train, validation):
            validate_dataset_contract(loader.dataset, model_config, diffusion, config)
        config_hashes = {
            name: file_sha256(args.model_config if name == "model" else ROOT / f"configs/{name}.yaml")
            for name in CONFIG_SOURCES
        }
        config_hashes["training"] = file_sha256(args.config)
        if args.resume is None:
            directory = new_run_directory(RUNS_DIR, args.run_id)
        else:
            checkpoint = args.resume
            if checkpoint.name != "last.pt" or checkpoint.parent.name != "checkpoints" or not checkpoint.is_file():
                raise ValueError("--resume must point to a run's checkpoints/last.pt")
            if checkpoint.is_symlink():
                raise ValueError("--resume requires a regular checkpoint, not a symbolic link")
            directory = checkpoint.parent.parent.resolve()
        scheduler = DDPMScheduler(diffusion)
        trainer = Trainer(build_mlp(model_config, scheduler, architecture), scheduler, config, device)
        print(f"Run: {directory} | device={device} | train_batches={len(train)} | validation_batches={len(validation)}",
              flush=True)
        summary = fit(
            trainer, train, validation, directory, snapshot, vars(dl_config),
            {"sha256": fingerprint_mapping(config_hashes), "files": config_hashes},
            resume=args.resume is not None, dataset_directory=dataset_path,
        )
        if args.smoke:
            try:
                verify_smoke_checkpoints(directory, summary)
            except Exception as error:
                summary.update(status="failed", smoke_checkpoints="failed", error=str(error))
                write_json_atomic(directory / "summary.json", summary)
                raise
        print(f"[PASS] {summary['global_step']} optimizer updates. Summary: {directory / 'summary.json'}")
    except KeyboardInterrupt:
        print("Interrupted. Resume from checkpoints/last.pt if the run committed an epoch.", file=sys.stderr)
        return 130
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, FloatingPointError, yaml.YAMLError) as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
