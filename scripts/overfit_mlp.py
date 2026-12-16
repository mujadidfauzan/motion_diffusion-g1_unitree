"""Run the two manual tiny-subset denoising experiments."""

import argparse
import math
import random
import sys
from dataclasses import asdict, replace

import matplotlib
import torch
import yaml
from torch.nn.functional import mse_loss

from humodiff.data.annotation import write_json_atomic
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset
from humodiff.diffusion import DDPMScheduler, load_diffusion_config
from humodiff.models import ConditionalMLP, load_model_config
from humodiff.training.config import RUNS_DIR, dataset_fingerprint, load_training_config, new_run_directory, validate_dataset_contract
from humodiff.training.reproducibility import make_generator, seed_everything
from humodiff.training.trainer import Trainer, make_noisy_batch


def select_windows(dataset: MotionDataset, seed: int) -> list[int]:
    rng = random.Random(seed)
    selected = []
    for class_id in dataset.preprocessing["class_mapping"].values():
        candidates = [index for index, row in enumerate(dataset.provenance) if row.class_id == class_id]
        rng.shuffle(candidates)
        unique, remaining, seen = [], [], set()
        for index in candidates:
            segment = dataset.provenance_at(index).segment_id
            (remaining if segment in seen else unique).append(index)
            seen.add(segment)
        if len(candidates) < 4:
            raise ValueError(f"Class {class_id} has fewer than four windows in the training split")
        selected.extend((unique + remaining)[:4])
    return selected


@torch.no_grad()
def evaluate(trainer: Trainer, batch: tuple, classes: torch.Tensor) -> float:
    x_t, t, targets = batch
    trainer.model.eval()
    loss = float(mse_loss(trainer.model(x_t, t, classes), targets))
    trainer.model.train()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite tiny-subset evaluation loss")
    return loss


def fixed_experiment(trainer: Trainer, motion: torch.Tensor, classes: torch.Tensor, steps: int) -> dict:
    bank = make_noisy_batch(motion, trainer.scheduler, trainer.train_generators["train_timestep"],
                            trainer.train_generators["train_noise"])
    x_t, t, target = bank
    history = [evaluate(trainer, bank, classes)]
    for _ in range(steps):
        trainer.update(x_t, t, classes, target)
        history.append(evaluate(trainer, bank, classes))
    initial, final = history[0], history[-1]
    reduction = (initial - final) / initial if initial > 0 else 0.0
    return {
        "steps": steps, "initial_mse": initial, "final_mse": final, "best_mse": min(history),
        "relative_reduction": reduction, "fixed_timesteps": t.tolist(), "loss_by_step": history,
        "status": "PASS" if final < 0.05 and reduction >= 0.90 else "FAIL",
    }


def random_experiment(trainer: Trainer, motion: torch.Tensor, classes: torch.Tensor, steps: int) -> dict:
    levels = torch.linspace(1, trainer.scheduler.num_timesteps, 6).round().long().unique()
    if len(levels) < 2:
        raise ValueError("The fixed evaluation bank requires at least two diffusion timesteps")
    bank_motion = motion.repeat(len(levels), 1, 1)
    bank_classes = classes.repeat(len(levels))
    bank_t = levels.repeat_interleave(len(motion))
    seed = trainer.config.seed + 30
    bank_noise = torch.randn(bank_motion.shape, generator=make_generator(trainer.device, seed))
    bank = (trainer.scheduler.add_noise(bank_motion, bank_t, bank_noise), bank_t, bank_noise)
    evaluation = [{"step": 0, "mse": evaluate(trainer, bank, bank_classes)}]
    history = []
    for step in range(1, steps + 1):
        x_t, t, target = make_noisy_batch(motion, trainer.scheduler, trainer.train_generators["train_timestep"],
                                           trainer.train_generators["train_noise"])
        _, loss, _ = trainer.update(x_t, t, classes, target)
        history.append(float(loss))
        if step % 50 == 0 or step == steps:
            evaluation.append({"step": step, "mse": evaluate(trainer, bank, bank_classes)})
    initial, final = evaluation[0]["mse"], evaluation[-1]["mse"]
    improvement = (initial - final) / initial if initial > 0 else 0.0
    return {
        "steps": steps, "training_mse_by_step": history, "fixed_bank_evaluation": evaluation,
        "initial_bank_mse": initial, "final_bank_mse": final,
        "relative_improvement": improvement, "fixed_bank_timesteps": levels.tolist(), "bank_seed": seed,
        "status": "PASS" if improvement > 0 else "FAIL",
    }


def save_plot(report: dict, path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(report["fixed"]["loss_by_step"], color="#1e668d", label="Fixed-target MSE")
    axes[0].axhline(0.05, linestyle="--", color="#ad4e35", label="Engineering target")
    axes[0].set_title("Fixed-noise memorization")
    random_report = report["random"]
    series = random_report["training_mse_by_step"]
    axes[1].plot(range(1, len(series) + 1), series, color="#a5b9c7", alpha=0.65, label="Training MSE")
    bank = random_report["fixed_bank_evaluation"]
    axes[1].plot([row["step"] for row in bank], [row["mse"] for row in bank],
                 color="#1e668d", marker="o", markersize=3, label="Fixed evaluation bank")
    axes[1].set_title("Random-noise denoising")
    for axis in axes:
        axis.set(xlabel="Optimizer step", ylabel="Epsilon MSE", yscale="log")
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="tiny_subset_seed42")
    parser.add_argument("--fixed-steps", type=int, default=500)
    parser.add_argument("--random-steps", type=int, default=1000)
    args = parser.parse_args()
    if min(args.fixed_steps, args.random_steps) < 1:
        parser.error("Both step counts must be positive")
    report = {"status": "FAIL"}
    directory = None
    try:
        directory = new_run_directory(RUNS_DIR / "verification", args.run_id)
        snapshot = dataset_fingerprint(DEFAULT_PROCESSED_DIR)
        dataset = MotionDataset(split="train")
        config = load_training_config(device="cpu", batch_size=12, learning_rate=1e-3)
        model_config, diffusion = load_model_config(), load_diffusion_config()
        validate_dataset_contract(dataset, model_config, diffusion, config)
        indices = select_windows(dataset, config.seed)
        windows, labels = zip(*(dataset[index] for index in indices), strict=True)
        motion, classes = torch.stack(windows), torch.stack(labels)
        device = torch.device("cpu")
        report.update(
            dataset_fingerprint=snapshot["sha256"],
            selected=[{"index": index, **asdict(dataset.provenance_at(index))} for index in indices],
        )
        for mode, steps, experiment, seed in (
            ("fixed", args.fixed_steps, fixed_experiment, config.seed),
            ("random", args.random_steps, random_experiment, config.seed + 10),
        ):
            settings = replace(config, seed=seed)
            seed_everything(seed, device)
            trainer = Trainer(ConditionalMLP(model_config), DDPMScheduler(diffusion), settings, device)
            report[mode] = {**experiment(trainer, motion, classes, steps), "seed": seed,
                            "training_config": asdict(settings)}
            print(f"[{report[mode]['status']}] {mode} overfit experiment", flush=True)
        if dataset_fingerprint(DEFAULT_PROCESSED_DIR) != snapshot:
            raise ValueError("Processed dataset fingerprint changed during overfit experiments")
        save_plot(report, directory / "overfit_losses.png")
        report["status"] = "PASS" if all(report[name]["status"] == "PASS" for name in ("fixed", "random")) else "FAIL"
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, FloatingPointError, yaml.YAMLError) as error:
        report["error"] = str(error)
        print(f"[FAIL] {error}", file=sys.stderr)
    if directory is not None:
        write_json_atomic(directory / "verification_report.json", report)
        print(f"Report: {directory / 'verification_report.json'}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
