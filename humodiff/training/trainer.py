"""Train and validate a ConditionalMLP against the scheduler's epsilon target."""

from collections.abc import Iterable
from time import perf_counter

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from humodiff.diffusion import DDPMScheduler
from humodiff.models import ConditionalMLP
from humodiff.training.config import TrainingConfig
from humodiff.training.metrics import EpsilonMetrics
from humodiff.training.reproducibility import make_generator


def make_noisy_batch(
    clean: torch.Tensor,
    scheduler: DDPMScheduler,
    timestep_generator: torch.Generator,
    noise_generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = scheduler.sample_timesteps(len(clean), device=clean.device, generator=timestep_generator)
    epsilon = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=noise_generator)
    return scheduler.add_noise(clean, t, epsilon), t, epsilon


def squared_error(prediction: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    if prediction.shape != epsilon.shape:
        raise ValueError("Epsilon prediction shape must match the target")
    return (prediction - epsilon).square()


class Trainer:
    def __init__(self, model: ConditionalMLP, scheduler: DDPMScheduler,
                 config: TrainingConfig, device: torch.device) -> None:
        if scheduler.config.prediction_type != "epsilon" or scheduler.num_timesteps != model.config.num_timesteps:
            raise ValueError("Scheduler must predict epsilon and match the model timestep range")
        self.model = model.to(device=device, dtype=torch.float32)
        self.scheduler, self.config, self.device = scheduler, config, device
        self.optimizer = AdamW(model.parameters(), lr=config.learning_rate, betas=config.adam_betas,
                               eps=config.adam_epsilon, weight_decay=config.weight_decay)
        self.train_generators = {
            "train_timestep": make_generator(device, config.seed + 1),
            "train_noise": make_generator(device, config.seed + 2),
        }
        self.global_step = 0

    def update(self, x_t: torch.Tensor, t: torch.Tensor, classes: torch.Tensor,
               epsilon: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.optimizer.zero_grad(set_to_none=True)
        errors = squared_error(self.model(x_t, t, classes), epsilon)
        loss = errors.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training MSE at optimizer step {self.global_step + 1}")
        loss.backward()
        try:
            preclip_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
            )
        except RuntimeError as error:
            raise RuntimeError(f"Gradient clipping failed at optimizer step {self.global_step + 1}: {error}") from error
        self.optimizer.step()
        self.global_step += 1
        return errors.detach(), loss.detach(), preclip_norm.detach()

    def train_epoch(self, loader: Iterable) -> dict:
        self.model.train()
        start = perf_counter()
        metrics = EpsilonMetrics(self.model.config.class_names, self.device)
        norms = []
        for clean, classes in loader:
            clean, classes = clean.to(self.device), classes.to(self.device)
            x_t, t, epsilon = make_noisy_batch(
                clean, self.scheduler, self.train_generators["train_timestep"], self.train_generators["train_noise"],
            )
            errors, _, norm = self.update(x_t, t, classes, epsilon)
            metrics.update(errors.flatten(1).sum(dim=1, dtype=torch.float64), classes, clean[0].numel())
            norms.append(norm)
        result = metrics.compute()
        norm_values = torch.stack(norms)
        return {
            **result, "gradient_norm": norm_values.mean().item(), "gradient_norm_max": norm_values.max().item(),
            "learning_rate": self.optimizer.param_groups[0]["lr"], "seconds": perf_counter() - start,
        }

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict:
        """Replay validation timesteps and noise without drawing from training streams."""
        generators = (make_generator(self.device, self.config.validation_seed),
                      make_generator(self.device, self.config.validation_seed + 1))
        metrics = EpsilonMetrics(self.model.config.class_names, self.device)
        was_training = self.model.training
        self.model.eval()
        try:
            # Guard the CPU global RNG even for callers with a generator-less iterator.
            with torch.random.fork_rng(devices=[]):
                batches = iter(loader)
            for clean, classes in batches:
                clean, classes = clean.to(self.device), classes.to(self.device)
                x_t, t, epsilon = make_noisy_batch(clean, self.scheduler, *generators)
                errors = squared_error(self.model(x_t, t, classes), epsilon)
                metrics.update(errors.flatten(1).sum(dim=1, dtype=torch.float64), classes, clean[0].numel())
        finally:
            self.model.train(was_training)
        result = metrics.compute(require_all_classes=True)
        if sum(result["class_counts"].values()) != len(loader.dataset):
            raise ValueError("Validation did not visit every window")
        return result
