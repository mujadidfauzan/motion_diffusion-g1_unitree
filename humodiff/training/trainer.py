"""Train and validate a ConditionalMLP against the scheduler's epsilon target."""

from collections.abc import Iterable
from time import perf_counter

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from humodiff.diffusion import DDPMScheduler
from humodiff.models import AnalyticalSkipMLP, ConditionalMLP
from humodiff.training.config import TrainingConfig
from humodiff.training.metrics import AnalyticalSkipMetrics, EpsilonMetrics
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
        if isinstance(model, AnalyticalSkipMLP) and model.scheduler is not scheduler:
            raise ValueError("Training and the analytical skip must share the same scheduler")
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
               epsilon: torch.Tensor, diagnostics=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.optimizer.zero_grad(set_to_none=True)
        errors = squared_error(self._predict(x_t, t, classes, epsilon, diagnostics), epsilon)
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

    def _diagnostics(self):
        if isinstance(self.model, AnalyticalSkipMLP):
            return AnalyticalSkipMetrics(self.model.config.class_names, self.device)
        return None

    def _predict(self, x_t, t, classes, epsilon, diagnostics):
        if diagnostics is None:
            return self.model(x_t, t, classes)
        analytical, residual = self.model.components(x_t, t, classes)
        diagnostics.update(analytical, residual, epsilon, classes)
        return analytical + residual

    def train_epoch(self, loader: Iterable) -> dict:
        self.model.train()
        start = perf_counter()
        metrics = EpsilonMetrics(self.model.config.class_names, self.device)
        diagnostics = self._diagnostics()
        norms = []
        for clean, classes in loader:
            clean, classes = clean.to(self.device), classes.to(self.device)
            x_t, t, epsilon = make_noisy_batch(
                clean, self.scheduler, self.train_generators["train_timestep"], self.train_generators["train_noise"],
            )
            errors, _, norm = self.update(x_t, t, classes, epsilon, diagnostics)
            metrics.update(errors.flatten(1).sum(dim=1, dtype=torch.float64), classes, clean[0].numel())
            norms.append(norm)
        result = metrics.compute()
        if diagnostics is not None:
            result["analytical_skip"] = diagnostics.compute()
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
        diagnostics = self._diagnostics()
        was_training = self.model.training
        self.model.eval()
        try:
            # Guard the CPU global RNG even for callers with a generator-less iterator.
            with torch.random.fork_rng(devices=[]):
                batches = iter(loader)
            for clean, classes in batches:
                clean, classes = clean.to(self.device), classes.to(self.device)
                x_t, t, epsilon = make_noisy_batch(clean, self.scheduler, *generators)
                errors = squared_error(self._predict(x_t, t, classes, epsilon, diagnostics), epsilon)
                metrics.update(errors.flatten(1).sum(dim=1, dtype=torch.float64), classes, clean[0].numel())
        finally:
            self.model.train(was_training)
        result = metrics.compute(require_all_classes=True)
        if diagnostics is not None:
            result["analytical_skip"] = diagnostics.compute()
        if sum(result["class_counts"].values()) != len(loader.dataset):
            raise ValueError("Validation did not visit every window")
        return result
