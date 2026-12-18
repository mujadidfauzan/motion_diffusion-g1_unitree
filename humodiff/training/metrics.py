"""Element-weighted train, validation, and per-class epsilon MSE."""

import math

import torch


class EpsilonMetrics:
    def __init__(self, class_names: tuple[str, ...], device: torch.device) -> None:
        self.class_names = class_names
        self.class_ids = torch.arange(len(class_names), device=device)
        self.squared_error = torch.zeros(len(class_names), dtype=torch.float64, device=device)
        self.counts = torch.zeros_like(self.class_ids)
        self.elements = torch.zeros_like(self.class_ids)
        self.examples = 0

    def update(self, example_sse: torch.Tensor, class_id: torch.Tensor, elements_per_example: int) -> None:
        one_hot = class_id[:, None] == self.class_ids
        self.squared_error += torch.where(one_hot, example_sse[:, None], 0.0).sum(dim=0, dtype=torch.float64)
        counts = one_hot.sum(dim=0)
        self.counts += counts
        self.elements += counts * elements_per_example
        self.examples += class_id.numel()

    def compute(self, *, require_all_classes: bool = False) -> dict:
        totals = self.squared_error.tolist()
        elements = self.elements.tolist()
        counts = self.counts.tolist()
        if sum(counts) != self.examples:
            raise ValueError("Epsilon metrics contain an unknown class ID")
        if not sum(elements) or not all(math.isfinite(value) for value in totals):
            raise FloatingPointError("Epsilon metrics are empty or contain nonfinite squared error")
        missing = [name for name, count in zip(self.class_names, counts, strict=True) if not count]
        if require_all_classes and missing:
            raise ValueError(f"Validation lacks classes: {', '.join(missing)}")
        per_class = {
            name: total / count if count else None
            for name, total, count in zip(self.class_names, totals, elements, strict=True)
        }
        return {
            "mse": sum(totals) / sum(elements),
            "per_class_mse": per_class,
            "macro_mse": sum(per_class.values()) / len(per_class) if not missing else None,
            "class_counts": dict(zip(self.class_names, counts, strict=True)),
            "elements": sum(elements),
        }


class AnalyticalSkipMetrics:
    """Matched control and residual statistics on the same training inputs."""

    def __init__(self, class_names, device):
        self.control = EpsilonMetrics(class_names, device)
        self.sums = torch.zeros(6, dtype=torch.float64, device=device)
        self.max_residual = torch.zeros((), device=device)

    @torch.no_grad()
    def update(self, analytical, residual, epsilon, labels):
        target = epsilon - analytical
        total = analytical + residual
        self.control.update(target.square().flatten(1).sum(1, dtype=torch.float64), labels, epsilon[0].numel())
        self.sums += torch.stack([
            value.double().square().sum()
            for value in (target, residual, analytical, total, total - epsilon, residual - target)
        ])
        self.max_residual = torch.maximum(self.max_residual, residual.abs().max())

    def compute(self):
        control = self.control.compute()
        target, residual, analytical, total, error, residual_error = (
            self.sums / control["elements"]
        ).tolist()
        return {
            "analytical_epsilon_mse": control["mse"],
            "analytical_macro_epsilon_mse": control["macro_mse"],
            "analytical_per_class_epsilon_mse": control["per_class_mse"],
            "residual_target_rms": math.sqrt(target),
            "residual_prediction_rms": math.sqrt(residual),
            "analytical_branch_rms": math.sqrt(analytical),
            "predicted_epsilon_rms": math.sqrt(total),
            "epsilon_mse": error,
            "residual_prediction_mse": residual_error,
            "max_abs_residual_prediction": self.max_residual.item(),
        }
