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
