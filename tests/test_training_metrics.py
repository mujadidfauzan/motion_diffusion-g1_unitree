import pytest
import torch

from humodiff.training.metrics import EpsilonMetrics


def test_sse_is_element_weighted_across_unequal_batches_and_classes():
    metrics = EpsilonMetrics(("walk", "jump", "run"), torch.device("cpu"))
    metrics.update(torch.tensor([8.0, 4.0, 16.0]), torch.tensor([0, 1, 2]), 4)
    metrics.update(torch.tensor([18.0]), torch.tensor([0]), 2)
    result = metrics.compute(require_all_classes=True)
    assert result["mse"] == pytest.approx(46 / 14)
    assert result["per_class_mse"] == pytest.approx({"walk": 26 / 6, "jump": 1.0, "run": 4.0})
    assert result["macro_mse"] == pytest.approx((26 / 6 + 1 + 4) / 3)
    assert result["class_counts"] == {"walk": 2, "jump": 1, "run": 1}
    assert result["elements"] == 14


def test_absent_training_class_is_explicit_and_absent_validation_class_fails():
    metrics = EpsilonMetrics(("walk", "jump", "run"), torch.device("cpu"))
    metrics.update(torch.tensor([2.0, 1.0]), torch.tensor([0, 2]), 2)
    result = metrics.compute()
    assert result["per_class_mse"]["jump"] is None
    assert result["class_counts"]["jump"] == 0
    assert result["macro_mse"] is None
    with pytest.raises(ValueError, match="Validation lacks classes: jump"):
        metrics.compute(require_all_classes=True)


def test_nonfinite_error_or_unknown_class_fails():
    metrics = EpsilonMetrics(("walk", "jump"), torch.device("cpu"))
    metrics.update(torch.tensor([float("nan")]), torch.tensor([0]), 1)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        metrics.compute()
    other = EpsilonMetrics(("walk", "jump"), torch.device("cpu"))
    other.update(torch.tensor([1.0]), torch.tensor([2]), 1)
    with pytest.raises(ValueError, match="unknown class"):
        other.compute()
