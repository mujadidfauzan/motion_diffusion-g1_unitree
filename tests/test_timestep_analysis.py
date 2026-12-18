from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.evaluation.timestep_analysis import PredictorMetrics, evaluate_predictors, validation_batches


def test_diagnostic_macro_and_overall_use_right_denominators():
    metric = PredictorMetrics(("walk", "jump", "run"), torch.device("cpu"))
    target = torch.zeros(4, 1, 2)
    prediction = torch.tensor([[[1., 1.]], [[2., 2.]], [[3., 3.]], [[5., 5.]]])
    labels = torch.tensor([0, 1, 0, 2])
    for selection in (slice(0, 3), slice(3, None)):
        metric.update(prediction[selection], target[selection], prediction[selection], target[selection], labels[selection])
    report = metric.result()
    assert report["mse"] == pytest.approx((1 + 4 + 9 + 25) / 4)
    assert report["per_class_mse"] == pytest.approx({"walk": 5, "jump": 4, "run": 25})
    assert report["macro_mse"] == pytest.approx((5 + 4 + 25) / 3)
    assert report["epsilon_cosine_similarity"] is None
    assert report["elements"] == 8


def test_fixed_timesteps_reuse_same_noise_bank_and_compare_matching_predictors():
    class Identity:
        config = SimpleNamespace(class_names=("walk", "jump", "run"))

        def __call__(self, x, t, classes):
            return x

    sched = DDPMScheduler(DiffusionConfig(num_timesteps=4))
    dataset = TensorDataset(torch.zeros((4, 2, 3)), torch.tensor([0, 1, 2, 0]))
    device = torch.device("cpu")
    a = list(validation_batches(dataset, sched, device, 3, 42, 1, 3))
    b = list(validation_batches(dataset, sched, device, 3, 42, 4, 3))
    assert len(a) == len(b) == 6
    for left, right in zip(a, b, strict=True):
        assert torch.equal(left[-1], right[-1])
        assert torch.all(left[-2] == 1) and torch.all(right[-2] == 4)
    result = evaluate_predictors(Identity(), sched, dataset, device, 3, 42, 4, 3)
    assert result["mlp"] == result["identity"]
    assert result["mlp"]["class_counts"] == {"walk": 6, "jump": 3, "run": 3}
    assert result["zero"]["predicted_epsilon_rms"] == 0
