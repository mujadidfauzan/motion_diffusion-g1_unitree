import torch

from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.evaluation.analytical_predictor import predict_all


def test_predictors_share_input_and_gaussian_coefficient_matches_formula():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=3))
    x = torch.tensor([[[2.0]], [[-4.0]]], dtype=torch.float64)
    t = torch.tensor([1, 3])
    classes = torch.tensor([0, 2])

    def model(noisy, time, label):
        assert noisy is x and time is t and label is classes
        return noisy + 1

    predictions = predict_all(model, scheduler, x, t, classes)
    expected = (1 - scheduler.alpha_bars[t]).sqrt().reshape(-1, 1, 1) * x
    torch.testing.assert_close(predictions["gaussian"], expected, atol=1e-13, rtol=0)
    assert torch.equal(predictions["zero"], torch.zeros_like(x))
    assert predictions["identity"] is x
    assert torch.equal(predictions["mlp"], x + 1)
