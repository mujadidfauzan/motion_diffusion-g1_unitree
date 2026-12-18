"""Fixed analytical epsilon predictors on identical validation inputs."""

import torch

PREDICTOR_NAMES = ("zero", "identity", "gaussian", "mlp")


def predict_all(model, scheduler, x_t, timesteps, classes, *, prediction=None):
    return {
        "zero": torch.zeros_like(x_t),
        "identity": x_t,
        "gaussian": scheduler.analytical_epsilon(x_t, timesteps),
        "mlp": model(x_t, timesteps, classes) if prediction is None else prediction,
    }
