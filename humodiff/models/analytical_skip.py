"""Parameter-free Gaussian control and class-conditioned epsilon correction."""

from torch import nn
from torch.nn import init
import yaml

from humodiff.models.conditional_mlp import ConditionalMLP

VANILLA_MLP = "vanilla_mlp"
ANALYTICAL_ONLY = "analytical_only"
ANALYTICAL_SKIP = "analytical_skip_residual_mlp"


class AnalyticalEpsilonPredictor(nn.Module):
    architecture = ANALYTICAL_ONLY

    def __init__(self, config, scheduler):
        super().__init__()
        if config.num_timesteps != scheduler.num_timesteps:
            raise ValueError("Analytical predictor and scheduler timestep counts must agree")
        self.config = config
        self.scheduler = scheduler

    def forward(self, x_t, timesteps, class_ids=None):
        return self.scheduler.analytical_epsilon(x_t, timesteps)


class AnalyticalSkipMLP(ConditionalMLP):
    architecture = ANALYTICAL_SKIP

    def __init__(self, config, scheduler):
        super().__init__(config)
        if self.config.num_timesteps != scheduler.num_timesteps:
            raise ValueError("Residual model and scheduler timestep counts must agree")
        self.scheduler = scheduler
        # The untrained model starts at the analytical control.
        init.zeros_(self.denoiser[-1].weight)
        init.zeros_(self.denoiser[-1].bias)

    def components(self, x_t, timesteps, class_ids):
        residual = super().forward(x_t, timesteps, class_ids)
        analytical = self.scheduler.analytical_epsilon(x_t, timesteps)
        return analytical, residual

    def forward(self, x_t, timesteps, class_ids):
        analytical, residual = self.components(x_t, timesteps, class_ids)
        return analytical + residual


def build_mlp(config, scheduler, architecture=VANILLA_MLP):
    if architecture == VANILLA_MLP:
        return ConditionalMLP(config)
    if architecture == ANALYTICAL_SKIP:
        return AnalyticalSkipMLP(config, scheduler)
    raise ValueError(f"Unsupported MLP architecture: {architecture!r}")


def load_model_architecture(path):
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict):
        raise ValueError("Expected a mapping in the model configuration")
    architecture = document.get("architecture", VANILLA_MLP)
    if architecture not in (VANILLA_MLP, ANALYTICAL_SKIP):
        raise ValueError(f"Unsupported MLP architecture: {architecture!r}")
    return architecture
