"""DDPM coefficients indexed directly by mathematical time (0 = clean)."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch
import yaml

from humodiff.data.loader import ROOT

DEFAULT_DIFFUSION_CONFIG = ROOT / "configs/diffusion.yaml"
_MOTION_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True)
class DiffusionConfig:
    num_timesteps: int = 1000
    beta_schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    variance_type: str = "fixed_posterior"

    def __post_init__(self):
        if type(self.num_timesteps) is not int or self.num_timesteps < 1:
            raise ValueError("num_timesteps must be a positive integer")
        for key in ("beta_start", "beta_end"):
            value = getattr(self, key)
            if type(value) not in (float, int) or not 0 < value < 1 or not isfinite(value):
                raise ValueError(f"{key} must be finite and in (0, 1)")
        if self.beta_start > self.beta_end:
            raise ValueError("beta_start cannot exceed beta_end")
        if self.num_timesteps == 1 and self.beta_start != self.beta_end:
            raise ValueError("A one-transition schedule requires identical beta endpoints")
        for key, supported in (("beta_schedule", "linear"), ("prediction_type", "epsilon"),
                               ("variance_type", "fixed_posterior")):
            if getattr(self, key) != supported:
                raise ValueError(f"{key} must be {supported!r}")


def load_diffusion_config(path=DEFAULT_DIFFUSION_CONFIG):
    with Path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("diffusion"), dict):
        raise ValueError("Expected a diffusion mapping in the YAML configuration")
    try:
        return DiffusionConfig(**document["diffusion"])
    except TypeError as error:
        raise ValueError(f"Invalid diffusion configuration: {error}") from error


class DDPMScheduler:
    """Forward and reverse transitions for floating-point (B, H, D) tensors.

    Coefficient tables have T+1 entries. Index 0 has beta=0, alpha=1 and
    alpha_bar=1. Timesteps are integer (B,) tensors on the motion device.
    Forward noising accepts [0, T], and sampling and posterior transitions
    use [1, T]. Coefficients are stored in float64 on CPU.
    """

    def __init__(self, config=None):
        self.config = DiffusionConfig() if config is None else config
        self.num_timesteps = self.config.num_timesteps
        beta = torch.linspace(self.config.beta_start, self.config.beta_end,
                              self.num_timesteps, dtype=torch.float64, device="cpu")
        self.betas = torch.cat((beta.new_zeros(1), beta))
        self.alphas = 1 - self.betas
        log_alpha_bars = torch.log1p(-self.betas).cumsum(dim=0)
        self.alpha_bars = log_alpha_bars.exp()
        self.previous_alpha_bars = torch.cat((beta.new_ones(1), self.alpha_bars[:-1]))
        one_minus = -torch.expm1(log_alpha_bars)
        self.sqrt_alpha_bars = self.alpha_bars.sqrt()
        self.sqrt_one_minus_alpha_bars = one_minus.sqrt()
        if self.alpha_bars[-1] <= 0:
            raise ValueError("The cumulative signal underflows in float64 for this schedule")

        denom = one_minus[1:]
        past_noise = one_minus[:-1]
        self.posterior_variance = torch.cat((beta.new_zeros(1), beta * (past_noise / denom)))
        self.posterior_mean_coef_x0 = torch.cat((
            beta.new_ones(1), self.previous_alpha_bars[1:].sqrt() * (beta / denom),
        ))
        self.posterior_mean_coef_xt = torch.cat((
            beta.new_zeros(1), self.alphas[1:].sqrt() * (past_noise / denom),
        ))
        # The t=1 posterior is a point mass at x0, including for tiny beta_start.
        self.posterior_mean_coef_x0[1] = 1
        self.posterior_variance[1] = 0
        self._posterior_std = self.posterior_variance.sqrt()

    def sample_timesteps(self, batch_size, *, device=None, generator=None):
        """Independently draw each element uniformly from 1 through T."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(generator, torch.Generator) and device is None:
            device = generator.device
        device = torch.device("cpu" if device is None else device)
        self._check_generator(generator, device)
        return torch.randint(1, self.num_timesteps + 1, (batch_size,), device=device, generator=generator)

    def add_noise(self, x0, timesteps, noise=None, *, generator=None):
        """Draw x_t given x0. Supply Gaussian noise to reuse it as an epsilon target."""
        self._validate_inputs(x0, timesteps, minimum=0)
        active = timesteps != 0
        epsilon = self._resolve_noise(x0, active, noise, generator)
        signal = self._extract(self.sqrt_alpha_bars, timesteps, x0)
        noise_scale = self._extract(self.sqrt_one_minus_alpha_bars, timesteps, x0)
        result = torch.where(active[:, None, None], signal * x0 + noise_scale * epsilon, x0)
        return self._validate_result(result)

    def predict_x0(self, x_t, timesteps, epsilon):
        """Invert forward noising for a provided epsilon, without clipping."""
        self._validate_inputs(x_t, timesteps, minimum=0)
        self._validate_motion(epsilon, "epsilon", like=x_t)
        return self._validate_result(self._predict_x0(x_t, timesteps, epsilon))

    def analytical_epsilon(self, x_t, timesteps):
        """Conditional mean epsilon for an isotropic standard Gaussian prior."""
        self._validate_inputs(x_t, timesteps, minimum=0)
        return self._extract(self.sqrt_one_minus_alpha_bars, timesteps, x_t) * x_t

    def posterior_mean_variance(self, x_t, timesteps, x0):
        """Return q(x_(t-1) | x_t, x0) mean and broadcastable (B, 1, 1) variance."""
        self._validate_inputs(x_t, timesteps, minimum=1)
        self._validate_motion(x0, "x0", like=x_t)
        mean, variance = self._posterior(x_t, timesteps, x0)
        return self._validate_result(mean), variance

    def reverse_step(self, x_t, timesteps, epsilon, noise=None, *, generator=None):
        """Sample x_(t-1) given predicted epsilon and independent Gaussian noise."""
        self._validate_inputs(x_t, timesteps, minimum=1)
        self._validate_motion(epsilon, "epsilon", like=x_t)
        x0 = self._predict_x0(x_t, timesteps, epsilon)
        mean, _ = self._posterior(x_t, timesteps, x0)
        z = self._resolve_noise(x_t, timesteps > 1, noise, generator)
        # Take the sqrt in float64 before casting, including for very low variance.
        scale = self._extract(self._posterior_std, timesteps, x_t)
        result = torch.where((timesteps > 1)[:, None, None], mean + scale * z, mean)
        return self._validate_result(result)

    @staticmethod
    def _extract(table, timesteps, motion):
        return table.to(motion)[timesteps].reshape(-1, 1, 1)

    def _predict_x0(self, x_t, timesteps, epsilon):
        signal = self._extract(self.sqrt_alpha_bars, timesteps, x_t)
        noise_scale = self._extract(self.sqrt_one_minus_alpha_bars, timesteps, x_t)
        return torch.where((timesteps == 0)[:, None, None], x_t, (x_t - noise_scale * epsilon) / signal)

    def _posterior(self, x_t, timesteps, x0):
        x0_coeff = self._extract(self.posterior_mean_coef_x0, timesteps, x_t)
        xt_coeff = self._extract(self.posterior_mean_coef_xt, timesteps, x_t)
        mean = torch.where((timesteps == 1)[:, None, None], x0, x0_coeff * x0 + xt_coeff * x_t)
        return mean, self._extract(self.posterior_variance, timesteps, x_t)

    def _validate_inputs(self, motion, timesteps, minimum):
        self._validate_motion(motion, "motion")
        if (
            not isinstance(timesteps, torch.Tensor) or timesteps.layout != torch.strided
            or timesteps.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("timesteps must be an int32 or int64 tensor")
        if timesteps.shape != (len(motion),) or timesteps.device != motion.device:
            raise ValueError("timesteps must have shape (B,) on the motion device")
        if torch.any((timesteps < minimum) | (timesteps > self.num_timesteps)):
            raise ValueError(f"timesteps must be in [{minimum}, {self.num_timesteps}]")

    @staticmethod
    def _validate_motion(motion, name, like=None):
        if (
            not isinstance(motion, torch.Tensor) or motion.layout != torch.strided
            or motion.dtype not in _MOTION_DTYPES or motion.ndim != 3 or motion.numel() == 0
        ):
            raise ValueError(f"{name} must be a nonempty floating-point tensor of shape (B, H, D)")
        if like is not None and (motion.shape != like.shape or motion.dtype != like.dtype
                                 or motion.device != like.device):
            raise ValueError(f"{name} must match the motion shape, dtype and device")
        if not torch.isfinite(motion).all():
            raise ValueError(f"{name} must contain finite values")

    @staticmethod
    def _validate_result(result):
        if not torch.isfinite(result).all():
            raise ValueError("Diffusion result is non-finite for the supplied motion dtype and schedule")
        return result

    @staticmethod
    def _check_generator(generator, device):
        if generator is not None:
            if not isinstance(generator, torch.Generator):
                raise ValueError("generator must be a torch.Generator")
            if generator.device.type != device.type or (
                device.type != "cpu" and device.index is not None and device.index != generator.device.index
            ):
                raise ValueError("generator must use the requested device")

    def _resolve_noise(self, motion, active, noise, generator):
        if noise is not None:
            if generator is not None:
                raise ValueError("Supply noise or a generator, not both")
            self._validate_motion(noise, "noise", like=motion)
            return noise
        self._check_generator(generator, motion.device)
        count = int(active.sum())
        if count == len(motion):
            return torch.randn(motion.shape, dtype=motion.dtype, device=motion.device, generator=generator)
        result = torch.zeros_like(motion)
        if count:
            result[active] = torch.randn((count, *motion.shape[1:]), dtype=motion.dtype,
                                         device=motion.device, generator=generator)
        return result
