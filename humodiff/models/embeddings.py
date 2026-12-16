"""Deterministic embeddings for mathematical diffusion timesteps."""

from math import log

import torch
from torch import nn

INDEX_DTYPES = (torch.int32, torch.int64)
FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def validate_embedding_settings(dimension: int, frequency_base: float) -> None:
    if type(dimension) is not int or dimension < 2 or dimension % 2:
        raise ValueError("The timestep embedding dimension must be a positive even integer")
    if type(frequency_base) not in (int, float) or not 1 < frequency_base < float("inf"):
        raise ValueError("The timestep frequency base must be finite and greater than one")


class SinusoidalTimestepEmbedding(nn.Module):
    """Embed a nonnegative integer (B,) into interleaved sin/cos pairs (B, d).

    Zero represents the clean diffusion state. The denoiser enforces its own
    transition range. Move the module and timestep tensor to the same device.
    """

    def __init__(self, dimension: int, frequency_base: float = 10_000.0) -> None:
        super().__init__()
        validate_embedding_settings(dimension, frequency_base)
        self.dimension = dimension
        self.frequency_base = frequency_base
        # Integer indices retain their precision when the model changes dtype.
        self.register_buffer("_even_indices", torch.arange(0, dimension, 2), persistent=False)
        self.register_buffer("_dtype_anchor", torch.empty(0), persistent=False)

    def forward(
        self,
        timesteps: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        validate_values: bool = True,
    ) -> torch.Tensor:
        """Return the embedding in the requested dtype or the module's dtype.

        A caller that has already checked the timestep values may skip the
        duplicate check. Shape, tensor dtype, and device checks still apply.
        """
        if (
            not isinstance(timesteps, torch.Tensor) or timesteps.layout != torch.strided
            or timesteps.ndim != 1 or not timesteps.numel() or timesteps.dtype not in INDEX_DTYPES
        ):
            raise ValueError("timesteps must be a nonempty (B,) int32 or int64 tensor")
        if timesteps.device != self._even_indices.device:
            raise ValueError("timesteps must be on the same device as the embedding")
        if validate_values and torch.any(timesteps < 0):
            raise ValueError("timesteps must be nonnegative")
        dtype = self._dtype_anchor.dtype if dtype is None else dtype
        if dtype not in FLOAT_DTYPES:
            raise ValueError("The timestep embedding output dtype must be floating point")

        compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        exponent = self._even_indices.to(dtype=compute_dtype) * (-log(self.frequency_base) / self.dimension)
        frequencies = exponent.exp()
        angles = timesteps.to(dtype=compute_dtype)[:, None] * frequencies[None, :]
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).to(dtype=dtype)
