import math

import pytest
import torch

from humodiff.models import SinusoidalTimestepEmbedding


def test_embedding_matches_independent_interleaved_reference():
    dimension, base = 8, 10_000
    timesteps = torch.tensor([0, 1, 71, 1000])
    embedding = SinusoidalTimestepEmbedding(dimension, base).double()
    expected = []
    for step in timesteps.tolist():
        row = []
        for index in range(dimension // 2):
            phase = step * base ** (-2 * index / dimension)
            row.extend([math.sin(phase), math.cos(phase)])
        expected.append(row)
    actual = embedding(timesteps)
    assert actual.shape == (len(timesteps), dimension)
    assert actual.dtype == torch.float64 and actual.device.type == "cpu"
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64), atol=2e-13, rtol=0)
    assert actual[0].tolist() == [0.0, 1.0] * (dimension // 2)


def test_timesteps_are_deterministic_distinct_and_bounded():
    embedding = SinusoidalTimestepEmbedding(128)
    timesteps = torch.tensor([1, 42, 1000], dtype=torch.int32)
    first = embedding(timesteps)
    second = embedding(timesteps)
    assert torch.equal(first, second)
    assert torch.unique(first, dim=0).shape[0] == len(timesteps)
    assert torch.all(first >= -1) and torch.all(first <= 1)
    assert list(embedding.parameters()) == []
    assert not first.requires_grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_cpu_output_dtype(dtype):
    embedding = SinusoidalTimestepEmbedding(16)
    values = embedding(torch.tensor([1, 500, 1000]), dtype=dtype)
    assert values.dtype == dtype
    assert values.device.type == "cpu"
    assert torch.isfinite(values).all()


@pytest.mark.parametrize("dimension", [0, -2, 3, 8.5, True])
def test_invalid_embedding_dimension(dimension):
    with pytest.raises(ValueError, match="positive even"):
        SinusoidalTimestepEmbedding(dimension)


@pytest.mark.parametrize("base", [True, 1, -10, "10000", float("inf"), float("nan")])
def test_invalid_frequency_base(base):
    with pytest.raises(ValueError, match="frequency base"):
        SinusoidalTimestepEmbedding(8, base)


@pytest.mark.parametrize("timesteps", [
    torch.tensor(1), torch.tensor([[1, 2]]), torch.tensor([1.0]), torch.tensor([True]),
    torch.tensor([], dtype=torch.int64), [1],
])
def test_invalid_timestep_shape_or_dtype(timesteps):
    with pytest.raises(ValueError, match="timesteps must be"):
        SinusoidalTimestepEmbedding(8)(timesteps)


def test_invalid_timestep_value_or_device_and_output_dtype():
    embedding = SinusoidalTimestepEmbedding(8)
    with pytest.raises(ValueError, match="nonnegative"):
        embedding(torch.tensor([-1]))
    with pytest.raises(ValueError, match="same device"):
        embedding(torch.empty(1, dtype=torch.int64, device="meta"))
    with pytest.raises(ValueError, match="output dtype"):
        embedding(torch.tensor([1]), dtype=torch.int64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_embedding_matches_cpu():
    timesteps = torch.tensor([1, 100, 1000])
    embedding = SinusoidalTimestepEmbedding(128).double()
    expected = embedding(timesteps)
    actual = embedding.cuda()(timesteps.cuda())
    assert actual.device.type == "cuda" and actual.dtype == torch.float64
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-13, rtol=0)
