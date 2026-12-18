import numpy as np
import pytest

from humodiff.data.decoding import decode_motion
from humodiff.data.normalization import NormalizationStats, normalize


def statistics():
    mean = np.linspace(-0.4, 0.6, 36)
    std = np.linspace(0.1, 1.5, 36)
    std[0] = 0  # Existing normalizer uses unit scale for this feature.
    return NormalizationStats(mean, std, 1e-8, 120)


def test_inverse_normalization_and_raw_is_preserved_while_quaternion_is_corrected():
    raw = np.arange(4 * 36, dtype=float).reshape(4, 36) / 10
    raw[:, 3:7] = [[0, 0, 0, 2], [0, 0, 0, -3], [0, 0, 0, 4], [0, 0, 0, -5]]
    stats = statistics()
    normalized = normalize(raw, stats)
    before = normalized.copy()
    result = decode_motion(normalized, stats, horizon=4)
    assert result.errors == ()
    assert result.decoded_motion.shape == raw.shape
    np.testing.assert_allclose(result.denormalized_raw, raw, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(normalized, before)
    np.testing.assert_allclose(result.decoded_motion[:, 3:7], np.tile([0, 0, 0, 1], (4, 1)), atol=1e-12)
    np.testing.assert_array_equal(result.decoded_motion[:, :3], result.denormalized_raw[:, :3])
    np.testing.assert_array_equal(result.decoded_motion[:, 7:], result.denormalized_raw[:, 7:])
    assert not np.shares_memory(result.decoded_motion, result.denormalized_raw)


def test_near_zero_quaternion_is_rejected_with_raw_preserved():
    raw = np.zeros((3, 36))
    raw[1:, 6] = 1
    stats = statistics()
    result = decode_motion(normalize(raw, stats), stats, horizon=3)
    assert result.errors == ({"code": "invalid_quaternion_norm", "frames": [0]},)
    assert result.decoded_motion is None
    np.testing.assert_allclose(result.denormalized_raw, raw, atol=1e-12, rtol=0)


@pytest.mark.parametrize(("sample", "code"), [
    (np.zeros((2, 36)), "invalid_normalized_motion"),
    (np.full((3, 36), np.nan), "nonfinite_normalized_motion"),
    (np.full((3, 36), np.inf), "nonfinite_normalized_motion"),
])
def test_rejects_malformed_or_nonfinite_normalized_inputs(sample, code):
    result = decode_motion(sample, statistics(), horizon=3)
    assert result.denormalized_raw is None and result.decoded_motion is None
    assert result.errors[0]["code"] == code
