"""Decode normalized local_pose_36 while preserving the raw model output."""

from dataclasses import dataclass

import numpy as np

from humodiff.data.normalization import NormalizationStats, denormalize
from humodiff.data.quaternion import ensure_continuity
from humodiff.data.representation import NUM_FEATURES, ROOT_QUATERNION

MIN_QUATERNION_NORM = 1e-8


@dataclass(frozen=True)
class DecodeResult:
    denormalized_raw: np.ndarray | None
    decoded_motion: np.ndarray | None
    errors: tuple[dict, ...]


def nonfinite_counts(motion: np.ndarray) -> dict[str, int]:
    return {"nan": int(np.isnan(motion).sum()), "inf": int(np.isinf(motion).sum())}


def decode_motion(normalized: np.ndarray, stats: NormalizationStats, *, horizon: int) -> DecodeResult:
    """Invert Z-score, then normalize and align XYZW signs in a separate array."""
    motion = np.asarray(normalized)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if motion.shape != (horizon, NUM_FEATURES) or motion.dtype.kind not in "iuf":
        return DecodeResult(None, None, ({"code": "invalid_normalized_motion",
                                         "shape": list(motion.shape), "dtype": str(motion.dtype)},))
    if not np.isfinite(motion).all():
        return DecodeResult(None, None, ({"code": "nonfinite_normalized_motion", **nonfinite_counts(motion)},))

    with np.errstate(over="ignore", invalid="ignore"):
        raw = denormalize(motion, stats)
        norms = np.linalg.norm(raw[:, ROOT_QUATERNION], axis=-1)
    if not np.isfinite(raw).all():
        return DecodeResult(raw, None, ({"code": "nonfinite_denormalized_motion", **nonfinite_counts(raw)},))
    invalid = (~np.isfinite(norms)) | (norms < MIN_QUATERNION_NORM)
    if invalid.any():
        return DecodeResult(raw, None, ({"code": "invalid_quaternion_norm",
                                        "frames": np.flatnonzero(invalid).tolist()},))
    decoded = raw.copy()
    decoded[:, ROOT_QUATERNION] = ensure_continuity(raw[:, ROOT_QUATERNION])
    return DecodeResult(raw, decoded, ())
