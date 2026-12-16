"""Train-fitted feature-wise Z-score for local_pose_36."""

from dataclasses import dataclass

import numpy as np

from humodiff.data.representation import NUM_FEATURES

DEFAULT_MIN_STD = 1e-8
NORMALIZATION_TOLERANCE = 5e-6


def _min_std(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError("min_std must be positive and finite")
    if np.iscomplexobj(value) or not np.isfinite(value) or value <= 0:
        raise ValueError("min_std must be positive and finite")
    return float(value)


def _validate_values(values, dimensions):
    array = np.asarray(values)
    if array.ndim not in dimensions or array.shape[-1] != NUM_FEATURES or not array.size:
        raise ValueError(f"Expected a non-empty pose array with {NUM_FEATURES} features")
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("Poses must contain finite real values")
    return array.astype(np.float64, copy=False)


@dataclass(frozen=True)
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray
    min_std: float
    frame_count: int

    def __post_init__(self):
        mean, std = (np.array(values, dtype=np.float64, copy=True) for values in (self.mean, self.std))
        if (
            mean.shape != (NUM_FEATURES,) or std.shape != (NUM_FEATURES,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0)
        ):
            raise ValueError(f"Expected finite mean and nonnegative std for {NUM_FEATURES} features")
        if type(self.frame_count) is not int or self.frame_count < 1:
            raise ValueError("frame_count must be a positive integer")
        mean.setflags(write=False)
        std.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "min_std", _min_std(self.min_std))

    @property
    def constant_mask(self):
        return self.std <= self.min_std

    @property
    def scale(self):
        # Unit scale avoids amplifying numerical noise and keeps inversion exact.
        return np.where(self.constant_mask, 1.0, self.std)

    def to_dict(self):
        return {
            "mean": self.mean.tolist(), "std": self.std.tolist(), "scale": self.scale.tolist(),
            "min_std": self.min_std, "fit_frame_count": self.frame_count,
            "constant_feature_indices": np.flatnonzero(self.constant_mask).tolist(),
            "ddof": 0, "fit_split": "train",
            "low_variance_policy": "Center every feature. Use divisor 1.0 where std <= min_std.",
        }

    @classmethod
    def from_dict(cls, record):
        return cls(record["mean"], record["std"], record["min_std"], record["fit_frame_count"])


def fit_normalization(training_windows, min_std=DEFAULT_MIN_STD):
    """Fit population statistics across sample and temporal axes of train only."""
    values = _validate_values(training_windows, (3,))
    return NormalizationStats(
        mean=values.mean(axis=(0, 1)), std=values.std(axis=(0, 1)),
        min_std=min_std, frame_count=values.shape[0] * values.shape[1],
    )


def normalize(motion, stats):
    return (_validate_values(motion, (2, 3)) - stats.mean) / stats.scale


def denormalize(motion, stats):
    return _validate_values(motion, (2, 3)) * stats.scale + stats.mean


def check_training_statistics(tensor, stats):
    values = tensor.astype(np.float64)
    mean = values.mean(axis=(0, 1))
    std = values.std(axis=(0, 1))
    constant = stats.constant_mask
    checks = {
        "max_absolute_mean": float(np.max(np.abs(mean))),
        "max_nonconstant_std_error": float(np.max(np.abs(std[~constant] - 1), initial=0.0)),
        "max_low_variance_std_error": float(np.max(np.abs(std[constant] - stats.std[constant]), initial=0.0)),
        "max_exact_constant_abs": float(np.max(np.abs(values[..., stats.std == 0]), initial=0.0)),
    }
    if max(checks.values()) > NORMALIZATION_TOLERANCE:
        raise ValueError(f"Normalized training statistics are outside tolerance: {checks}")
    return checks
