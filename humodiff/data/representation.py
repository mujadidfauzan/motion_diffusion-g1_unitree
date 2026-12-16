"""Column layout for local_pose_36. Packing does not change coordinate frames."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from humodiff.data.loader import ROOT, load_config

REPRESENTATION_NAME = "local_pose_36"
NUM_FEATURES = 36
ROOT_XY = slice(0, 2)
ROOT_Z = slice(2, 3)
ROOT_QUATERNION = slice(3, 7)
JOINT_ANGLES = slice(7, NUM_FEATURES)

FEATURE_SLICES = {
    "root_xy": ROOT_XY,
    "root_z": ROOT_Z,
    "root_quaternion": ROOT_QUATERNION,
    "joint_angles": JOINT_ANGLES,
}
FEATURE_REFERENCES = {
    "root_xy": ("m", "initial_window_position_and_heading"),
    "root_z": ("m", "absolute_height"),
    "root_quaternion": ("unitless", "initial_window_heading"),
    "joint_angles": ("rad", "absolute_joint_angles"),
}
DEFAULT_REPRESENTATION_CONFIG = ROOT / "configs/representation.yaml"


class MotionFeatures(NamedTuple):
    root_xy: np.ndarray
    root_z: np.ndarray
    root_quaternion: np.ndarray
    joint_angles: np.ndarray


def load_representation_config(path=DEFAULT_REPRESENTATION_CONFIG):
    """Load and validate the feature contract against the dataset configuration."""
    with Path(path).open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    config = document.get("representation") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        raise ValueError("Expected a representation mapping in the YAML file")

    dataset = load_config()
    if config.get("name") != REPRESENTATION_NAME:
        raise ValueError(f"Expected representation name {REPRESENTATION_NAME}")
    if type(config.get("num_features")) is not int or config["num_features"] != NUM_FEATURES:
        raise ValueError(f"Expected num_features={NUM_FEATURES}")
    if dataset["num_features"] != NUM_FEATURES:
        raise ValueError("Representation feature count does not match the dataset")
    if config.get("quaternion_order") != "xyzw" or dataset["quaternion_order"] != "xyzw":
        raise ValueError("Expected XYZW quaternion order in the representation and dataset")

    joints = config.get("joint_names")
    joint_count = JOINT_ANGLES.stop - JOINT_ANGLES.start
    if dataset["num_joints"] != joint_count or joints != dataset["joint_names"]:
        raise ValueError("Representation joint count/order does not match the dataset")
    if len(joints) != joint_count or len(set(joints)) != joint_count:
        raise ValueError(f"Expected {joint_count} unique joint names")

    groups = config.get("feature_groups")
    if not isinstance(groups, dict) or set(groups) != set(FEATURE_SLICES):
        raise ValueError("Representation feature groups do not match the expected layout")
    for name, columns in FEATURE_SLICES.items():
        group = groups[name]
        units, reference = FEATURE_REFERENCES[name]
        if not isinstance(group, dict):
            raise ValueError(f"Invalid feature group: {name}")
        bounds = group.get("columns")
        if (
            not isinstance(bounds, list)
            or any(type(index) is not int for index in bounds)
            or bounds != [columns.start, columns.stop]
        ):
            raise ValueError(f"Invalid column bounds for {name}")
        if group.get("units") != units or group.get("reference") != reference:
            raise ValueError(f"Invalid units or reference for {name}")
    return config


def _validate_matrix(values, width, name):
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[1] != width:
        raise ValueError(f"{name} must have shape (N, {width}), got {matrix.shape}")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one frame")
    if matrix.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def validate_motion(motion):
    """Return a finite, real (N, 36) frame matrix without changing its values."""
    return _validate_matrix(motion, NUM_FEATURES, "motion")


def unpack_motion(motion):
    """Return column views, including root_z with shape (N, 1)."""
    matrix = validate_motion(motion)
    return MotionFeatures(
        matrix[:, ROOT_XY], matrix[:, ROOT_Z], matrix[:, ROOT_QUATERNION], matrix[:, JOINT_ANGLES],
    )


def pack_motion(root_xy, root_z, root_quaternion, joint_angles):
    """Pack four feature groups with equal frame counts into one frame matrix."""
    features = MotionFeatures(root_xy, root_z, root_quaternion, joint_angles)
    parts = [
        _validate_matrix(getattr(features, name), columns.stop - columns.start, name)
        for name, columns in FEATURE_SLICES.items()
    ]
    if len({part.shape[0] for part in parts}) != 1:
        raise ValueError("All feature groups must have the same number of frames")
    return np.concatenate(parts, axis=1)
