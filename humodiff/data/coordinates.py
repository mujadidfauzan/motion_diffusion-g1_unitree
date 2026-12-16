"""Yaw-only world/local transforms for one local_pose_36 clip or window."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from humodiff.data.quaternion import ensure_continuity, normalize_quaternion
from humodiff.data.representation import ROOT_QUATERNION, ROOT_XY, validate_motion

HEADING_TOLERANCE = 1e-6


@dataclass(frozen=True)
class RootFrame:
    """Initial world-frame root XY in metres and yaw in radians."""

    initial_xy: tuple[float, float]
    initial_yaw: float


def _root_rotations(motion):
    try:
        with np.errstate(over="raise", invalid="raise"):
            quaternions = normalize_quaternion(motion[:, ROOT_QUATERNION])
    except FloatingPointError as error:
        raise ValueError("Invalid root quaternion norm") from error
    return Rotation.from_quat(quaternions)


def _canonical_quaternions(rotations):
    quaternions = ensure_continuity(rotations.as_quat())
    # Anchor the whole sequence to the largest component of the first frame.
    anchor = np.argmax(np.abs(quaternions[0]))
    if quaternions[0, anchor] < 0:
        quaternions *= -1
    return quaternions


def world_to_local(motion):
    """Return a canonicalized pose matrix and the RootFrame needed to invert it.

    Heading is the projection of the root's forward (+X) axis onto world XY.
    A near-vertical initial forward axis has no reliable heading and raises
    ValueError. Each call uses the first frame of its own input.
    """
    poses = validate_motion(motion).astype(np.float64, copy=True)
    rotations = _root_rotations(poses)
    forward_xy = rotations[0].apply([1.0, 0.0, 0.0])[:2]
    if np.linalg.norm(forward_xy) <= HEADING_TOLERANCE:
        raise ValueError("Initial heading is ambiguous: the root's +X axis is nearly vertical")

    initial_xy = poses[0, ROOT_XY].copy()
    initial_yaw = float(np.arctan2(forward_xy[1], forward_xy[0]))
    yaw = Rotation.from_euler("z", initial_yaw)
    horizontal_rotation = yaw.as_matrix()[:2, :2]
    # Row vectors multiply Rz(yaw) to apply Rz(-yaw) in column-vector notation.
    poses[:, ROOT_XY] = (poses[:, ROOT_XY] - initial_xy) @ horizontal_rotation
    poses[:, ROOT_QUATERNION] = _canonical_quaternions(yaw.inv() * rotations)
    return poses, RootFrame(tuple(initial_xy.tolist()), initial_yaw)


def local_to_world(motion, frame):
    """Reconstruct world positions and equivalent root rotations for a RootFrame."""
    if not isinstance(frame, RootFrame):
        raise TypeError("frame must be a RootFrame")
    initial_xy = np.asarray(frame.initial_xy)
    initial_yaw = np.asarray(frame.initial_yaw)
    if (
        initial_xy.shape != (2,) or initial_yaw.ndim != 0
        or initial_xy.dtype.kind not in "iuf" or initial_yaw.dtype.kind not in "iuf"
        or not np.isfinite(initial_xy).all() or not np.isfinite(initial_yaw)
    ):
        raise ValueError("RootFrame requires a finite initial XY pair and a finite scalar yaw")

    poses = validate_motion(motion).astype(np.float64, copy=True)
    rotations = _root_rotations(poses)
    yaw = Rotation.from_euler("z", float(initial_yaw))
    horizontal_rotation = yaw.as_matrix()[:2, :2]
    poses[:, ROOT_XY] = poses[:, ROOT_XY] @ horizontal_rotation.T + initial_xy
    poses[:, ROOT_QUATERNION] = _canonical_quaternions(yaw * rotations)
    return poses
