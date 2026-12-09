import numpy as np
from scipy.spatial.transform import Rotation


def normalize_quaternion(q):
    q = np.asarray(q, dtype=np.float64)

    norm = np.linalg.norm(q, axis=-1, keepdims=True)

    if np.any(norm < 1e-8):
        raise ValueError("Invalid quaternion")

    return q / norm


def xyzw_to_wxyz(q):
    q = np.asarray(q)
    return q[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(q):
    q = np.asarray(q)
    return q[..., [1, 2, 3, 0]]


def ensure_continuity(quaternions):
    q = normalize_quaternion(quaternions).copy()

    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] *= -1

    return q


def quaternion_to_euler(q, degrees=True):
    q = normalize_quaternion(q)

    return Rotation.from_quat(q).as_euler("xyz", degrees=degrees)
