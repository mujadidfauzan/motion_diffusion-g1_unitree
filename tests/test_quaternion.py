import numpy as np

from humodiff.data.quaternion import (
    ensure_continuity,
    normalize_quaternion,
    quaternion_to_euler,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)


def test_normalization():
    q = normalize_quaternion([0, 0, 0, 2])

    assert np.isclose(np.linalg.norm(q), 1)


def test_conversion():
    q = np.array([0, 0, 0, 1])

    converted = xyzw_to_wxyz(q)

    np.testing.assert_allclose(converted, [1, 0, 0, 0])

    np.testing.assert_allclose(wxyz_to_xyzw(converted), q)


def test_continuity():
    q = np.array(
        [
            [0, 0, 0, 1],
            [0, 0, 0, -1],
            [0, 0, 0, 1],
        ]
    )

    corrected = ensure_continuity(q)

    np.testing.assert_allclose(
        corrected,
        [[0, 0, 0, 1]] * 3,
    )


def test_euler_conversion():
    q = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]

    euler = quaternion_to_euler(q)

    np.testing.assert_allclose(euler, [0, 0, 90], atol=1e-6)
