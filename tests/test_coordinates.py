import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from humodiff.data.coordinates import RootFrame, local_to_world, world_to_local
from humodiff.data.representation import JOINT_ANGLES, ROOT_QUATERNION, ROOT_XY, ROOT_Z, pack_motion
from humodiff.data.verification import DEFAULT_MANIFEST
from scripts.inspect_coordinates import inspect_coordinates


def poses(xy, rotations):
    frames = len(xy)
    heights = np.linspace(0.6, 0.9, frames)[:, None]
    joints = np.linspace(-0.2, 0.4, frames * 29).reshape(frames, 29)
    return pack_motion(xy, heights, rotations.as_quat(), joints)


def test_initial_translation_removed_without_touching_height_or_joints():
    xy = np.array([[10., -4.], [11., -2.], [13., -6.]])
    world = poses(xy, Rotation.identity(3))
    original = world.copy()
    local, frame = world_to_local(world)
    assert frame == RootFrame((10., -4.), 0.)
    np.testing.assert_array_equal(local[:, ROOT_XY], [[0., 0.], [1., 2.], [3., -2.]])
    np.testing.assert_array_equal(local[:, ROOT_Z], world[:, ROOT_Z])
    np.testing.assert_array_equal(local[:, JOINT_ANGLES], world[:, JOINT_ANGLES])
    np.testing.assert_array_equal(world, original)


def test_initial_heading_is_removed_without_removing_pitch_or_roll():
    rotations = Rotation.from_euler("ZYX", [[90, 20, 12], [135, -10, 24]], degrees=True)
    world = poses([[4., 5.], [4., 7.]], rotations)
    local, frame = world_to_local(world)
    assert frame.initial_yaw == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(local[:, ROOT_XY], [[0., 0.], [2., 0.]], atol=1e-12)
    local_rotations = Rotation.from_quat(local[:, ROOT_QUATERNION])
    np.testing.assert_allclose(
        local_rotations.as_euler("ZYX", degrees=True), [[0, 20, 12], [45, -10, 24]], atol=1e-12,
    )


def test_inverse_recovers_positions_and_rotations_without_mutating_local():
    rotations = Rotation.from_euler("ZYX", [[-140, 10, -25], [170, -20, 30], [75, 15, 13]], degrees=True)
    world = poses([[1., 2.], [5., 3.], [2., -3.]], rotations)
    world[1, ROOT_QUATERNION] *= -2
    local, frame = world_to_local(world)
    original_local = local.copy()
    recovered = local_to_world(local, frame)
    np.testing.assert_allclose(recovered[:, :ROOT_Z.stop], world[:, :ROOT_Z.stop], atol=1e-12)
    np.testing.assert_array_equal(recovered[:, JOINT_ANGLES], world[:, JOINT_ANGLES])
    np.testing.assert_array_equal(local, original_local)
    error = (Rotation.from_quat(recovered[:, ROOT_QUATERNION]).inv() * rotations).magnitude()
    np.testing.assert_allclose(error, 0, atol=1e-12)


def test_quaternion_sign_and_norm_are_deterministic_across_input_signs():
    rotations = Rotation.from_euler("ZYX", [[40, 10, 100], [85, 15, 105], [170, 20, 130]], degrees=True)
    world = poses([[1., 0.], [1., 1.], [0., 3.]], rotations)
    antipodal = world.copy()
    antipodal[:, ROOT_QUATERNION] *= -1
    antipodal[1, ROOT_QUATERNION] *= -3
    local, frame = world_to_local(world)
    flipped, flipped_frame = world_to_local(antipodal)
    np.testing.assert_allclose(local, flipped, atol=1e-12)
    assert frame == flipped_frame
    initial = local[0, ROOT_QUATERNION]
    assert initial[np.argmax(np.abs(initial))] > 0
    np.testing.assert_allclose(np.linalg.norm(local[:, ROOT_QUATERNION], axis=1), 1)


def test_quaternion_continuity_survives_multiple_turns():
    heading = np.linspace(0, 720, 61)
    rotations = Rotation.from_euler("z", heading, degrees=True)
    world = poses(np.zeros((len(heading), 2)), rotations)
    world[1::2, ROOT_QUATERNION] *= -1
    local, frame = world_to_local(world)
    recovered = local_to_world(local, frame)
    for matrix in (local, recovered):
        q = matrix[:, ROOT_QUATERNION]
        assert np.all(np.einsum("ij,ij->i", q[:-1], q[1:]) >= 0)
        assert q[len(heading) // 2, 3] < 0  # No per-frame positive-W clamp after a full turn.


def test_circle_keeps_radius_pairwise_distances_and_heading_changes():
    angle = np.linspace(0, 2 * np.pi, 73)
    radius = 1.8
    xy = radius * np.column_stack((np.cos(angle), np.sin(angle))) + [12, -7]
    world = poses(xy, Rotation.from_euler("z", angle + np.pi / 2))
    local, _ = world_to_local(world)
    # The circle's starting tangent is now +X, while the centre moves to +Y.
    np.testing.assert_allclose(local[:, ROOT_XY], radius * np.column_stack(
        (np.sin(angle), 1 - np.cos(angle)),
    ), atol=1e-12)
    np.testing.assert_allclose(pdist(local[:, ROOT_XY]), pdist(xy), atol=1e-12)
    heading = np.unwrap(Rotation.from_quat(local[:, ROOT_QUATERNION]).as_euler("ZYX")[:, 0])
    np.testing.assert_allclose(heading, angle, atol=1e-12)


def test_separate_windows_get_independent_initial_frames():
    xy = [[0., 0.], [1., 0.], [3., 2.], [3., 4.]]
    world = poses(xy, Rotation.from_euler("z", [0, 0, 90, 90], degrees=True))
    first, first_frame = world_to_local(world[:2])
    second, second_frame = world_to_local(world[2:])
    assert first_frame.initial_xy == (0., 0.)
    assert second_frame.initial_xy == (3., 2.)
    assert first_frame.initial_yaw == pytest.approx(0)
    assert second_frame.initial_yaw == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(first[:, ROOT_XY], [[0., 0.], [1., 0.]], atol=1e-12)
    np.testing.assert_allclose(second[:, ROOT_XY], [[0., 0.], [2., 0.]], atol=1e-12)


def test_single_frame_can_be_transformed_and_inverted():
    world = poses([[4., -2.]], Rotation.from_euler("z", [-90], degrees=True))
    local, frame = world_to_local(world)
    assert local.shape == (1, 36)
    np.testing.assert_allclose(local[:, ROOT_XY], 0)
    np.testing.assert_allclose(local_to_world(local, frame), world, atol=1e-12)


@pytest.mark.parametrize("input_shape", [(0, 36), (2, 35), (36,)])
def test_invalid_motion_shapes(input_shape):
    with pytest.raises(ValueError):
        world_to_local(np.zeros(input_shape))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_motion_is_rejected(value):
    world = poses([[0., 0.]], Rotation.identity(1))
    world[0, 0] = value
    with pytest.raises(ValueError, match="non-finite"):
        world_to_local(world)
    with pytest.raises(ValueError, match="non-finite"):
        local_to_world(world, RootFrame((0., 0.), 0))


def test_zero_quaternion_is_rejected():
    world = poses([[0., 0.]], Rotation.identity(1))
    world[:, ROOT_QUATERNION] = 0
    with pytest.raises(ValueError, match="Invalid quaternion"):
        world_to_local(world)


@pytest.mark.parametrize("pitch", [90, -90, 89.99999])
def test_near_vertical_forward_axis_has_no_reliable_initial_heading(pitch):
    world = poses([[0., 0.]], Rotation.from_euler("y", [pitch], degrees=True))
    with pytest.raises(ValueError, match="Initial heading is ambiguous"):
        world_to_local(world)


@pytest.mark.parametrize("frame", [
    RootFrame((0.,), 0.), RootFrame((0., np.inf), 0.), RootFrame((0., 0.), np.nan),
])
def test_invalid_inverse_metadata_is_rejected(frame):
    local = poses([[0., 0.]], Rotation.identity(1))
    with pytest.raises(ValueError, match="RootFrame requires"):
        local_to_world(local, frame)


def test_all_verified_pilot_segments_are_reconstructed():
    report, comparisons = inspect_coordinates(DEFAULT_MANIFEST)
    assert report["passed"] == report["segments"] == len(comparisons) == 46
    assert report["failed"] == 0 and report["frames"] == 14432
    assert set(report["representative_segments"]) == {"walk", "jump", "run"}
    assert report["maximum_errors"]["position_reconstruction_max_error_m"] < 1e-9
    assert report["maximum_errors"]["orientation_reconstruction_max_error_rad"] < 1e-9
