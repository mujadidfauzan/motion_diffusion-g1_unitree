import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from humodiff.data.annotation import MotionSegment
from humodiff.data.coordinates import local_to_world, world_to_local
from humodiff.data.representation import ROOT_QUATERNION, ROOT_XY, ROOT_Z, pack_motion
from humodiff.data.windowing import window_segment


def motion(frames):
    t = np.linspace(0, np.pi, frames)
    return pack_motion(
        np.column_stack((3 + np.cos(t), -2 + np.sin(t))),
        np.full((frames, 1), 0.8),
        Rotation.from_euler("z", t).as_quat(),
        np.zeros((frames, 29)),
    )


def segment(start, frames):
    return MotionSegment(f"walk_{start}", "walk1_subject1.csv", 1, 1, "walk", 0,
                         start, start + frames, frames, frames / 30)


def test_window_count_and_exclusive_source_boundaries():
    data = motion(91)
    windows = list(window_segment(segment(100, len(data)), data, 60, 15, "train"))
    assert [(row.start_frame, row.end_frame) for _, row in windows] == [
        (100, 160), (115, 175), (130, 190),
    ]
    assert all(window.shape == (60, 36) for window, _ in windows)
    assert all(row.split == "train" and row.source_file == "walk1_subject1.csv" for _, row in windows)


def test_adjacent_short_segments_are_never_joined():
    data = motion(80)
    assert not list(window_segment(segment(600, 40), data[:40], 60, 15, "train"))
    assert not list(window_segment(segment(640, 40), data[40:], 60, 15, "train"))
    assert len(list(window_segment(segment(600, 60), data[:60], 60, 15, "train"))) == 1


def test_each_window_uses_its_own_position_and_heading():
    data = motion(90)
    windows = list(window_segment(segment(100, len(data)), data, 60, 15, "validation"))
    assert windows[0][1].root_frame != windows[1][1].root_frame
    for window, row in windows:
        original = data[row.start_frame - 100 : row.end_frame - 100]
        expected, transform = world_to_local(original)
        np.testing.assert_array_equal(window, expected)
        np.testing.assert_array_equal(window[0, ROOT_XY], 0)
        assert row.root_frame == transform
        decoded = local_to_world(window, row.root_frame)
        np.testing.assert_allclose(decoded[:, :ROOT_Z.stop], original[:, :ROOT_Z.stop], atol=1e-12)
        error = (Rotation.from_quat(decoded[:, ROOT_QUATERNION]).inv()
                 * Rotation.from_quat(original[:, ROOT_QUATERNION])).magnitude()
        np.testing.assert_allclose(error, 0, atol=1e-12)


@pytest.mark.parametrize(("horizon", "stride"), [(0, 15), (60, 0), (60.0, 15), (True, 2)])
def test_reject_invalid_window_config(horizon, stride):
    with pytest.raises(ValueError, match="positive integers"):
        list(window_segment(segment(0, 70), motion(70), horizon, stride, "train"))


def test_reject_mismatched_segment_length():
    with pytest.raises(ValueError, match="annotated frame count"):
        list(window_segment(segment(5, 70), motion(71), 60, 15, "train"))
