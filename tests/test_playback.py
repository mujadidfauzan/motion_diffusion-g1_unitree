import numpy as np

from humodiff.data.loader import list_motions, load_motion
from humodiff.simulation.playback import MotionPlayer


def test_playback_sequence():

    motion = load_motion(list_motions()[0])[:120]

    player = MotionPlayer(motion)

    assert player.qpos_sequence.shape == (120, 36)
    assert np.isfinite(player.qpos_sequence).all()


def test_set_frame():

    motion = load_motion(list_motions()[0])[:120]

    player = MotionPlayer(motion)

    player.set_frame(50)

    np.testing.assert_allclose(
        player.data.qpos,
        player.qpos_sequence[50],
    )

    assert np.isfinite(player.data.xpos).all()
