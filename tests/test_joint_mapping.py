import numpy as np

from humodiff.data.loader import (
    list_motions,
    load_motion,
)
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot


def test_robot_dimensions():

    model, _ = load_robot()

    assert model.nq == 36
    assert model.nv == 35
    assert model.nu == 29


def test_joint_mapping():

    model, _ = load_robot()
    mapping = JointMapping(model)

    assert len(mapping.joint_ids) == 29
    assert len(set(mapping.qpos_addresses)) == 29

    root = mapping.root_address

    addresses = set(range(root, root + 7))
    addresses.update(mapping.qpos_addresses)

    assert addresses == set(range(model.nq))


def test_frame_conversion():

    model, _ = load_robot()
    mapping = JointMapping(model)

    frame = load_motion(list_motions()[0])[0]

    qpos = mapping.frame_to_qpos(frame)

    root = mapping.root_address

    assert qpos.shape == (36,)

    np.testing.assert_allclose(
        qpos[root : root + 3],
        frame[:3],
    )

    np.testing.assert_allclose(
        qpos[mapping.qpos_addresses],
        frame[7:],
    )

    expected_quat = frame[[6, 3, 4, 5]]
    expected_quat /= np.linalg.norm(expected_quat)

    np.testing.assert_allclose(
        qpos[root + 3 : root + 7],
        expected_quat,
    )
