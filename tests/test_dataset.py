import numpy as np

from humodiff.data.loader import (
    list_motions,
    load_config,
    load_motion,
    parse_filename,
)


def test_dataset_config():
    config = load_config()

    assert config["fps"] == 30
    assert config["num_features"] == 36
    assert len(config["joint_names"]) == 29
    assert len(set(config["joint_names"])) == 29


def test_dataset_file_count():
    assert len(list_motions()) == 40


def test_motion_validity():
    for path in list_motions():
        motion = load_motion(path)

        assert motion.ndim == 2
        assert motion.shape[1] == 36
        assert len(motion) > 0
        assert np.isfinite(motion).all()


def test_quaternion_norm():
    for path in list_motions():
        motion = load_motion(path)

        norms = np.linalg.norm(motion[:, 3:7], axis=1)

        assert np.allclose(norms, 1.0, atol=1e-3, rtol=0), path.name


def test_filename_parser():
    metadata = parse_filename("dance1_subject1.csv")

    assert metadata["category"] == "dance"
    assert metadata["motion_id"] == 1
    assert metadata["subject"] == 1
