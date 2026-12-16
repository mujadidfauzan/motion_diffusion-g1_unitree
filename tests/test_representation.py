import json

import numpy as np
import pytest
import yaml

from humodiff.data.loader import load_config
from humodiff.data.representation import (
    DEFAULT_REPRESENTATION_CONFIG,
    FEATURE_SLICES,
    load_representation_config,
    pack_motion,
    unpack_motion,
    validate_motion,
)
from humodiff.data.verification import DEFAULT_MANIFEST
from scripts.inspect_representation import inspect_manifest


def test_unpack_and_pack_preserve_feature_values_and_order():
    motion = np.arange(3 * 36, dtype=np.float32).reshape(3, 36) / 10
    motion[:, :2] += [10, -15]
    motion[1, 3:7] *= -1
    features = unpack_motion(motion)

    assert features.root_xy.shape == (3, 2)
    assert features.root_z.shape == (3, 1)
    assert features.root_quaternion.shape == (3, 4)
    assert features.joint_angles.shape == (3, 29)
    np.testing.assert_array_equal(features.root_xy, motion[:, :2])
    np.testing.assert_array_equal(features.root_z, motion[:, 2:3])
    np.testing.assert_array_equal(features.root_quaternion, motion[:, 3:7])
    np.testing.assert_array_equal(features.joint_angles, motion[:, 7:])
    restored = pack_motion(*features)
    assert restored.dtype == motion.dtype
    np.testing.assert_array_equal(restored, motion)


def test_single_frame_is_a_valid_motion():
    motion = np.ones((1, 36))
    np.testing.assert_array_equal(pack_motion(*unpack_motion(motion)), motion)


@pytest.mark.parametrize("shape", [(36,), (2, 35), (2, 37), (1, 2, 36)])
def test_invalid_motion_shapes(shape):
    with pytest.raises(ValueError, match="must have shape"):
        validate_motion(np.zeros(shape))


def test_empty_motion_and_feature_arrays_are_invalid():
    with pytest.raises(ValueError, match="at least one frame"):
        unpack_motion(np.empty((0, 36)))
    with pytest.raises(ValueError, match="at least one frame"):
        pack_motion(np.empty((0, 2)), np.empty((0, 1)), np.empty((0, 4)), np.empty((0, 29)))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_are_rejected(value):
    motion = np.zeros((2, 36))
    motion[1, 6] = value
    with pytest.raises(ValueError, match="non-finite"):
        validate_motion(motion)
    with pytest.raises(ValueError, match="root_quaternion contains non-finite"):
        pack_motion(motion[:, :2], motion[:, 2:3], motion[:, 3:7], motion[:, 7:])


@pytest.mark.parametrize("dtype", [str, complex])
def test_nonreal_numeric_input_is_rejected(dtype):
    with pytest.raises(ValueError, match="real numeric"):
        validate_motion(np.zeros((2, 36), dtype=dtype))


def test_mismatched_frame_counts_are_rejected():
    with pytest.raises(ValueError, match="same number of frames"):
        pack_motion(np.zeros((2, 2)), np.zeros((3, 1)), np.zeros((2, 4)), np.zeros((2, 29)))


def test_invalid_feature_width_is_rejected():
    with pytest.raises(ValueError, match="root_z must have shape"):
        pack_motion(np.zeros((2, 2)), np.zeros(2), np.zeros((2, 4)), np.zeros((2, 29)))


def test_config_matches_dataset_joint_order_and_layout():
    config = load_representation_config()
    dataset = load_config()
    assert config["name"] == "local_pose_36"
    assert config["joint_names"] == dataset["joint_names"]
    assert config["num_features"] == dataset["num_features"] == 36
    assert config["quaternion_order"] == dataset["quaternion_order"] == "xyzw"
    for name, columns in FEATURE_SLICES.items():
        assert config["feature_groups"][name]["columns"] == [columns.start, columns.stop]


def test_config_rejects_a_different_joint_order(tmp_path):
    document = yaml.safe_load(DEFAULT_REPRESENTATION_CONFIG.read_text())
    names = document["representation"]["joint_names"]
    names[0], names[1] = names[1], names[0]
    path = tmp_path / "reordered.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="joint count/order"):
        load_representation_config(path)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("columns", [0, 3], "column bounds"),
    ("units", "cm", "units or reference"),
])
def test_config_rejects_inconsistent_feature_group(tmp_path, field, value, error):
    document = yaml.safe_load(DEFAULT_REPRESENTATION_CONFIG.read_text())
    document["representation"]["feature_groups"]["root_xy"][field] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match=error):
        load_representation_config(path)


def test_inspector_uses_verified_segments_and_reports_source_coordinates():
    report = inspect_manifest(DEFAULT_MANIFEST)
    assert report["coordinate_frame"] == "source_world"
    assert report["source_files"] == 8 and report["pack_unpack_exact_segments"] == 46
    assert report["overall"]["shape"] == [14432, 36]
    assert report["by_class"]["walk"]["feature_groups"]["root_xy"]["shape"] == [5996, 2]
    assert report["by_class"]["jump"]["feature_groups"]["root_quaternion"]["shape"] == [1898, 4]
    assert report["by_class"]["run"]["feature_groups"]["joint_angles"]["shape"] == [6538, 29]


def test_inspector_rejects_a_source_checksum_mismatch(tmp_path):
    manifest = json.loads(DEFAULT_MANIFEST.read_text())
    name = manifest["segments"][0]["source_file"]
    manifest["sources"][name]["sha256"] = "0" * 64
    path = tmp_path / "different_snapshot.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match the verified snapshot"):
        inspect_manifest(path)
