import hashlib
import json

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from humodiff.data.coordinates import RootFrame, local_to_world
from humodiff.data.normalization import NormalizationStats, denormalize, fit_normalization, normalize
from humodiff.data.representation import JOINT_ANGLES, ROOT_QUATERNION, ROOT_Z
from humodiff.data.verification import load_verified_segments
from humodiff.data.windowing import window_segment
from scripts.prepare_dataset import DEFAULT_CONFIG, prepare_dataset


def test_statistics_use_both_axes_and_center_constant_features():
    train = np.arange(3.0 * 4 * 36).reshape(3, 4, 36)
    train[..., 0] = 12.5
    train[..., 1] = np.linspace(0., 1e-10, 12).reshape(3, 4)
    stats = fit_normalization(train)
    np.testing.assert_allclose(stats.mean, train.mean(axis=(0, 1)))
    assert stats.frame_count == 12
    assert stats.scale[0] == stats.scale[1] == 1
    assert np.flatnonzero(stats.constant_mask).tolist() == [0, 1]
    normalized = normalize(train, stats)
    np.testing.assert_allclose(normalized.mean(axis=(0, 1)), 0, atol=1e-12)
    np.testing.assert_allclose(normalized[..., 2:].std(axis=(0, 1)), 1, atol=1e-12)
    np.testing.assert_array_equal(normalized[..., 0], 0)
    np.testing.assert_allclose(denormalize(normalized, stats), train, atol=1e-12)


def test_validation_and_inference_reuse_frozen_training_stats():
    train = np.arange(2.0 * 3 * 36).reshape(2, 3, 36)
    validation = train + 900.
    stats = fit_normalization(train)
    restored_stats = NormalizationStats.from_dict(json.loads(json.dumps(stats.to_dict())))
    normalized = normalize(validation[0], restored_stats)
    assert normalized.mean() > 10
    np.testing.assert_array_equal(restored_stats.mean, train.mean(axis=(0, 1)))
    np.testing.assert_allclose(denormalize(normalized, restored_stats), validation[0], atol=1e-12)
    np.testing.assert_array_equal(stats.mean, train.mean(axis=(0, 1)))


@pytest.mark.parametrize("inputs", [np.zeros((0, 2, 36)), np.zeros((2, 36)), np.full((2, 2, 36), np.nan)])
def test_fit_rejects_invalid_training_windows(inputs):
    with pytest.raises(ValueError):
        fit_normalization(inputs)


def test_prepare_real_dataset_is_reproducible_and_does_not_fit_validation(tmp_path):
    output = tmp_path / "processed"
    _, report, created = prepare_dataset(output=output)
    assert created
    assert report["splits"]["train"]["tensor_shape"] == [460, 60, 36]
    assert report["splits"]["validation"]["tensor_shape"] == [344, 60, 36]
    stats = NormalizationStats.from_dict(json.loads((output / "normalization.json").read_text()))
    fps, segments = load_verified_segments()
    assert fps == 30
    items = sorted(segments, key=lambda pair: (
        pair[0].source_file, pair[0].start_frame, pair[0].segment_id,
    ))
    train_windows, val_windows = [], []
    for segment, motion in items:
        split = "validation" if segment.subject == 2 else "train"
        target = train_windows if split == "train" else val_windows
        target.extend(window for window, _ in window_segment(segment, motion, 60, 15, split))
    train = np.stack(train_windows)
    val = np.stack(val_windows)
    np.testing.assert_array_equal(stats.mean, train.mean(axis=(0, 1)))
    np.testing.assert_array_equal(stats.std, train.std(axis=(0, 1)))
    assert stats.frame_count == 460 * 60
    assert not np.allclose(stats.mean, np.concatenate((train, val)).mean(axis=(0, 1)))

    by_id = {segment.segment_id: (segment, motion) for segment, motion in segments}
    for split in ("train", "validation"):
        tensor = np.load(output / f"{split}_motion.npy", allow_pickle=False)
        labels = np.load(output / f"{split}_labels.npy", allow_pickle=False)
        provenance = json.loads((output / f"{split}_provenance.json").read_text())
        assert tensor.dtype == np.float32 and labels.dtype == np.int64
        assert np.isfinite(tensor).all() and set(labels) == {0, 1, 2}
        assert labels.tolist() == [row["class_id"] for row in provenance]
        assert all(row["end_frame"] - row["start_frame"] == 60 and row["split"] == split
                   for row in provenance)
        assert max(report["world_reconstruction_max_errors"][split].values()) < 1e-5
        row = provenance[0]
        segment, clip = by_id[row["segment_id"]]
        start = row["start_frame"] - segment.start_frame
        source = clip[start : start + 60]
        recovered = local_to_world(denormalize(tensor[0], stats), RootFrame(**row["root_frame"]))
        np.testing.assert_allclose(recovered[:, :ROOT_Z.stop], source[:, :ROOT_Z.stop], atol=1e-5)
        np.testing.assert_allclose(recovered[:, JOINT_ANGLES], source[:, JOINT_ANGLES], atol=1e-5)
        angle = (Rotation.from_quat(recovered[:, ROOT_QUATERNION]).inv()
                 * Rotation.from_quat(source[:, ROOT_QUATERNION])).magnitude()
        np.testing.assert_allclose(angle, 0, atol=1e-5)

    def fingerprints():
        return {path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
                for path in output.iterdir()}

    before = fingerprints()
    _, repeated_report, created = prepare_dataset(output=output)
    assert not created and report == repeated_report
    assert fingerprints() == before

    changed = yaml.safe_load(DEFAULT_CONFIG.read_text())
    changed["preprocessing"]["window"]["stride"] = 10
    config_path = tmp_path / "alternate.yaml"
    config_path.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="already contains a different dataset"):
        prepare_dataset(config_path=config_path, output=output)
    assert fingerprints() == before
