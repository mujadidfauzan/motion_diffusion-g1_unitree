import json
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import pytest

from humodiff.data.annotation import MotionSegment
from humodiff.data.loader import load_config
from humodiff.data.verification import (
    assess_motion,
    candidate_windows,
    motion_derivatives,
    verify_dataset,
    window_counts,
    write_versioned_manifest,
)
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.playback import MotionPlayer
from humodiff.simulation.robot import load_robot
from scripts.playback_segment import matching_segments


@pytest.fixture(scope="module")
def mapping():
    model, _ = load_robot()
    return JointMapping(model)


@pytest.fixture
def valid_motion(mapping):
    motion = np.zeros((6, 36))
    motion[:, 6] = 1
    limits = mapping.model.jnt_range[mapping.joint_ids]
    motion[:, 7:] = np.clip(0, limits[:, 0], limits[:, 1])
    return motion


@pytest.fixture
def dataset(tmp_path, mapping, valid_motion):
    source = tmp_path / "walk1_subject1.csv"
    np.savetxt(source, valid_motion, delimiter=",")
    annotations = tmp_path / "motion_segments.json"
    progress = tmp_path / "review_status.json"
    first = MotionSegment("walk_example", source.name, 1, 1, "walk", 0, 0, 3, 3, 0.1)
    second = MotionSegment("run_example", source.name, 1, 1, "run", 2, 3, 6, 3, 0.1)
    annotations.write_text(json.dumps([asdict(first), asdict(second)]))
    progress.write_text(json.dumps({"source_file": source.name, "frame": 0, "reviewed_files": [source.name]}))
    return annotations, progress, {source.name: source}, load_config(), mapping


@pytest.mark.parametrize(("updates", "message"), [
    ({"end_frame": 7}, "Expected 0 <= start < end"),
    ({"end_frame": 0}, "Expected 0 <= start < end"),
    ({"class_id": 1}, "Inconsistent class_id"),
    ({"class_name": "sprint"}, "Unknown class"),
    ({"num_frames": 4}, "Inconsistent num_frames"),
    ({"duration_seconds": 0.2}, "Inconsistent duration_seconds"),
    ({"start_frame": 1, "end_frame": 4}, "Overlaps"),
    ({"segment_id": "run_example"}, "Duplicate segment ID"),
])
def test_blocking_segment_errors(dataset, updates, message):
    annotations = dataset[0]
    records = json.loads(annotations.read_text())
    records[0].update(updates)
    annotations.write_text(json.dumps(records))
    report, manifest = verify_dataset(*dataset)
    assert manifest is None
    assert report["structural_status"] == "failed"
    assert message in report["errors"][0]["message"]


def test_requires_review_status_for_annotated_csv(dataset, tmp_path, valid_motion):
    _, progress, paths, _, _ = dataset
    other = tmp_path / "walk2_subject1.csv"
    np.savetxt(other, valid_motion, delimiter=",")
    paths[other.name] = other
    progress.write_text(json.dumps({"reviewed_files": [other.name]}))
    report, manifest = verify_dataset(*dataset)
    assert manifest is None
    assert "without review status: walk1_subject1.csv" in report["errors"][0]["message"]


def test_reviewed_source_must_exist(dataset):
    _, progress, _, _, _ = dataset
    progress.write_text(json.dumps({"reviewed_files": ["run1_subject5.csv"]}))
    report, manifest = verify_dataset(*dataset)
    assert manifest is None
    assert "source CSV is missing" in report["errors"][0]["message"]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_pose_values_are_blocking(mapping, valid_motion, value):
    valid_motion[0, 8] = value
    stats, errors, warnings = assess_motion(valid_motion, 30, mapping)
    assert not stats and not warnings
    assert errors == [{"code": "non_finite_motion", "value_count": 1}]


def test_invalid_motion_shape_is_blocking(mapping, valid_motion):
    assert assess_motion(valid_motion[:, :35], 30, mapping)[1][0]["code"] == "invalid_shape"
    assert assess_motion(valid_motion[:0], 30, mapping)[1][0]["code"] == "invalid_shape"


def test_quaternion_norm_errors_and_sign_changes_are_distinct(mapping, valid_motion):
    valid_motion[1:3, 6] *= -1
    valid_motion[4, 6] = 0
    valid_motion[5, 6] = 1.01
    stats, errors, warnings = assess_motion(valid_motion, 30, mapping, start_frame=20)
    assert stats["quaternion"]["sign_discontinuities"] == 2
    assert errors == [{"code": "invalid_quaternion_norm", "frames": [24, 25]}]
    assert warnings == [{"code": "quaternion_sign_discontinuity", "frames": [21, 23]}]


def test_limits_are_read_from_actual_joint_mapping(mapping, valid_motion):
    joint = 3
    upper = mapping.model.jnt_range[mapping.joint_ids[joint], 1]
    valid_motion[:, 7 + joint] = upper + 0.02
    stats, errors, _ = assess_motion(valid_motion, 30, mapping, start_frame=40)
    assert stats["joint_limits"]["violating_frames"] == 6
    assert errors[0]["joint_counts"] == {mapping.joint_names[joint]: 6}
    assert errors[0]["frames"] == list(range(40, 46))


def test_derivatives_have_expected_units_and_do_not_cross_segments(valid_motion):
    motion = valid_motion[:4].copy()
    motion[:, 0] = [0, 1, 100, 102]
    motion[:, 2] = [0, -1, 100, 103]
    motion[:, 7] = [0, 1, 30, 32]
    left = motion_derivatives(motion[:2], 10)
    right = motion_derivatives(motion[2:], 10)
    np.testing.assert_allclose(left["joint_velocity_rad_s"][:, 0], [10])
    np.testing.assert_allclose(right["joint_velocity_rad_s"][:, 0], [20])
    np.testing.assert_allclose(right["root_horizontal_velocity_m_s"], [20])
    np.testing.assert_allclose(left["root_vertical_velocity_m_s"], [-10])
    np.testing.assert_allclose(right["root_vertical_velocity_m_s"], [30])
    assert left["joint_acceleration_rad_s2"].shape == (0, 29)
    one_segment = motion_derivatives(motion[[0, 1, 3]], 10)
    np.testing.assert_allclose(one_segment["joint_acceleration_rad_s2"][:, 0], [3000])


def test_short_segments_have_no_unavailable_derivatives(mapping, valid_motion):
    stats, errors, warnings = assess_motion(valid_motion[:1], 30, mapping)
    assert not errors and not warnings
    assert stats["joint_velocity_rad_s"]["max"] is None
    assert stats["joint_acceleration_rad_s2"]["count"] == 0
    stats, errors, warnings = assess_motion(valid_motion[:2], 30, mapping)
    assert not errors and not warnings
    assert stats["root_horizontal_velocity_m_s"]["count"] == 1
    assert stats["joint_acceleration_rad_s2"]["count"] == 0


def test_large_derivatives_warn_without_changing_source(dataset):
    _, _, paths, _, _ = dataset
    path = next(iter(paths.values()))
    motion = np.loadtxt(path, delimiter=",")
    motion[1, 0] = 1.0
    np.savetxt(path, motion, delimiter=",")
    before = path.read_bytes()
    report, manifest = verify_dataset(*dataset)
    assert manifest is not None and report["status"] == "passed_with_warnings"
    assert report["errors"] == []
    warning = report["warnings"][0]
    assert warning["metric"] == "root_horizontal_velocity_m_s"
    assert warning["peak_source_frame"] == 1 and warning["peak"] == 30.0
    assert path.read_bytes() == before


def test_window_counts_sum_per_segment():
    assert candidate_windows(60, 60, 5) == 1
    assert candidate_windows(59, 60, 5) == 0
    assert candidate_windows(89, 60, 10) == 3
    counts = window_counts([30, 30, 60, 120])
    assert counts["60"] == {"5": 14, "10": 8, "15": 6, "30": 4}
    assert counts["90"]["30"] == 2
    assert counts["120"]["30"] == 1
    assert counts["240"]["5"] == 0


def test_manifest_is_reproducible_and_refuses_replacement(dataset, tmp_path):
    annotations, progress, _, _, _ = dataset
    report, manifest = verify_dataset(*dataset)
    assert report["status"] == "passed"
    assert report["statistics"]["total"]["frames"] == 6
    assert report["statistics"]["total"]["candidate_windows"]["60"]["5"] == 0
    path = tmp_path / "manifest.json"
    assert write_versioned_manifest(path, manifest)
    original = path.read_bytes()
    status = json.loads(progress.read_text())
    status["frame"] = 4
    progress.write_text(json.dumps(status))
    repeat_report, repeat_manifest = verify_dataset(*dataset)
    assert repeat_report == report and repeat_manifest == manifest
    assert not write_versioned_manifest(path, repeat_manifest)
    assert path.read_bytes() == original
    records = json.loads(annotations.read_text())
    records[0].update(end_frame=2, num_frames=2, duration_seconds=2 / 30)
    annotations.write_text(json.dumps(records))
    _, changed = verify_dataset(*dataset)
    assert changed["annotation_sha256"] != manifest["annotation_sha256"]
    with pytest.raises(ValueError, match="different snapshot"):
        write_versioned_manifest(path, changed)
    assert path.read_bytes() == original


def test_segment_selection_uses_frozen_metadata(dataset):
    _, manifest = verify_dataset(*dataset)
    fps, matching = matching_segments(manifest, class_name="run")
    assert fps == 30 and [segment.segment_id for segment in matching] == ["run_example"]
    assert matching_segments(manifest, segment_id="walk_example")[1][0].start_frame == 0
    with pytest.raises(ValueError, match="No segments match"):
        matching_segments(manifest, segment_id="walk_example", class_name="run")


def test_playback_syncs_final_frame_even_when_elapsed_time_skips_ahead(valid_motion, monkeypatch):
    player = MotionPlayer(valid_motion[:3])
    shown = []

    class Viewer:
        cam = type("Camera", (), {"lookat": np.zeros(3)})()

        def is_running(self):
            return True

        def lock(self):
            return nullcontext()

        def sync(self):
            shown.append(player.data.qpos[0])

    valid_motion[:, 0] = np.arange(len(valid_motion))
    player.set_motion(valid_motion[:3])
    clock = iter([0, 10, 10])
    monkeypatch.setattr("humodiff.simulation.playback.time.perf_counter", lambda: next(clock))
    monkeypatch.setattr("humodiff.simulation.playback.time.sleep", lambda _: None)
    player.play_in_viewer(Viewer())
    assert shown == [0, 2]
