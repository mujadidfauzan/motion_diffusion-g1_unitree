from dataclasses import replace

import pytest

from humodiff.data.annotation import CLASS_IDS, MotionSegment
from humodiff.data.splitting import make_split_manifest, split_segments
from humodiff.data.verification import load_verified_segments


@pytest.fixture
def segments():
    return [
        MotionSegment(f"{label}_{subject}", f"{source}1_subject{subject}.csv",
                      subject, 1, label, CLASS_IDS[label], 0, 60, 60, 2.0)
        for subject in (1, 2) for label, source in (("walk", "walk"), ("jump", "jumps"), ("run", "run"))
    ]


def test_subject_split_is_deterministic_and_reports_shared_takes(segments):
    forward = split_segments(segments, [1], [2])
    reversed_input = split_segments(reversed(segments), [1], [2])
    assert forward == reversed_input
    manifest = make_split_manifest(forward, "frozen-hash")
    assert manifest == make_split_manifest(reversed_input, "frozen-hash")
    assert manifest["source_manifest_sha256"] == "frozen-hash"
    assert manifest["shared_source_takes_by_class"] == {"walk": ["walk1"], "jump": ["jumps1"], "run": ["run1"]}
    for key in ("subjects", "source_files", "segment_ids"):
        assert set(manifest["splits"]["train"][key]).isdisjoint(manifest["splits"]["validation"][key])


def test_reject_subject_overlap(segments):
    with pytest.raises(ValueError, match="Subjects overlap"):
        split_segments(segments, [1, 2], [2])


def test_reject_duplicate_segment_ids(segments):
    with pytest.raises(ValueError, match="Duplicate segment ID"):
        split_segments([*segments, segments[0]], [1], [2])


def test_reject_shared_source_even_with_inconsistent_subject_metadata(segments):
    shared = replace(segments[0], segment_id="another", subject=2, start_frame=80, end_frame=140)
    with pytest.raises(ValueError, match="Source CSV overlaps"):
        split_segments([*segments, shared], [1], [2])


def test_reject_missing_class(segments):
    with pytest.raises(ValueError, match="validation is missing classes: run"):
        split_segments(segments[:-1], [1], [2])


def test_reject_unassigned_or_absent_subjects(segments):
    with pytest.raises(ValueError, match=r"Unassigned: \[2\]. Absent: \[3\]"):
        split_segments(segments, [1], [3])


def test_real_pilot_split_membership():
    _, verified = load_verified_segments()
    split = split_segments((segment for segment, _ in verified), [1, 3, 5], [2])
    assert set(split) == {"train", "validation"}
    assert (len(split["train"]), len(split["validation"])) == (34, 12)
    assert tuple(sum(s.num_frames for s in values) for values in split.values()) == (8660, 5772)
    membership = make_split_manifest(split, "frozen-hash")
    for key in ("subjects", "source_files", "segment_ids"):
        assert set(membership["splits"]["train"][key]).isdisjoint(membership["splits"]["validation"][key])
