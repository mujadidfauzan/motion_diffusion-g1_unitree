import json
from collections import Counter

import glfw
import pytest

from humodiff.data.annotation import AnnotationStore
from humodiff.data.loader import list_motions, parse_filename
from scripts.annotate_motions import MotionAnnotator, annotation_sources


@pytest.fixture
def store(tmp_path):
    lengths = {"walk1_subject1.csv": 1000, "jumps1_subject2.csv": 250}
    return AnnotationStore(tmp_path / "segments.json", 30, lengths.__getitem__)


def test_filter_uses_raw_categories():
    sources = annotation_sources(list_motions())
    counts = Counter(parse_filename(name)["category"] for name in sources)
    assert counts == {"walk": 12, "jumps": 3, "run": 4}
    assert next(iter(sources)) == "walk1_subject1.csv"


def test_round_trip_and_undo_keep_actual_label_and_exclusive_end(store):
    segment = store.save("walk1_subject1.csv", "run", 150, 900)
    short = store.save("walk1_subject1.csv", "walk", 999, 1000)

    records = json.loads(store.path.read_text())
    assert records[0]["subject"] == 1
    assert records[0]["motion_id"] == 1
    assert records[0]["class_name"] == "run"
    assert records[0]["class_id"] == 2
    assert records[0]["num_frames"] == 750
    assert records[0]["duration_seconds"] == 25.0
    assert records[1]["num_frames"] == 1

    reopened = AnnotationStore(store.path, store.fps, store.frame_count)
    assert reopened.segments == [segment, short]
    assert reopened.undo_last() == short
    assert AnnotationStore(store.path, store.fps, store.frame_count).segments == [segment]


@pytest.mark.parametrize(
    ("label", "start", "end", "message"),
    [
        ("walk", 10, 10, "Expected 0"),
        ("walk", 11, 10, "Expected 0"),
        ("walk", -1, 10, "Expected 0"),
        ("walk", 0, 1001, "Expected 0"),
        ("walk", 0.0, 10, "must be integers"),
        ("jumps", 0, 10, "Unknown class"),
    ],
)
def test_invalid_payload_does_not_write(store, label, start, end, message):
    with pytest.raises(ValueError, match=message):
        store.save("walk1_subject1.csv", label, start, end)
    assert not store.path.exists()


def test_overlap_rejected_per_csv_and_adjacency_allowed(store):
    first = store.save("walk1_subject1.csv", "walk", 10, 20)
    second = store.save("walk1_subject1.csv", "run", 20, 25)
    other_source = store.save("jumps1_subject2.csv", "jump", 10, 20)
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match="Overlaps"):
        store.save("walk1_subject1.csv", "jump", 19, 21)
    with pytest.raises(ValueError, match="Overlaps"):
        store.save("walk1_subject1.csv", "walk", 10, 21, first.segment_id)
    assert store.path.read_bytes() == before
    assert store.segments == [first, second, other_source]


def test_edit_keeps_id_and_delete_updates_saved_file(store):
    original = store.save("walk1_subject1.csv", "walk", 150, 200)
    revised = store.save("walk1_subject1.csv", "run", 155, 210, original.segment_id)
    assert revised.segment_id == original.segment_id
    assert revised.class_id == 2
    assert AnnotationStore(store.path, store.fps, store.frame_count).segments == [revised]
    assert store.delete(revised.segment_id) == revised
    assert json.loads(store.path.read_text()) == []


def test_corrupt_file_is_reported_and_preserved(store):
    store.path.write_text("{broken")
    with pytest.raises(ValueError, match="Invalid JSON"):
        AnnotationStore(store.path, store.fps, store.frame_count)
    with pytest.raises(ValueError, match="Invalid JSON"):
        store.save("walk1_subject1.csv", "walk", 10, 20)
    assert store.path.read_text() == "{broken"


def test_inconsistent_stored_metadata_is_rejected(store):
    store.save("walk1_subject1.csv", "walk", 10, 20)
    records = json.loads(store.path.read_text())
    records[0]["class_id"] = 2
    store.path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="Inconsistent class_id"):
        AnnotationStore(store.path, store.fps, store.frame_count)


def test_save_failure_preserves_previous_annotation(store, monkeypatch):
    segment = store.save("walk1_subject1.csv", "walk", 10, 20)
    before = store.path.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(type(store.path), "replace", fail_replace)
    with pytest.raises(OSError, match="simulated disk failure"):
        store.save("walk1_subject1.csv", "walk", 30, 40)
    assert store.path.read_bytes() == before
    assert store.segments == [segment]
    assert list(store.path.parent.iterdir()) == [store.path]


def test_stale_session_cannot_overwrite_new_segments(store):
    stale = AnnotationStore(store.path, store.fps, store.frame_count)
    current = store.save("walk1_subject1.csv", "walk", 10, 20)
    with pytest.raises(ValueError, match="changed in another session"):
        stale.save("walk1_subject1.csv", "walk", 30, 50)
    assert AnnotationStore(store.path, store.fps, store.frame_count).segments == [current]


def test_preview_eof_and_resume_cursor(tmp_path):
    output = tmp_path / "segments.json"
    annotator = MotionAnnotator(output)
    annotator.handle_key(glfw.KEY_END)
    annotator.handle_key(glfw.KEY_LEFT)
    annotator.handle_key(glfw.KEY_F10)
    annotator.handle_key(glfw.KEY_END)
    annotator.handle_key(glfw.KEY_F11)
    annotator.handle_key(glfw.KEY_6)
    end = annotator.num_frames
    assert annotator.start_frame == end - 1
    assert annotator.end_frame == end
    annotator.handle_key(glfw.KEY_INSERT)
    assert annotator.frame == end - 1
    annotator.advance(2.0)
    assert annotator.paused and annotator.frame == end - 1
    assert annotator.status == "Preview complete"
    annotator.handle_key(glfw.KEY_ENTER)
    annotator.handle_key(glfw.KEY_PERIOD)

    resumed = MotionAnnotator(output)
    assert resumed.source_file == annotator.source_file
    assert resumed.frame == end - 1
    assert resumed.source_file in resumed.reviewed
    assert resumed.store.segments[0].num_frames == 1
    resumed.handle_key(glfw.KEY_F12)
    assert not resumed.store.segments


def test_switching_source_clears_draft_and_stops_playback(tmp_path):
    annotator = MotionAnnotator(tmp_path / "segments.json")
    annotator.handle_key(glfw.KEY_F10)
    annotator.handle_key(glfw.KEY_6)
    annotator.handle_key(glfw.KEY_SPACE)
    annotator.advance(1000.0)
    assert annotator.paused and annotator.position == annotator.num_frames
    annotator.handle_key(glfw.KEY_F9)
    assert annotator.file_index == 1
    assert annotator.frame == 0
    assert annotator.start_frame is None and annotator.class_name is None
