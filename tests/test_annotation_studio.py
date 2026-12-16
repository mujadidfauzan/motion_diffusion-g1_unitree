import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from humodiff.annotation_session import AnnotationSession
from humodiff.annotation_studio import AnnotationStudio
from humodiff.annotation_timeline import INTERVAL_COLORS, AnnotationTimeline
from scripts.annotate_motions import MotionAnnotator


class TestViewport(QWidget):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.rendered = 0
        self.released = False

    def render_frame(self):
        self.rendered += 1

    def release_renderer(self):
        self.released = True


@pytest.fixture(scope="module")
def app():
    previous = os.environ.get("QT_QPA_PLATFORM")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    application = QApplication.instance() or QApplication([])
    yield application
    if previous is None:
        os.environ.pop("QT_QPA_PLATFORM", None)


@pytest.fixture
def studio(app, tmp_path):
    window = AnnotationStudio(AnnotationSession(tmp_path / "motion_segments.json"), TestViewport())
    window.show()
    window.timer.stop()
    app.processEvents()
    yield window
    if window.isVisible():
        assert window.close()


def select(window, label, start, end):
    window.new_segment()
    window.set_form(start, end, label)


def test_studio_loads_recordings_and_previews_exclusive_end(studio):
    assert studio.source_list.count() == 19
    assert studio.source_title.text() == "walk1_subject1.csv"
    studio.seek(100)
    studio.step(-1)
    assert studio.session.frame == 99
    studio.step(5 * studio.session.fps)
    assert studio.session.frame == 249
    studio.speed.setCurrentIndex(studio.speed.findData(0.5))
    studio.toggle_play()
    studio.previous_tick = time.perf_counter() - 0.15
    studio.tick()
    assert studio.session.frame >= 251
    studio.toggle_play()
    select(studio, "jump", 280, 284)
    studio.preview()
    assert studio.session.frame == 280
    studio.previous_tick = time.perf_counter() - 1.0
    studio.tick()
    assert studio.session.paused
    assert studio.session.frame == 283
    assert studio.notice.text() == "Preview complete"
    studio.seek(studio.session.num_frames)
    assert "EOF" in studio.timecode.text()
    assert studio.viewport.rendered >= 5


def test_table_edit_delete_and_undo_preserve_segment_id(studio):
    select(studio, "walk", 150, 180)
    QTest.mouseClick(studio.save_button, Qt.MouseButton.LeftButton)
    saved = studio.session.store.segments[0]
    assert studio.table.rowCount() == 1
    studio.table.item(0, 0).setText("run")
    studio.table.item(0, 2).setText("200")
    updated = studio.session.store.segments[0]
    assert (updated.class_id, updated.end_frame, updated.segment_id) == (2, 200, saved.segment_id)
    studio.delete_selected()
    assert studio.table.rowCount() == 0
    studio.undo()
    assert studio.session.store.segments == [updated]
    studio.undo()
    assert studio.session.store.segments[0].end_frame == 180


def test_ranges_stay_exclusive_and_bad_table_edit_is_reverted(studio):
    select(studio, "walk", 10, 20)
    studio.save_form()
    select(studio, "jump", 20, 25)
    studio.save_form()
    studio.table.item(0, 2).setText("22")
    assert "Overlaps" in studio.notice.text()
    assert studio.table.item(0, 2).text() == "20"
    assert len(studio.session.store.segments) == 2
    select(studio, "walk", studio.session.num_frames - 1, studio.session.num_frames)
    studio.save_form()
    assert studio.session.store.segments[-1].num_frames == 1


def test_exclusion_status_and_old_keyboard_progress_remain_compatible(studio):
    source = studio.session.source_file
    select(studio, "walk", 300, 600)
    studio.save_form()
    select(studio, "excluded", 900, 1200)
    studio.save_form()
    assert len(studio.session.store.segments) == 1
    assert studio.session.excluded == {source: [[900, 1200]]}
    assert not studio.timeline.reviewed
    studio.review_checkbox.setChecked(True)
    assert studio.timeline.reviewed
    assert studio.timeline.intervals == [(300, 600, "walk"), (900, 1200, "excluded")]
    assert "Reviewed" in studio.source_list.currentItem().text()
    studio.seek(11)
    assert studio.close()
    assert studio.viewport.released

    reopened = MotionAnnotator(studio.session.store.path)
    assert reopened.frame == 11
    assert reopened.reviewed == {source}
    reopened.save_progress(reopened.reviewed)
    assert reopened.excluded == {source: [[900, 1200]]}
    progress = json.loads(reopened.progress_path.read_text())
    assert progress["excluded_intervals"] == reopened.excluded
    with pytest.raises(ValueError, match="Excluded interval.*overlaps"):
        reopened.store.save(source, "jump", 900, 1000)


def test_exclusions_cannot_cover_a_saved_segment_and_can_be_undone(studio):
    select(studio, "walk", 10, 20)
    studio.save_form()
    select(studio, "excluded", 15, 25)
    studio.save_form()
    assert "overlaps" in studio.notice.text()
    assert not studio.session.excluded
    select(studio, "excluded", 20, 25)
    studio.save_form()
    assert studio.table.rowCount() == 2
    studio.undo()
    assert studio.table.rowCount() == 1
    assert not studio.session.excluded


def test_studio_resumes_legacy_manifest_without_rewriting_it(app, tmp_path):
    manifest = tmp_path / "motion_segments.json"
    source = "run1_subject2.csv"
    original = (
        '[{"segment_id":"run_0001","source_file":"run1_subject2.csv",'
        '"subject":2,"motion_id":1,"class_name":"run","class_id":2,'
        '"start_frame":30,"end_frame":60,"num_frames":30,"duration_seconds":1.0}]\n'
    )
    manifest.write_text(original)
    progress = tmp_path / "review_status.json"
    progress.write_text(json.dumps({"source_file": source, "frame": 55, "reviewed_files": [source]}))
    window = AnnotationStudio(AnnotationSession(manifest), TestViewport())
    assert window.session.frame == 55
    assert window.source_title.text() == source
    assert window.table.item(0, 0).text() == "Run"
    select(window, "excluded", 60, 70)
    window.save_form()
    assert window.close()
    assert manifest.read_text() == original
    assert json.loads(progress.read_text())["excluded_intervals"] == {source: [[60, 70]]}


def test_timeline_mouse_scrub_range_selection_and_anchored_zoom(app):
    timeline = AnnotationTimeline(30)
    timeline.resize(800, 83)
    timeline.set_source(800)
    timeline.show()
    seek, ranges = [], []
    timeline.seek_requested.connect(seek.append)
    timeline.range_selected.connect(lambda start, end: ranges.append((start, end)))
    y = 43
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=QPoint(round(timeline.x_at(100)), y))
    QTest.mouseMove(timeline, QPoint(round(timeline.x_at(210)), y))
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=QPoint(round(timeline.x_at(210)), y))
    assert abs(seek[-1] - 210) <= 1
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
                     QPoint(round(timeline.x_at(395)), y))
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
                       QPoint(round(timeline.x_at(305)), y))
    assert ranges and all(abs(actual - target) <= 1 for actual, target in zip(ranges[0], (305, 395)))
    anchor = QPointF(timeline.x_at(480), y)
    wheel = QWheelEvent(anchor, anchor, QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(timeline, wheel)
    assert timeline.span == 600
    assert abs(timeline.x_at(480) - anchor.x()) <= 1
    timeline.set_view(0, timeline.num_frames)
    timeline.set_cursor(110)
    timeline.zoom(0.65)
    assert timeline.view_start <= 110 < timeline.view_start + timeline.span
    timeline.close()


def test_timeline_paints_unreviewed_reviewed_and_excluded_differently(app):
    timeline = AnnotationTimeline(30)
    timeline.resize(700, 83)
    timeline.set_source(100)
    timeline.set_intervals([(40, 60, "excluded"), (80, 95, "jump")], reviewed=False)
    image = timeline.grab().toImage()
    gap, excluded = round(timeline.x_at(20)), round(timeline.x_at(41))
    y = timeline.lane_top + 3
    assert image.pixelColor(gap, y) == QColor(INTERVAL_COLORS["unannotated"])
    assert image.pixelColor(excluded, y) == QColor(INTERVAL_COLORS["excluded"])
    timeline.set_intervals(timeline.intervals, reviewed=True)
    assert timeline.grab().toImage().pixelColor(gap, y) == QColor(INTERVAL_COLORS["reviewed"])


def test_real_mujoco_frames_reach_qt_viewport(tmp_path):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    if sys.platform.startswith("linux"):
        env["MUJOCO_GL"] = "egl"
    script = """
from pathlib import Path
import sys
from PySide6.QtWidgets import QApplication
from humodiff.annotation_session import AnnotationSession
from humodiff.annotation_studio import AnnotationStudio
app = QApplication([])
studio = AnnotationStudio(AnnotationSession(Path(sys.argv[1])))
studio.show()
app.processEvents()
first = studio.viewport.image.copy()
studio.seek(240)
app.processEvents()
second = studio.viewport.image
assert (second.width(), second.height()) == (640, 360)
assert first != second
assert studio.close()
assert studio.viewport.renderer is None
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "segments.json")],
        cwd=Path(__file__).resolve().parents[1],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
