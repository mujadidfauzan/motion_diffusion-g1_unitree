import time
from dataclasses import dataclass
from functools import partial

import mujoco
from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollBar,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from humodiff.annotation_timeline import INTERVAL_COLORS, AnnotationTimeline
from humodiff.data.annotation import CLASS_IDS, interval_length

STUDIO_STYLE = """
QWidget { background: #111622; color: #edf2ff; font-size: 13px; }
QFrame#panel { background: #191f2e; border: 1px solid #293346; border-radius: 8px; }
QFrame#panel QLabel, QFrame#panel QCheckBox { background: transparent; }
QLabel#title { font-size: 23px; font-weight: 700; color: #edf2ff; }
QLabel#subtitle { color: #a6b3cc; font-size: 12px; }
QLabel#section { font-weight: 700; font-size: 15px; }
QLabel#counter { color: #cadaf5; font-weight: 600; font-size: 13px; }
QPushButton, QComboBox, QSpinBox { background: #222b3e; border: 1px solid #36445d;
    border-radius: 5px; padding: 5px 9px; min-height: 20px; }
QPushButton:hover { background: #303d55; }
QPushButton:disabled { color: #8390a7; background: #1a2232; }
QPushButton#primary { background: #35c9ae; border-color: #35c9ae; color: #102621; font-weight: 700; }
QPushButton#primary:hover { background: #69dec8; }
QPushButton#primary:disabled { background: #1d594f; border-color: #1d594f; color: #bfcecb; }
QListWidget, QTableWidget { background: #151c29; border: 1px solid #293346;
    border-radius: 5px; gridline-color: #283247; selection-background-color: #344763; }
QListWidget::item { padding: 7px; }
QHeaderView::section { background: #222b3e; color: #b7c5dc; border: none; padding: 6px; }
QSplitter::handle { background: #111622; }
QScrollBar:vertical { width: 10px; background: #151c29; }
QScrollBar:horizontal { height: 10px; background: #151c29; }
QScrollBar::handle { background: #536987; border-radius: 4px; min-height: 18px; min-width: 18px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
"""


@dataclass(frozen=True)
class TimelineEntry:
    label: str
    start: int
    end: int
    segment_id: str | None = None

    @property
    def key(self):
        return self.segment_id or (self.start, self.end)


class MotionViewport(QWidget):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip("Drag to orbit. Scroll to adjust camera distance.")
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 3.1
        self.camera.azimuth = 133
        self.camera.elevation = -14
        self.renderer = None
        self.image = QImage()
        self.drag_anchor = None

    def sizeHint(self):
        return QSize(640, 400)

    def render_frame(self):
        session = self.session
        if self.renderer is None:
            self.renderer = mujoco.Renderer(session.model, height=360, width=640)
        session.data.qpos[:] = session.qpos[session.frame]
        session.data.qvel[:] = 0
        mujoco.mj_forward(session.model, session.data)
        root = session.mapping.root_address
        self.camera.lookat[:] = session.data.qpos[root : root + 3]
        self.renderer.update_scene(session.data, camera=self.camera)
        pixels = self.renderer.render()
        height, width, _ = pixels.shape
        # Retain Qt-owned pixels when MuJoCo's frame buffer is reused.
        self.image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def release_renderer(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0c1019"))
        if not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2,
                            size.width(), size.height())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, self.image)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_anchor = event.position()

    def mouseMoveEvent(self, event):
        if self.drag_anchor is not None:
            change = event.position() - self.drag_anchor
            self.drag_anchor = event.position()
            self.camera.azimuth -= change.x() * 0.45
            self.camera.elevation = max(-80, min(80, self.camera.elevation - change.y() * 0.45))
            self.render_frame()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_anchor = None

    def wheelEvent(self, event):
        self.camera.distance = max(1.2, min(8, self.camera.distance * 0.86 ** (event.angleDelta().y() / 120)))
        self.render_frame()
        event.accept()


class AnnotationStudio(QMainWindow):
    def __init__(self, session, viewport=None):
        super().__init__()
        self.session = session
        self.entries = []
        self.editing_key = None
        self.undo_history = []
        self.last_rendered = None
        self.viewport = viewport if viewport is not None else MotionViewport(session)
        self.setWindowTitle("HUMODIFF Motion Annotation Studio")
        self.resize(1440, 900)
        self.setStyleSheet(STUDIO_STYLE)
        self.build_ui()
        self.load_current_source()
        self.set_message("Space to play · Drag on the timeline to seek · Shift-drag to select an interval")
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.previous_tick = time.perf_counter()
        self.timer.start()

    def build_ui(self):
        central = QWidget()
        page = QVBoxLayout(central)
        page.setContentsMargins(16, 12, 16, 10)
        page.setSpacing(10)
        header = QHBoxLayout()
        title = QLabel("HUMODIFF Motion Annotation Studio", objectName="title")
        header.addWidget(title)
        header.addStretch()
        self.undo_button = QPushButton("Undo")
        self.undo_button.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo)
        header.addWidget(self.undo_button)
        page.addLayout(header)

        columns = QSplitter(Qt.Orientation.Horizontal)
        columns.addWidget(self.build_sources())
        columns.addWidget(self.build_viewer())
        columns.addWidget(self.build_editor())
        columns.setChildrenCollapsible(False)
        columns.setStretchFactor(1, 1)
        columns.setSizes([235, 765, 380])
        page.addWidget(columns, 1)
        self.notice = QLabel(objectName="subtitle")
        self.notice.setWordWrap(True)
        page.addWidget(self.notice)
        self.setCentralWidget(central)
        play_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        play_shortcut.activated.connect(self.toggle_play)

    def build_sources(self):
        panel = QFrame(objectName="panel")
        panel.setMinimumWidth(212)
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("Recordings", objectName="section"))
        self.review_count = QLabel(objectName="subtitle")
        layout.addWidget(self.review_count)
        self.source_list = QListWidget()
        for name in self.session.files:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.source_list.addItem(item)
        layout.addWidget(self.source_list, 1)
        self.source_list.currentRowChanged.connect(self.switch_source)
        return panel

    def build_viewer(self):
        panel = QFrame(objectName="panel")
        layout = QVBoxLayout(panel)
        title_row = QHBoxLayout()
        self.source_title = QLabel(objectName="section")
        title_row.addWidget(self.source_title, 1)
        self.review_checkbox = QCheckBox("CSV reviewed")
        self.review_checkbox.setToolTip("Mark the remaining unlabeled intervals as reviewed.")
        self.review_checkbox.toggled.connect(self.mark_reviewed)
        title_row.addWidget(self.review_checkbox)
        layout.addLayout(title_row)
        layout.addWidget(self.viewport, 1)

        transport = QHBoxLayout()
        for label, delta, tooltip in (
            ("−5 s", -5 * self.session.fps, "Seek backward five seconds"),
            ("◀", -1, "Go back one frame"),
        ):
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(partial(self.step, delta))
            transport.addWidget(button)
        self.play_button = QPushButton("Play")
        self.play_button.setMinimumWidth(68)
        self.play_button.clicked.connect(self.toggle_play)
        transport.addWidget(self.play_button)
        for label, delta, tooltip in (
            ("▶", 1, "Advance one frame"),
            ("+5 s", 5 * self.session.fps, "Seek forward five seconds"),
        ):
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(partial(self.step, delta))
            transport.addWidget(button)
        self.speed = QComboBox()
        for speed in (0.25, 0.5, 1.0, 2.0):
            self.speed.addItem(f"{speed:g}×", speed)
        self.speed.setCurrentIndex(2)
        self.speed.setAccessibleName("Playback speed")
        transport.addWidget(self.speed)
        transport.addStretch()
        self.timecode = QLabel(objectName="counter")
        transport.addWidget(self.timecode)
        layout.addLayout(transport)

        tools = QHBoxLayout()
        tools.addWidget(QLabel("Timeline", objectName="section"))
        tools.addStretch()
        self.timeline = AnnotationTimeline(self.session.fps)
        self.timeline.seek_requested.connect(self.seek)
        self.timeline.range_selected.connect(self.select_range)
        for label, action, tooltip in (
            ("−", partial(self.timeline.zoom, 1 / 0.65), "Zoom out"),
            ("+", partial(self.timeline.zoom, 0.65), "Zoom in"),
            ("Fit", lambda: self.timeline.set_view(0, self.session.num_frames), "Show the entire CSV"),
        ):
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(lambda checked=False, action=action: action())
            tools.addWidget(button)
        layout.addLayout(tools)
        layout.addWidget(self.timeline)
        self.pan = QScrollBar(Qt.Orientation.Horizontal)
        self.pan.setAccessibleName("Pan timeline")
        self.pan.valueChanged.connect(self.pan_timeline)
        self.timeline.view_changed.connect(self.update_pan)
        layout.addWidget(self.pan)
        legend = QHBoxLayout()
        for label, color in INTERVAL_COLORS.items():
            swatch = QLabel(f'<span style="color:{color}">●</span> {label.title()}')
            swatch.setStyleSheet("font-size: 11px;")
            legend.addWidget(swatch)
        legend.addStretch()
        layout.addLayout(legend)
        return panel

    def build_editor(self):
        panel = QFrame(objectName="panel")
        panel.setMinimumWidth(332)
        layout = QVBoxLayout(panel)
        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("Segment editor", objectName="section"), 1)
        new_button = QPushButton("New")
        new_button.clicked.connect(self.new_segment)
        title_row.addWidget(new_button)
        layout.addLayout(title_row)
        form = QFormLayout()
        self.start_input = QSpinBox()
        self.end_input = QSpinBox()
        for label, field in (("Start frame", self.start_input), ("End (exclusive)", self.end_input)):
            field.setKeyboardTracking(False)
            field.setAccessibleName(label)
            field.valueChanged.connect(self.update_selection)
            row = QHBoxLayout()
            row.addWidget(field, 1)
            mark = QPushButton("Use playhead")
            mark.clicked.connect(lambda checked=False, field=field: field.setValue(int(self.session.position)))
            row.addWidget(mark)
            form.addRow(label, row)
        self.label = QComboBox()
        for label in (*CLASS_IDS, "excluded"):
            self.label.addItem(label.title(), label)
        self.label.setAccessibleName("Activity")
        form.addRow("Activity", self.label)
        layout.addLayout(form)
        self.selection_info = QLabel(objectName="subtitle")
        layout.addWidget(self.selection_info)
        actions = QHBoxLayout()
        preview = QPushButton("Preview")
        preview.clicked.connect(self.preview)
        actions.addWidget(preview)
        self.save_button = QPushButton("Save segment", objectName="primary")
        self.save_button.clicked.connect(self.save_form)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Saved intervals", objectName="section"))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("Activity", "Start", "End excl.", "Seconds"))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self.load_selected_row)
        self.table.itemChanged.connect(self.edit_table_row)
        self.table.cellDoubleClicked.connect(self.jump_to_row)
        layout.addWidget(self.table, 1)
        self.delete_button = QPushButton("Delete selected")
        self.delete_button.clicked.connect(self.delete_selected)
        layout.addWidget(self.delete_button)
        return panel

    def set_message(self, message, error=False):
        self.notice.setText(message)
        self.notice.setStyleSheet("color: #ffacb7;" if error else "color: #a6b3cc;")

    def refresh_sources(self):
        active = {segment.source_file for segment in self.session.store.segments}
        active.update(name for name, ranges in self.session.excluded.items() if ranges)
        with QSignalBlocker(self.source_list):
            for index, name in enumerate(self.session.files):
                if name in self.session.reviewed:
                    status, color = "Reviewed", "#68dbbf"
                elif name in active:
                    status, color = "In progress", "#f3bf66"
                else:
                    status, color = "Unreviewed", "#aab8ce"
                item = self.source_list.item(index)
                item.setText(f"{name[:-4]}\n{status}")
                item.setForeground(QColor(color))
                item.setToolTip(name)
            self.source_list.setCurrentRow(self.session.file_index)
        self.review_count.setText(f"{len(self.session.reviewed)} of {len(self.session.files)} reviewed")

    def load_current_source(self):
        self.source_title.setText(self.session.source_file)
        self.timeline.set_source(self.session.num_frames)
        with QSignalBlocker(self.start_input), QSignalBlocker(self.end_input):
            self.start_input.setRange(0, self.session.num_frames - 1)
            self.end_input.setRange(1, self.session.num_frames)
        self.new_segment()
        self.refresh_annotations()
        self.refresh_playhead()

    def switch_source(self, row):
        if row < 0 or row == self.session.file_index:
            return
        try:
            self.session.load_source(row)
        except (OSError, ValueError) as error:
            self.refresh_sources()
            self.set_message(str(error), error=True)
            return
        self.load_current_source()
        self.set_message(f"Loaded {self.session.source_file}")

    def refresh_annotations(self, selected=None):
        file = self.session.source_file
        self.entries = [
            TimelineEntry(segment.class_name, segment.start_frame, segment.end_frame, segment.segment_id)
            for segment in self.session.store.segments if segment.source_file == file
        ]
        self.entries.extend(
            TimelineEntry("excluded", start, end) for start, end in self.session.excluded.get(file, [])
        )
        self.entries.sort(key=lambda entry: entry.start)
        with QSignalBlocker(self.table):
            self.table.clearContents()
            self.table.setRowCount(len(self.entries))
            self.table.clearSelection()
            for row, entry in enumerate(self.entries):
                values = (entry.label.title(), entry.start, entry.end, f"{(entry.end - entry.start) / self.session.fps:.2f}")
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if column == 3 or (column == 0 and entry.segment_id is None):
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if column == 0:
                        item.setForeground(QColor(INTERVAL_COLORS[entry.label]))
                    self.table.setItem(row, column, item)
                if entry.key == selected:
                    self.table.selectRow(row)
        reviewed = file in self.session.reviewed
        self.timeline.set_intervals([(entry.start, entry.end, entry.label) for entry in self.entries], reviewed)
        self.refresh_review()
        self.load_selected_row()

    def refresh_review(self):
        with QSignalBlocker(self.review_checkbox):
            self.review_checkbox.setChecked(self.session.source_file in self.session.reviewed)
        self.refresh_sources()

    def load_selected_row(self):
        indices = self.table.selectionModel().selectedRows()
        self.delete_button.setEnabled(bool(indices))
        if not indices:
            return
        entry = self.entries[indices[0].row()]
        self.editing_key = entry.key
        self.set_form(entry.start, entry.end, entry.label)

    def jump_to_row(self, row, column):
        self.seek(self.entries[row].start, follow=True)

    def set_form(self, start, end, label=None):
        with QSignalBlocker(self.start_input), QSignalBlocker(self.end_input):
            self.start_input.setValue(start)
            self.end_input.setValue(end)
        if label is not None:
            self.label.setCurrentIndex(self.label.findData(label))
        self.update_selection()

    def new_segment(self):
        self.editing_key = None
        self.table.clearSelection()
        start = self.session.frame
        self.set_form(start, start + 1)

    def select_range(self, start, end):
        self.new_segment()
        self.set_form(start, end)
        self.seek(start)

    def update_selection(self):
        start, end = self.start_input.value(), self.end_input.value()
        self.timeline.set_selection(start, end)
        self.save_button.setEnabled(end > start)
        self.save_button.setText("Save changes" if self.editing_key is not None else "Save segment")
        if end > start:
            count = end - start
            unit = "frame" if count == 1 else "frames"
            self.selection_info.setText(f"{count:,} {unit} · {count / self.session.fps:.2f} s")
        else:
            self.selection_info.setText("End must be after start")

    def remember(self, description, restore):
        self.undo_history.append((description, restore))
        self.undo_button.setEnabled(True)
        self.undo_button.setToolTip(f"Undo {description} (Ctrl+Z)")

    def undo(self):
        if not self.undo_history:
            return
        description, restore = self.undo_history[-1]
        try:
            restore()
        except (OSError, ValueError) as error:
            self.set_message(str(error), error=True)
            return
        self.undo_history.pop()
        self.undo_button.setEnabled(bool(self.undo_history))
        self.undo_button.setToolTip(
            f"Undo {self.undo_history[-1][0]} (Ctrl+Z)" if self.undo_history else "Undo an edit in this session"
        )
        self.new_segment()
        self.refresh_annotations()
        self.set_message(f"Undid {description}")

    def save_entry(self, label, start, end, key):
        session = self.session
        interval_length(start, end, session.num_frames)
        if key is not None and (label == "excluded") != isinstance(key, tuple):
            raise ValueError("Delete the interval before changing between excluded and labeled.")
        if label == "excluded":
            previous = session.excluded
            updated = previous.copy()
            ranges = list(updated.get(session.source_file, []))
            if key is not None:
                ranges.remove(list(key))
            updated[session.source_file] = sorted([*ranges, [start, end]])
            session.save_progress(excluded=updated)
            self.remember("exclusion edit", partial(session.save_progress, excluded=previous))
            return (start, end)

        previous = session.store.segments.copy()
        segment = session.store.save(session.source_file, label, start, end, key)
        self.remember("segment edit" if key else "segment addition", partial(session.store.restore, previous))
        return segment.segment_id

    def save_form(self):
        try:
            self.save_entry(
                self.label.currentData(), self.start_input.value(), self.end_input.value(), self.editing_key
            )
        except (OSError, ValueError) as error:
            self.set_message(str(error), error=True)
            return
        self.new_segment()
        self.refresh_annotations()
        self.set_message("Interval saved")

    def edit_table_row(self, item):
        row = item.row()
        entry = self.entries[row]
        try:
            label = self.table.item(row, 0).text().strip().lower()
            start = int(self.table.item(row, 1).text())
            end = int(self.table.item(row, 2).text())
            if (label, start, end) == (entry.label, entry.start, entry.end):
                return
            selected = self.save_entry(label, start, end, entry.key)
        except (OSError, ValueError) as error:
            self.refresh_annotations(selected=entry.key)
            self.set_message(str(error), error=True)
            return
        self.refresh_annotations(selected=selected)
        self.set_message("Interval updated")

    def delete_selected(self):
        key = self.editing_key
        if key is None:
            return
        session = self.session
        try:
            if isinstance(key, tuple):
                previous = session.excluded
                updated = previous.copy()
                remaining = [item for item in previous[session.source_file] if tuple(item) != key]
                if remaining:
                    updated[session.source_file] = remaining
                else:
                    del updated[session.source_file]
                session.save_progress(excluded=updated)
                restore = partial(session.save_progress, excluded=previous)
            else:
                previous = session.store.segments.copy()
                session.store.delete(key)
                restore = partial(session.store.restore, previous)
        except (OSError, ValueError) as error:
            self.set_message(str(error), error=True)
            return
        self.remember("interval deletion", restore)
        self.new_segment()
        self.refresh_annotations()
        self.set_message("Interval deleted")

    def mark_reviewed(self, checked):
        session = self.session
        previous = session.reviewed
        try:
            updated = previous | {session.source_file} if checked else previous - {session.source_file}
            session.save_progress(reviewed=updated)
        except (OSError, ValueError) as error:
            with QSignalBlocker(self.review_checkbox):
                self.review_checkbox.setChecked(session.source_file in previous)
            self.set_message(str(error), error=True)
            return
        self.remember("CSV review", partial(session.save_progress, reviewed=previous))
        self.timeline.set_intervals(self.timeline.intervals, checked)
        self.refresh_review()
        self.set_message("CSV marked reviewed" if checked else "CSV marked unreviewed")

    def update_pan(self, start, span):
        with QSignalBlocker(self.pan):
            self.pan.setRange(0, self.session.num_frames - span)
            self.pan.setPageStep(span)
            self.pan.setValue(start)
        self.pan.setEnabled(self.pan.maximum() > 0)

    def pan_timeline(self, start):
        self.timeline.set_view(start, self.timeline.span)

    def seek(self, frame, follow=False):
        self.session.seek(frame)
        self.refresh_playhead(follow)

    def step(self, frames, checked=False):
        self.seek(int(self.session.position) + frames, follow=True)

    def toggle_play(self):
        session = self.session
        if session.paused and session.position == session.num_frames:
            session.seek(0)
        session.paused = not session.paused
        self.previous_tick = time.perf_counter()
        self.refresh_playhead()

    def preview(self):
        session = self.session
        session.start_frame = self.start_input.value()
        session.end_frame = self.end_input.value()
        try:
            session.preview()
        except ValueError as error:
            self.set_message(str(error), error=True)
            return
        self.previous_tick = time.perf_counter()
        self.refresh_playhead(follow=True)
        self.set_message(f"Previewing [{session.start_frame}, {session.end_frame})")

    def tick(self):
        now = time.perf_counter()
        elapsed = now - self.previous_tick
        self.previous_tick = now
        if self.session.paused:
            return
        was_previewing = self.session.preview_end is not None
        self.session.advance(elapsed, self.speed.currentData())
        self.refresh_playhead(follow=True)
        if self.session.paused:
            self.set_message("Preview complete" if was_previewing else "End of recording")

    def refresh_playhead(self, follow=False):
        session = self.session
        frame = int(session.position)
        self.timeline.set_cursor(frame, follow)
        frame_label = "EOF" if frame == session.num_frames else str(frame)
        self.timecode.setText(f"{frame / session.fps:.2f} s · {frame_label} / {session.num_frames:,}")
        self.play_button.setText("Play" if session.paused else "Pause")
        source_frame = (session.source_file, session.frame)
        if source_frame != self.last_rendered:
            self.viewport.render_frame()
            self.last_rendered = source_frame

    def closeEvent(self, event):
        try:
            self.session.save_progress()
        except (OSError, ValueError) as error:
            self.set_message(f"Could not save cursor and review progress: {error}", error=True)
            answer = QMessageBox.question(self, "Close Studio?", self.notice.text() + "\nClose anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.timer.stop()
        self.viewport.release_renderer()
        event.accept()

