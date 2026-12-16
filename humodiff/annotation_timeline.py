import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

INTERVAL_COLORS = {
    "walk": "#30d0b3",
    "jump": "#f3bf66",
    "run": "#82a9ff",
    "excluded": "#bd6576",
    "reviewed": "#635897",
    "unannotated": "#333d50",
}


class AnnotationTimeline(QWidget):
    seek_requested = Signal(int)
    range_selected = Signal(int, int)
    view_changed = Signal(int, int)

    margin = 14
    lane_top = 33
    lane_height = 27

    def __init__(self, fps, parent=None):
        super().__init__(parent)
        self.fps = fps
        self.setMinimumHeight(83)
        self.setMouseTracking(True)
        self.setToolTip("Drag to scrub. Shift-drag to select. Scroll to zoom. Right-drag to pan.")
        self.num_frames = self.span = 1
        self.view_start = self.cursor = 0
        self.intervals = []
        self.reviewed = False
        self.selection = None
        self.drag_range = None
        self.pan_anchor = None

    def set_source(self, num_frames):
        self.num_frames = num_frames
        self.set_view(0, num_frames)

    def set_intervals(self, intervals, reviewed):
        self.intervals = intervals
        self.reviewed = reviewed
        self.update()

    def set_selection(self, start, end):
        self.selection = (start, end) if start < end else None
        self.update()

    def set_cursor(self, frame, follow=False):
        self.cursor = frame
        if follow and not self.view_start <= frame <= self.view_start + self.span:
            self.set_view(frame - self.span // 2, self.span)
        self.update()

    def set_view(self, start, span):
        self.span = max(min(8, self.num_frames), min(self.num_frames, round(span)))
        self.view_start = max(0, min(self.num_frames - self.span, round(start)))
        self.view_changed.emit(self.view_start, self.span)
        self.update()

    def zoom(self, factor, anchor=None):
        if anchor is None:
            if self.view_start <= self.cursor <= self.view_start + self.span:
                anchor = self.cursor
            else:
                anchor = self.view_start + self.span / 2
        ratio = (anchor - self.view_start) / self.span
        span = max(min(8, self.num_frames), min(self.num_frames, round(self.span * factor)))
        self.set_view(anchor - span * ratio, span)

    @property
    def track_width(self):
        return max(1, self.width() - 2 * self.margin)

    def frame_at(self, x):
        offset = max(0.0, min(1.0, (x - self.margin) / self.track_width))
        return self.view_start + round(offset * self.span)

    def x_at(self, frame):
        return self.margin + (frame - self.view_start) * self.track_width / self.span

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            self.zoom(0.75 ** (delta / 120), self.frame_at(event.position().x()))
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event):
        x = event.position().x()
        if event.button() == Qt.MouseButton.RightButton:
            self.pan_anchor = (x, self.view_start)
        elif event.button() == Qt.MouseButton.LeftButton:
            frame = self.frame_at(x)
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.drag_range = (frame, frame)
            else:
                self.seek_requested.emit(frame)
        else:
            return super().mousePressEvent(event)
        event.accept()

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if self.pan_anchor is not None:
            origin_x, origin_frame = self.pan_anchor
            self.set_view(origin_frame - (x - origin_x) * self.span / self.track_width, self.span)
        elif self.drag_range is not None:
            self.drag_range = (self.drag_range[0], self.frame_at(x))
            self.update()
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.seek_requested.emit(self.frame_at(x))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.pan_anchor = None
        elif event.button() == Qt.MouseButton.LeftButton:
            frame = self.frame_at(event.position().x())
            if self.drag_range is not None:
                start, end = sorted((self.drag_range[0], frame))
                self.drag_range = None
                if start < end:
                    self.range_selected.emit(start, end)
                self.update()
            else:
                self.seek_requested.emit(frame)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151b28"))
        ruler = QRectF(self.margin, 0, self.track_width, self.height())
        painter.setClipRect(ruler)
        lane = QRectF(self.margin, self.lane_top, self.track_width, self.lane_height)
        background = "reviewed" if self.reviewed else "unannotated"
        painter.fillRect(lane, QColor(INTERVAL_COLORS[background]))
        for start, end, label in self.intervals:
            left, right = self.x_at(start), self.x_at(end)
            rect = QRectF(left, self.lane_top, max(1, right - left), self.lane_height)
            if not rect.intersects(lane):
                continue
            painter.fillRect(rect, QColor(INTERVAL_COLORS[label]))
            painter.setPen(QColor("#172134") if label != "excluded" else QColor("#fff5f6"))
            text = label.title()
            if rect.width() > painter.fontMetrics().horizontalAdvance(text) + 12:
                painter.drawText(rect.adjusted(6, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, text)

        painter.setPen(QColor("#aab8ce"))
        target = max(1, self.span / max(1, self.track_width // 100)) / self.fps
        power = 10 ** math.floor(math.log10(target))
        seconds = next(value * power for value in (1, 2, 5, 10) if value * power >= target)
        step = max(1, round(seconds * self.fps))
        first = (self.view_start + step - 1) // step * step
        for frame in range(first, self.view_start + self.span + 1, step):
            x = self.x_at(frame)
            painter.drawLine(QPointF(x, 24), QPointF(x, 31))
            text = f"{frame / self.fps:.2f}".rstrip("0").rstrip(".")
            painter.drawText(QPointF(x + 3, 18), f"{text}s")

        selection = sorted(self.drag_range) if self.drag_range is not None else self.selection
        if selection:
            start, end = selection
            painter.setPen(QPen(QColor("#eaf1ff"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(self.x_at(start), self.lane_top - 2,
                                    self.x_at(end) - self.x_at(start), self.lane_height + 4))
        if self.view_start <= self.cursor <= self.view_start + self.span:
            cursor_x = min(lane.right() - 1, max(lane.left() + 1, self.x_at(self.cursor)))
            painter.setPen(QPen(QColor("#ffebc2"), 2))
            painter.drawLine(QPointF(cursor_x, 21), QPointF(cursor_x, 72))
