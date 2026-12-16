from pathlib import Path

import numpy as np

from humodiff.data.annotation import (
    SOURCE_CATEGORIES,
    AnnotationStore,
    interval_length,
    lock_annotation_directory,
    read_json,
    review_path,
    write_json_atomic,
)
from humodiff.data.loader import ROOT, list_motions, load_config, load_motion, parse_filename
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot

DEFAULT_OUTPUT = ROOT / "data/annotations/motion_segments.json"


def annotation_sources(paths):
    by_category = {category: [] for category in SOURCE_CATEGORIES}
    for path in paths:
        category = parse_filename(path)["category"]
        if category in by_category:
            by_category[category].append(path)
    return {path.name: path for group in by_category.values() for path in group}


class AnnotationSession:
    def __init__(self, output, start_file=None):
        output = Path(output)
        self.fps = load_config()["fps"]
        self.sources = annotation_sources(list_motions())
        if not self.sources:
            raise ValueError("No Walk, Jump, or Run CSV files found")
        self.files = list(self.sources)
        self.frame_counts = {}
        self.store = AnnotationStore(output, self.fps, self.frame_count)
        self.progress_path = review_path(output)
        progress = self.load_progress()
        self.progress_snapshot = progress
        self.store.validate_exclusions(progress, self.store.segments)
        self.reviewed = set(progress.get("reviewed_files", []))
        self.excluded = progress.get("excluded_intervals", {})
        self.model, self.data = load_robot()
        self.mapping = JointMapping(self.model)
        self.status = "Ready"
        last_file = progress.get("source_file")
        initial = start_file or last_file or self.files[0]
        if initial not in self.sources:
            raise ValueError(f"Unknown annotation source: {initial}")
        self.load_source(self.files.index(initial))
        if start_file is None:
            self.seek(progress.get("frame", 0))

    def load_progress(self):
        progress = read_json(self.progress_path, {})
        if not isinstance(progress, dict):
            raise ValueError(f"Expected a JSON object in {self.progress_path}")
        files = progress.get("reviewed_files", [])
        frame = progress.get("frame", 0)
        source = progress.get("source_file")
        if (
            not isinstance(files, list)
            or any(not isinstance(name, str) or name not in self.sources for name in files)
            or type(frame) is not int or frame < 0
            or (source is not None and (not isinstance(source, str) or source not in self.sources))
        ):
            raise ValueError(f"Invalid review progress in {self.progress_path}")
        return progress

    def save_progress(self, reviewed=None, excluded=None):
        reviewed = self.reviewed if reviewed is None else reviewed
        excluded = self.excluded if excluded is None else excluded
        progress = {
            **self.progress_snapshot,
            "source_file": self.source_file,
            "frame": int(self.position),
            "reviewed_files": sorted(reviewed),
        }
        if excluded or "excluded_intervals" in progress:
            progress["excluded_intervals"] = excluded
        with lock_annotation_directory(self.progress_path.parent):
            if self.load_progress() != self.progress_snapshot:
                raise ValueError(f"{self.progress_path} changed in another session. Reopen the annotator.")
            self.store.validate_exclusions(progress)
            write_json_atomic(self.progress_path, progress)
            self.progress_snapshot = progress
            self.reviewed = reviewed
            self.excluded = excluded

    def frame_count(self, source_file):
        if source_file not in self.frame_counts:
            self.frame_counts[source_file] = len(load_motion(self.sources[source_file]))
        return self.frame_counts[source_file]

    def load_source(self, index):
        name = self.files[index]
        motion = load_motion(self.sources[name])
        qpos = np.stack([self.mapping.frame_to_qpos(frame) for frame in motion])
        self.file_index = index
        self.source_file = name
        self.qpos = qpos
        self.num_frames = len(motion)
        self.frame_counts[name] = self.num_frames
        self.seek(0)
        self.clear_selection()
        self.status = f"Loaded {name}"

    def clear_selection(self):
        self.start_frame = None
        self.end_frame = None
        self.class_name = None
        self.editing_id = None

    @property
    def frame(self):
        return min(int(self.position), self.num_frames - 1)

    def seek(self, position):
        self.position = float(max(0, min(position, self.num_frames)))
        self.paused = True
        self.preview_end = None

    def advance(self, elapsed, speed=1.0):
        if self.paused:
            return
        position = self.position + elapsed * self.fps * speed
        if self.preview_end is not None and position >= self.preview_end:
            self.seek(self.preview_end - 1)
            self.status = "Preview complete"
        elif position >= self.num_frames:
            self.seek(self.num_frames)
            self.status = "End of file"
        else:
            self.position = position

    def mark_boundary(self, start):
        boundary = int(self.position)
        self.seek(boundary)
        if start:
            if boundary == self.num_frames:
                raise ValueError("Start must be a playable frame")
            self.start_frame = boundary
        else:
            self.end_frame = boundary
        self.status = "Start marked" if start else "Exclusive end marked"

    def selection_length(self):
        if self.start_frame is None or self.end_frame is None:
            raise ValueError("Mark both start and end")
        return interval_length(self.start_frame, self.end_frame, self.num_frames)

    def preview(self):
        self.selection_length()
        self.position = float(self.start_frame)
        self.preview_end = self.end_frame
        self.paused = False
        self.status = "Previewing selection"
