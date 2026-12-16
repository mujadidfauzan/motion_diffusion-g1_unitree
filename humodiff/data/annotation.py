import fcntl
import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from humodiff.data.loader import parse_filename

CLASS_IDS = {"walk": 0, "jump": 1, "run": 2}
SOURCE_CATEGORIES = ("walk", "jumps", "run")


def review_path(manifest):
    if manifest.name == "motion_segments.json":
        return manifest.with_name("review_status.json")
    return manifest.with_name(f"{manifest.stem}_review_status.json")


def read_json(path, default):
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return default
    except ValueError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error


@contextmanager
def lock_annotation_directory(directory):
    directory.mkdir(parents=True, exist_ok=True)
    # The directory remains the lock target when a JSON file is replaced.
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def write_json_atomic(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(records, file, indent=4, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def interval_length(start_frame, end_frame, source_frames):
    if type(start_frame) is not int or type(end_frame) is not int:
        raise ValueError("Start and end frames must be integers")
    if not 0 <= start_frame < end_frame <= source_frames:
        raise ValueError(f"Expected 0 <= start < end <= {source_frames}")
    return end_frame - start_frame


@dataclass(frozen=True)
class MotionSegment:
    segment_id: str
    source_file: str
    subject: int
    motion_id: int
    class_name: str
    class_id: int
    start_frame: int
    end_frame: int
    num_frames: int
    duration_seconds: float


class AnnotationStore:
    def __init__(self, path, fps, frame_count):
        self.path = Path(path)
        self.fps = fps
        self.frame_count = frame_count
        self.segments = self._load()

    def _make_segment(self, segment_id, source_file, class_name, start_frame, end_frame):
        if type(source_file) is not str:
            raise ValueError("Source file must be a CSV filename")
        if Path(source_file).name != source_file or not source_file.endswith(".csv"):
            raise ValueError(f"Invalid source filename: {source_file}")

        source = parse_filename(source_file)
        if source["category"] not in SOURCE_CATEGORIES:
            raise ValueError(f"Unsupported source category in {source_file}")
        if type(class_name) is not str or class_name not in CLASS_IDS:
            raise ValueError(f"Unknown class: {class_name}")
        try:
            length = self.frame_count(source_file)
        except KeyError as error:
            raise ValueError(f"Source file is missing from the dataset: {source_file}") from error
        num_frames = interval_length(start_frame, end_frame, length)
        return MotionSegment(
            segment_id=segment_id,
            source_file=source_file,
            subject=source["subject"],
            motion_id=source["motion_id"],
            class_name=class_name,
            class_id=CLASS_IDS[class_name],
            start_frame=start_frame,
            end_frame=end_frame,
            num_frames=num_frames,
            duration_seconds=num_frames / self.fps,
        )

    @staticmethod
    def _check_overlap(segment, existing):
        for other in existing:
            if (
                segment.source_file == other.source_file
                and segment.start_frame < other.end_frame
                and other.start_frame < segment.end_frame
            ):
                raise ValueError(
                    f"Overlaps {other.segment_id} "
                    f"[{other.start_frame}, {other.end_frame}) in {segment.source_file}"
                )

    def _load(self):
        return self._validate_records(read_json(self.path, []))

    def _validate_records(self, records):
        if not isinstance(records, list):
            raise ValueError(f"Expected a JSON array in {self.path}")
        segments = []
        ids = set()
        for index, record in enumerate(records):
            try:
                segment = MotionSegment(**record)
                if type(segment.segment_id) is not str or not segment.segment_id.strip():
                    raise ValueError("Expected a non-empty segment ID")
                if segment.segment_id in ids:
                    raise ValueError(f"Duplicate segment ID: {segment.segment_id}")
                expected = self._make_segment(
                    segment.segment_id, segment.source_file, segment.class_name,
                    segment.start_frame, segment.end_frame,
                )
                for name in ("subject", "motion_id", "class_id", "num_frames"):
                    value = getattr(segment, name)
                    if type(value) is not int or value != getattr(expected, name):
                        raise ValueError(f"Inconsistent {name}")
                duration = segment.duration_seconds
                if type(duration) not in (int, float) or not math.isclose(
                    duration, expected.duration_seconds, abs_tol=1e-9
                ):
                    raise ValueError("Inconsistent duration_seconds")
                self._check_overlap(expected, segments)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid record {index + 1} in {self.path}: {error}") from error
            ids.add(expected.segment_id)
            segments.append(expected)
        return segments

    def validate_exclusions(self, progress, segments=None):
        if not isinstance(progress, dict):
            raise ValueError(f"Expected a JSON object in {review_path(self.path)}")
        ranges_by_source = progress.get("excluded_intervals", {})
        if not isinstance(ranges_by_source, dict):
            raise ValueError("Excluded intervals must be grouped by source CSV")
        if segments is None:
            segments = self._load()
        for source, ranges in ranges_by_source.items():
            try:
                length = self.frame_count(source)
            except KeyError as error:
                raise ValueError(f"Unknown source for exclusions: {source}") from error
            if not isinstance(ranges, list):
                raise ValueError(f"Expected a list of excluded intervals in {source}")
            for interval in ranges:
                if not isinstance(interval, list) or len(interval) != 2:
                    raise ValueError(f"Expected [start, end) for exclusions in {source}")
                start, end = interval
                interval_length(start, end, length)
                for segment in segments:
                    if (
                        segment.source_file == source
                        and start < segment.end_frame
                        and segment.start_frame < end
                    ):
                        raise ValueError(
                            f"Excluded interval [{start}, {end}) overlaps "
                            f"{segment.class_name} [{segment.start_frame}, {segment.end_frame}) in {source}"
                        )
            ordered = sorted(ranges)
            if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                raise ValueError(f"Excluded intervals overlap in {source}")

    def _commit(self, segments):
        with lock_annotation_directory(self.path.parent):
            if self._load() != self.segments:
                raise ValueError(f"{self.path} changed in another session. Reopen the annotator.")
            self.validate_exclusions(read_json(review_path(self.path), {}), segments)
            write_json_atomic(self.path, [asdict(segment) for segment in segments])
            self.segments = segments

    def restore(self, segments):
        """Restore a previous snapshot when undoing a Studio edit."""
        self._commit(self._validate_records([asdict(segment) for segment in segments]))

    def save(self, source_file, class_name, start_frame, end_frame, segment_id=None):
        new_id = segment_id or f"{class_name}_{uuid4().hex[:12]}"
        segment = self._make_segment(new_id, source_file, class_name, start_frame, end_frame)
        if segment_id is None:
            self._check_overlap(segment, self.segments)
            self._commit([*self.segments, segment])
        else:
            index = self._index_of(segment_id)
            if self.segments[index].source_file != source_file:
                raise ValueError("An edit must refer to the original source file")
            self._check_overlap(segment, self.segments[:index] + self.segments[index + 1 :])
            updated = self.segments.copy()
            updated[index] = segment
            self._commit(updated)
        return segment

    def _index_of(self, segment_id):
        for index, segment in enumerate(self.segments):
            if segment.segment_id == segment_id:
                return index
        raise ValueError(f"Unknown segment ID: {segment_id}")

    def delete(self, segment_id):
        index = self._index_of(segment_id)
        deleted = self.segments[index]
        self._commit(self.segments[:index] + self.segments[index + 1 :])
        return deleted

    def undo_last(self):
        if not self.segments:
            raise ValueError("No saved segments to undo")
        return self.delete(self.segments[-1].segment_id)
