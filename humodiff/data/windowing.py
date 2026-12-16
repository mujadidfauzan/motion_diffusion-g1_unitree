"""Fixed-length extraction and provenance for individual annotated segments."""

from dataclasses import dataclass

from humodiff.data.coordinates import RootFrame, world_to_local
from humodiff.data.representation import validate_motion
from humodiff.data.verification import candidate_windows


@dataclass(frozen=True)
class WindowProvenance:
    segment_id: str
    source_file: str
    subject: int
    class_id: int
    start_frame: int
    end_frame: int
    root_frame: RootFrame
    split: str


def validate_window_config(horizon, stride):
    if type(horizon) is not int or horizon < 1 or type(stride) is not int or stride < 1:
        raise ValueError("Window horizon and stride must be positive integers")


def window_segment(segment, motion, horizon, stride, split):
    """Yield a local pose matrix and provenance for each complete source window."""
    validate_window_config(horizon, stride)
    motion = validate_motion(motion)
    if segment.num_frames != len(motion) or segment.end_frame - segment.start_frame != len(motion):
        raise ValueError(f"Motion does not match annotated frame count for {segment.segment_id}")

    count = candidate_windows(len(motion), horizon, stride)
    for index in range(count):
        offset = index * stride
        start = segment.start_frame + offset
        try:
            local, root_frame = world_to_local(motion[offset : offset + horizon])
        except ValueError as error:
            raise ValueError(
                f"{segment.segment_id} {segment.source_file} [{start}, {start + horizon}): {error}"
            ) from error
        yield local, WindowProvenance(
            segment_id=segment.segment_id, source_file=segment.source_file,
            subject=segment.subject, class_id=segment.class_id,
            start_frame=start, end_frame=start + horizon,
            root_frame=root_frame, split=split,
        )
