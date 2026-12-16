import argparse
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from humodiff.data.annotation import CLASS_IDS, MotionSegment, interval_length, read_json
from humodiff.data.loader import list_motions
from humodiff.data.verification import DEFAULT_MANIFEST, load_source
from humodiff.simulation.playback import play_sequence


def matching_segments(manifest, segment_id=None, class_name=None):
    if not isinstance(manifest, dict) or manifest.get("verification", {}).get("structural_status") != "passed":
        raise ValueError("A structurally verified dataset manifest is required.")
    if manifest.get("class_mapping") != CLASS_IDS:
        raise ValueError("Invalid class mapping in dataset manifest.")
    fps = manifest["fps"]
    if type(fps) is not int or fps <= 0:
        raise ValueError("Invalid playback FPS in dataset manifest.")
    segments = [MotionSegment(**record) for record in manifest["segments"]]
    selected = [
        s for s in segments if (segment_id is None or s.segment_id == segment_id)
        and (class_name is None or s.class_name == class_name)
    ]
    if not selected:
        raise ValueError("No segments match the playback selection.")
    return fps, selected


def describe(segment, fps):
    return (
        f"{segment.segment_id} | {segment.class_name} ({segment.class_id}) | {segment.source_file}\n"
        f"[{segment.start_frame}, {segment.end_frame}) | {segment.num_frames} frames | "
        f"{segment.num_frames / fps:.2f} s"
    )


def play_selected(clips, segments, fps, speed):
    play_sequence(clips, [describe(segment, fps) for segment in segments], fps, speed)


def main():
    parser = argparse.ArgumentParser(description="Play verified segments once in one MuJoCo viewer.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--segment-id")
    parser.add_argument("--class", dest="class_name", choices=CLASS_IDS)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--list", action="store_true", help="List matching metadata without opening the viewer")
    args = parser.parse_args()
    try:
        if not np.isfinite(args.speed) or args.speed <= 0:
            raise ValueError("Speed must be positive and finite.")
        manifest = read_json(args.manifest, None)
        fps, segments = matching_segments(manifest, args.segment_id, args.class_name)
        if args.list:
            for segment in segments:
                print(describe(segment, fps))
            return
        paths = {path.name: path for path in list_motions()}

        @lru_cache(maxsize=None)
        def source_motion(name):
            if name not in paths:
                raise ValueError(f"Source CSV is missing: {name}")
            motion, checksum = load_source(paths[name])
            if checksum != manifest["sources"][name]["sha256"]:
                raise ValueError(f"Source CSV does not match the verified snapshot: {name}")
            return motion

        clips = []
        for segment in segments:
            motion = source_motion(segment.source_file)
            interval_length(segment.start_frame, segment.end_frame, len(motion))
            clips.append(motion[segment.start_frame:segment.end_frame])
        print("Kinematic playback. Dynamic feasibility requires separate testing.", flush=True)
        play_selected(clips, segments, fps, args.speed)
    except (OSError, TypeError, ValueError, KeyError, mujoco.FatalError) as error:
        parser.exit(1, f"Segment playback error: {error}\n")


if __name__ == "__main__":
    main()
