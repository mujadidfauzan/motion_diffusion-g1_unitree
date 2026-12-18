"""List and play screened, generated HUMODIFF trajectories in MuJoCo."""

import argparse
import json
import math
import re
import sys

import mujoco
import numpy as np

from humodiff.data.annotation import CLASS_IDS, read_json
from humodiff.data.motion_validity import validate_playback_motion
from humodiff.diffusion.sampling import SAMPLING_DIR, validate_seed
from humodiff.simulation.playback import MotionPlayer, play_sequence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--class", dest="class_name", choices=CLASS_IDS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--list", action="store_true", help="List completed sample reports and their playback status")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true", help="Keep playing the clip until the viewer closes")
    args = parser.parse_args()
    if not args.list and (args.class_name is None or args.seed is None):
        parser.error("Playback requires --class and --seed")
    try:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
            raise ValueError("Invalid run ID")
        if args.seed is not None:
            validate_seed(args.seed)
        if not math.isfinite(args.speed) or args.speed <= 0:
            raise ValueError("Playback speed must be positive and finite")
        directory = SAMPLING_DIR / args.run_id
        summary = read_json(directory / "summary.json", None)
        if not isinstance(summary, dict):
            raise ValueError(f"Sampling summary is missing: {directory / 'summary.json'}")
        matches = [
            sample for sample in summary["samples"]
            if (args.class_name is None or sample["class_name"] == args.class_name)
            and (args.seed is None or sample["seed"] == args.seed)
        ]
        if args.list:
            for sample in matches:
                print(f"{sample['class_name']}  seed={sample['seed']}  status={sample['status']}  "
                      f"playback={sample['playback_allowed']}  warnings={sample['kinematic_warning_count']}")
            if not matches:
                print("No generated samples match this selection.")
            return 0
        if len(matches) != 1:
            raise ValueError("Expected exactly one matching sample in the sampling summary")
        sample = matches[0]
        folder = directory / args.class_name / f"seed_{args.seed:04d}"
        metadata = read_json(folder / "metadata.json", None)
        report = read_json(folder / "validity_report.json", None)
        if not isinstance(metadata, dict) or not isinstance(report, dict):
            raise ValueError(f"Sample metadata or validity report is missing: {folder}")
        if not sample["playback_allowed"] or not report["playback_allowed"] or report["numerical_errors"]:
            raise ValueError(f"Sample has numerical failures. See {folder / 'validity_report.json'}")
        if (metadata["class_name"], metadata["seed"]) != (args.class_name, args.seed):
            raise ValueError("Sample metadata does not match the requested class and seed")
        fps, horizon = metadata["fps"], metadata["horizon"]
        if type(fps) is not int or fps < 1 or type(horizon) is not int or horizon < 1:
            raise ValueError("Sample has invalid playback FPS or horizon")
        motion = np.load(folder / "decoded_motion.npy", allow_pickle=False)
        validate_playback_motion(motion, horizon)
        warnings = report["kinematic_warnings"]
        checkpoint = metadata["checkpoint"]
        experiment = f"epoch {checkpoint['epoch']}" if checkpoint else "analytical-only control"
        label = (f"{args.class_name} | seed {args.seed} | {experiment} | "
                 f"{horizon} frames @ {fps} FPS | {len(warnings)} warnings")
        print(label, flush=True)
        if checkpoint:
            print(f"Checkpoint SHA-256: {checkpoint['sha256']}", flush=True)
        for warning in warnings:
            print(f"Kinematic warning: {json.dumps(warning)}", flush=True)
        if args.loop:
            MotionPlayer(motion, fps=fps).play(speed=args.speed, loop=True)
        else:
            play_sequence([motion], [label], fps, args.speed)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, mujoco.FatalError) as error:
        print(f"Playback failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
