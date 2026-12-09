import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from humodiff.data.loader import (
    list_motions,
    load_config,
    load_motion,
    parse_filename,
)
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/dataset"

WINDOW = 120
STRIDE = 30
LIMIT_TOLERANCE = 1e-4


def main():

    config = load_config()
    fps = config["fps"]

    model, _ = load_robot()
    mapping = JointMapping(model)

    limits = model.jnt_range[mapping.joint_ids]
    limited = model.jnt_limited[mapping.joint_ids].astype(bool)

    lower = limits[:, 0]
    upper = limits[:, 1]

    categories = defaultdict(
        lambda: {
            "files": 0,
            "frames": 0,
            "windows": 0,
        }
    )

    durations = []
    velocities = []
    accelerations = []
    root_speeds = []

    violations = np.zeros(29, dtype=int)
    violated_frames = 0
    total_frames = 0

    files = list_motions()

    for path in files:

        motion = load_motion(path)
        metadata = parse_filename(path)

        frames = len(motion)
        joints = motion[:, 7:]
        root = motion[:, :3]

        # Temporal derivatives
        velocity = np.diff(joints, axis=0) * fps
        acceleration = np.diff(velocity, axis=0) * fps

        root_velocity = np.diff(root, axis=0) * fps

        root_speed = np.linalg.norm(root_velocity[:, :2], axis=1)

        velocities.append(velocity)
        accelerations.append(acceleration)
        root_speeds.append(root_speed)

        # Joint limit validation
        invalid = (
            (joints < lower - LIMIT_TOLERANCE) | (joints > upper + LIMIT_TOLERANCE)
        ) & limited

        violations += invalid.sum(axis=0)
        violated_frames += invalid.any(axis=1).sum()

        # Potential training windows
        windows = max(0, (frames - WINDOW) // STRIDE + 1)

        stats = categories[metadata["category"]]

        stats["files"] += 1
        stats["frames"] += frames
        stats["windows"] += windows

        durations.append(frames / fps)
        total_frames += frames

    velocity = np.concatenate(velocities)
    acceleration = np.concatenate(accelerations)
    root_speed = np.concatenate(root_speeds)

    durations = np.array(durations)

    print("\n=== MOTION DURATION ===")
    print(f"Files : {len(files)}")
    print(f"Min   : {durations.min():.2f} s")
    print(f"Max   : {durations.max():.2f} s")
    print(f"Mean  : {durations.mean():.2f} s")
    print(f"Total : {durations.sum():.2f} s")

    print("\n=== CATEGORY STATISTICS ===")

    for name, stats in sorted(categories.items()):

        print(
            f"{name:16s} | "
            f"Files: {stats['files']:2d} | "
            f"Frames: {stats['frames']:7d} | "
            f"Windows: {stats['windows']:5d}"
        )

    print("\n=== ROOT HORIZONTAL SPEED ===")
    print(f"Mean : {root_speed.mean():.3f} m/s")
    print(f"P95  : {np.percentile(root_speed, 95):.3f} m/s")
    print(f"Max  : {root_speed.max():.3f} m/s")

    print("\n=== JOINT STATISTICS ===")

    joint_stats = {}

    for i, name in enumerate(mapping.joint_names):

        stats = {
            "velocity_rms": float(np.sqrt(np.mean(velocity[:, i] ** 2))),
            "velocity_p95": float(np.percentile(np.abs(velocity[:, i]), 95)),
            "velocity_max": float(np.max(np.abs(velocity[:, i]))),
            "acceleration_p95": float(np.percentile(np.abs(acceleration[:, i]), 95)),
            "limit_violations": int(violations[i]),
        }

        joint_stats[name] = stats

        print(
            f"{name:28s} | "
            f"Vel P95: {stats['velocity_p95']:7.2f} | "
            f"Acc P95: {stats['acceleration_p95']:8.2f} | "
            f"Violations: {violations[i]}"
        )

    total_windows = sum(stats["windows"] for stats in categories.values())

    print("\n=== FINAL SUMMARY ===")
    print(f"Total frames    : {total_frames:,}")
    print(f"Potential windows: {total_windows:,}")
    print(f"Violated frames : {violated_frames:,}")
    print(f"Violation rate  : " f"{violated_frames / total_frames * 100:.4f}%")

    report = {
        "total_files": len(files),
        "total_frames": total_frames,
        "duration_seconds": float(durations.sum()),
        "window_size": WINDOW,
        "stride": STRIDE,
        "total_windows": total_windows,
        "categories": dict(categories),
        "violated_frames": int(violated_frames),
        "violation_rate": float(violated_frames / total_frames),
        "joint_statistics": joint_stats,
        "motion_durations": durations.tolist(),
        "root_speed": {
            "mean": float(root_speed.mean()),
            "p95": float(np.percentile(root_speed, 95)),
            "max": float(root_speed.max()),
        },
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / "statistical_analysis.json"

    path.write_text(json.dumps(report, indent=4))

    print(f"\nReport saved: {path}")
    print("[PASS] Statistical analysis completed")


if __name__ == "__main__":
    main()
