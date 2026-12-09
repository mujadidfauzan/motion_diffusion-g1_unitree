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

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/dataset"


def main():
    config = load_config()
    fps = config["fps"]

    files = list_motions()

    if not files:
        raise RuntimeError("No motion files found")

    categories = defaultdict(lambda: {"files": 0, "frames": 0})

    subjects = set()
    motions = []
    all_frames = []

    for path in files:
        motion = load_motion(path)
        metadata = parse_filename(path)

        frames = len(motion)
        category = metadata["category"]

        categories[category]["files"] += 1
        categories[category]["frames"] += frames

        subjects.add(metadata["subject"])

        quat_norm = np.linalg.norm(motion[:, 3:7], axis=1)

        motions.append(
            {
                "file": path.name,
                **metadata,
                "frames": frames,
                "duration": frames / fps,
                "quat_max_error": float(np.max(np.abs(quat_norm - 1))),
            }
        )

        all_frames.append(motion)

    data = np.concatenate(all_frames, axis=0)

    total_frames = len(data)

    root = data[:, :3]
    quat = data[:, 3:7]
    joints = data[:, 7:]

    norms = np.linalg.norm(quat, axis=1)
    errors = np.abs(norms - 1)

    print("\n=== DATASET SUMMARY ===")
    print(f"Files       : {len(files)}")
    print(f"Categories  : {len(categories)}")
    print(f"Subjects    : {sorted(subjects)}")
    print(f"Total frames: {total_frames:,}")
    print(f"Duration    : {total_frames / fps:.2f} s")
    print(f"Hours       : {total_frames / fps / 3600:.3f}")
    print(f"Data shape  : {data.shape}")

    print("\n=== CATEGORY DISTRIBUTION ===")

    for name, stats in sorted(categories.items()):
        percentage = stats["frames"] / total_frames * 100

        print(
            f"{name:16s} | "
            f"Files: {stats['files']:2d} | "
            f"Frames: {stats['frames']:7d} | "
            f"{percentage:6.2f}%"
        )

    print("\n=== ROOT POSITION ===")
    print("Min :", root.min(axis=0))
    print("Max :", root.max(axis=0))
    print("Mean:", root.mean(axis=0))

    print("\n=== QUATERNION VALIDATION ===")
    print(f"Mean norm error: {errors.mean():.8f}")
    print(f"Max norm error : {errors.max():.8f}")

    print("\n=== JOINT STATISTICS (DEGREES) ===")

    joint_stats = {}

    for i, name in enumerate(config["joint_names"]):
        values = np.rad2deg(joints[:, i])

        stats = {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }

        joint_stats[name] = stats

        print(
            f"{name:28s} | "
            f"Min: {stats['min']:8.2f} | "
            f"Max: {stats['max']:8.2f} | "
            f"Std: {stats['std']:7.2f}"
        )

    report = {
        "num_files": len(files),
        "total_frames": total_frames,
        "duration_seconds": total_frames / fps,
        "fps": fps,
        "subjects": sorted(subjects),
        "categories": dict(categories),
        "quaternion_max_error": float(errors.max()),
        "joint_statistics_deg": joint_stats,
        "motions": motions,
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / "dataset_summary.json"

    path.write_text(json.dumps(report, indent=4))

    print(f"\nReport saved: {path}")

    if errors.max() > 1e-3:
        raise ValueError("Quaternion norm validation failed")

    print("[PASS] Dataset inspection completed")


if __name__ == "__main__":
    main()
