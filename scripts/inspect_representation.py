import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.representation import (
    DEFAULT_REPRESENTATION_CONFIG,
    FEATURE_SLICES,
    NUM_FEATURES,
    load_representation_config,
    pack_motion,
    unpack_motion,
)
from humodiff.data.verification import DATASET_VERSION, DEFAULT_MANIFEST, distribution, load_verified_segments


def summarize_segments(segments, config, fps):
    # Stack frames for aggregate statistics only. The original segments stay separate.
    samples = np.concatenate(segments, axis=0) if segments else np.empty((0, NUM_FEATURES))
    groups = {}
    for name, columns in FEATURE_SLICES.items():
        values = samples[:, columns]
        groups[name] = {
            "shape": list(values.shape),
            "units": config["feature_groups"][name]["units"],
            **distribution(values),
        }
    quaternions = samples[:, FEATURE_SLICES["root_quaternion"]]
    return {
        "segments": len(segments),
        "shape": list(samples.shape),
        "duration_seconds": len(samples) / fps,
        "feature_groups": groups,
        "quaternion_norm": distribution(np.linalg.norm(quaternions, axis=1)),
    }


def inspect_manifest(manifest_path, config_path=DEFAULT_REPRESENTATION_CONFIG):
    config = load_representation_config(config_path)
    fps, segments = load_verified_segments(manifest_path)
    by_class = {name: [] for name in CLASS_IDS}
    all_segments = []
    for segment, clip in segments:
        packed = pack_motion(*unpack_motion(clip))
        if not np.array_equal(clip, packed):
            raise ValueError(f"Pack/unpack changed values in segment {segment.segment_id}")
        all_segments.append(packed)
        by_class[segment.class_name].append(packed)

    return {
        "dataset_version": DATASET_VERSION,
        "representation": config["name"],
        "coordinate_frame": "source_world",
        "fps": fps,
        "source_files": len({segment.source_file for segment, _ in segments}),
        "pack_unpack_exact_segments": len(all_segments),
        "overall": summarize_segments(all_segments, config, fps),
        "by_class": {
            label: {"class_id": CLASS_IDS[label], **summarize_segments(segments, config, fps)}
            for label, segments in by_class.items()
        },
    }


def print_summary(report):
    print(f"{report['representation']} | Dataset {report['dataset_version']} | {report['fps']} FPS")
    print("Coordinates: original world-frame root pose and absolute joint angles.")
    print(f"Exact pack/unpack round-trips: {report['pack_unpack_exact_segments']} segments "
          f"from {report['source_files']} CSVs")
    for label, stats in (("overall", report["overall"]), *report["by_class"].items()):
        shape = tuple(stats["shape"])
        print(f"\n{label}: {stats['segments']} segments, shape {shape}, {stats['duration_seconds']:.2f} s")
        for name, group in stats["feature_groups"].items():
            size = tuple(group["shape"])
            summary = (
                f"min={group['min']:.6f} max={group['max']:.6f} "
                f"mean={group['mean']:.6f} median={group['median']:.6f} p95={group['p95']:.6f}"
                if group["count"] else "no samples"
            )
            print(f"  {name:18s} {str(size):>13s} {group['units']:8s} {summary}")
        norm = stats["quaternion_norm"]
        if norm["count"]:
            print(f"  quaternion norm: [{norm['min']:.9f}, {norm['max']:.9f}]")


def main():
    parser = argparse.ArgumentParser(description="Inspect local_pose_36 column groups on Dataset v0.1 source segments.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_REPRESENTATION_CONFIG)
    parser.add_argument("--json", action="store_true", help="Print the statistics as JSON")
    args = parser.parse_args()
    try:
        report = inspect_manifest(args.manifest, args.config)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Representation inspection failed: {error}\n")

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_summary(report)


if __name__ == "__main__":
    main()
