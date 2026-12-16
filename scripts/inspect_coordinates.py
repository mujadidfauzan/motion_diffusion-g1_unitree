import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.coordinates import HEADING_TOLERANCE, local_to_world, world_to_local
from humodiff.data.representation import JOINT_ANGLES, ROOT_QUATERNION, ROOT_XY, ROOT_Z
from humodiff.data.verification import DATASET_VERSION, DEFAULT_MANIFEST, DEFAULT_REPORT_DIR, load_verified_segments
from humodiff.simulation.playback import play_sequence

OUTPUT_DIR = DEFAULT_REPORT_DIR / "coordinates"
VERIFICATION_TOLERANCE = 1e-9


def max_abs(values):
    return float(np.max(np.abs(values), initial=0.0))


def coordinate_checks(world, local, frame):
    reconstructed = local_to_world(local, frame)
    world_rotation = Rotation.from_quat(world[:, ROOT_QUATERNION])
    local_quaternions = local[:, ROOT_QUATERNION]
    local_rotation = Rotation.from_quat(local_quaternions)
    reconstructed_rotation = Rotation.from_quat(reconstructed[:, ROOT_QUATERNION])
    world_forward = world_rotation.apply([1.0, 0.0, 0.0])[:, :2]
    local_forward = local_rotation.apply([1.0, 0.0, 0.0])[:, :2]
    well_defined = np.linalg.norm(world_forward, axis=1) > HEADING_TOLERANCE
    world_heading = np.arctan2(world_forward[well_defined, 1], world_forward[well_defined, 0])
    local_heading = np.arctan2(local_forward[well_defined, 1], local_forward[well_defined, 0])
    heading_error = np.angle(np.exp(1j * (local_heading - world_heading + frame.initial_yaw)))

    world_xy, local_xy = world[:, ROOT_XY], local[:, ROOT_XY]
    world_steps = np.linalg.norm(np.diff(world_xy, axis=0), axis=1)
    local_steps = np.linalg.norm(np.diff(local_xy, axis=0), axis=1)
    local_dots = np.einsum("ij,ij->i", local_quaternions[:-1], local_quaternions[1:])
    metrics = {
        "initial_local_xy_error_m": float(np.linalg.norm(local_xy[0])),
        "initial_local_heading_error_rad": abs(float(np.arctan2(local_forward[0, 1], local_forward[0, 0]))),
        "relative_heading_max_error_rad": max_abs(heading_error),
        "gravity_direction_max_error": float(np.max(np.linalg.norm(
            local_rotation.inv().apply([0.0, 0.0, 1.0]) - world_rotation.inv().apply([0.0, 0.0, 1.0]),
            axis=1,
        ))),
        "pairwise_xy_distance_max_error_m": max_abs(pdist(local_xy) - pdist(world_xy)),
        "path_length_error_m": abs(float(local_steps.sum() - world_steps.sum())),
        "position_reconstruction_max_error_m": float(np.max(np.linalg.norm(
            reconstructed[:, :ROOT_Z.stop] - world[:, :ROOT_Z.stop], axis=1,
        ))),
        "orientation_reconstruction_max_error_rad": max_abs(
            (reconstructed_rotation.inv() * world_rotation).magnitude()
        ),
        "quaternion_norm_max_error": max_abs(np.linalg.norm(local_quaternions, axis=1) - 1),
    }
    exact = {
        "absolute_root_z_unchanged": bool(np.array_equal(local[:, ROOT_Z], world[:, ROOT_Z])
                                         and np.array_equal(reconstructed[:, ROOT_Z], world[:, ROOT_Z])),
        "joint_angles_unchanged": bool(np.array_equal(local[:, JOINT_ANGLES], world[:, JOINT_ANGLES])
                                      and np.array_equal(reconstructed[:, JOINT_ANGLES], world[:, JOINT_ANGLES])),
        "quaternion_sign_continuity": bool(np.all(local_dots >= -VERIFICATION_TOLERANCE)),
        "initial_quaternion_sign_canonical": bool(local_quaternions[0, np.argmax(np.abs(local_quaternions[0]))] > 0),
    }
    length = float(world_steps.sum())
    displacement = float(np.linalg.norm(world_xy[-1] - world_xy[0]))
    return {
        "passed": all(value <= VERIFICATION_TOLERANCE for value in metrics.values()) and all(exact.values()),
        "errors": metrics, "exact_checks": exact,
        "headings_skipped_near_vertical": int(np.count_nonzero(~well_defined)),
        "xy_path_length_m": length,
        "xy_endpoint_displacement_m": displacement,
        "xy_endpoint_displacement_ratio": displacement / length if length else None,
    }


def inspect_coordinates(manifest_path):
    fps, segments = load_verified_segments(manifest_path)
    records = []
    comparisons = {}
    for segment, world in segments:
        metadata = {
            "segment_id": segment.segment_id, "class_name": segment.class_name,
            "source_file": segment.source_file, "start_frame": segment.start_frame,
            "end_frame": segment.end_frame, "frames": segment.num_frames,
        }
        try:
            local, frame = world_to_local(world)
            checks = coordinate_checks(world, local, frame)
        except ValueError as error:
            records.append({**metadata, "passed": False, "failure": str(error)})
            continue
        records.append({**metadata, "initial_frame": asdict(frame), **checks})
        comparisons[segment.segment_id] = world, local

    assessed = [row for row in records if "errors" in row]
    representatives = {}
    for label in CLASS_IDS:
        candidates = [row for row in assessed if row["class_name"] == label and row["passed"]]
        if not candidates:
            continue
        if label == "run" and (moving := [
            row for row in candidates if row["xy_endpoint_displacement_ratio"] is not None
        ]):
            chosen = min(moving, key=lambda row: row["xy_endpoint_displacement_ratio"])
        else:
            chosen = max(candidates, key=lambda row: row["frames"])
        representatives[label] = chosen["segment_id"]

    worst = (
        {name: max(row["errors"][name] for row in assessed) for name in assessed[0]["errors"]}
        if assessed else {}
    )
    report = {
        "dataset_version": DATASET_VERSION, "fps": fps,
        "segments": len(records), "frames": sum(row["frames"] for row in records),
        "passed": sum(row["passed"] for row in records), "failed": sum(not row["passed"] for row in records),
        "tolerance": VERIFICATION_TOLERANCE, "heading_projection_tolerance": HEADING_TOLERANCE,
        "maximum_errors": worst, "representative_segments": representatives, "per_segment": records,
    }
    return report, comparisons


def plot_trajectories(path, report, comparisons):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["representative_segments"]
    if not rows:
        return
    records = {row["segment_id"]: row for row in report["per_segment"]}
    figure, axes = plt.subplots(len(rows), 2, figsize=(10, 3.25 * len(rows)), squeeze=False, layout="constrained")
    for (label, segment_id), panels in zip(rows.items(), axes):
        world, local = comparisons[segment_id]
        row = records[segment_id]
        yaw = row["initial_frame"]["initial_yaw"]
        span = max(*(np.ptp(samples[:, ROOT_XY], axis=0).max() for samples in (world, local)), 0.15) * 1.3
        for axis, motion, name, color, heading in zip(
            panels, (world, local), ("Global", "Lokal"), ("#285f9b", "#157e70"), (yaw, 0),
        ):
            xy = motion[:, ROOT_XY]
            center = (xy.min(axis=0) + xy.max(axis=0)) / 2
            axis.plot(*xy.T, color=color, lw=1.75)
            axis.scatter(*xy[0], color="#37904d", s=38, label="Awal", zorder=3)
            axis.scatter(*xy[-1], color="#b44334", marker="s", s=37, label="Akhir", zorder=3)
            axis.quiver(*xy[0], np.cos(heading) * span * 0.09, np.sin(heading) * span * 0.09,
                        angles="xy", scale_units="xy", scale=1, color="#343742", width=0.006, zorder=4)
            axis.set(
                xlim=(center[0] - span / 2, center[0] + span / 2),
                ylim=(center[1] - span / 2, center[1] + span / 2),
                aspect="equal", xlabel="X (m)", ylabel="Y (m)",
                title=f"{label.title()} · {name}\n{row['source_file']} [{row['start_frame']}, {row['end_frame']})",
            )
            axis.grid(alpha=0.22)
    axes[0, 0].legend(loc="upper right")
    figure.suptitle("Lintasan root XY global dan lokal")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Check yaw-only canonicalization on every verified v0.1 segment.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--playback", metavar="SEGMENT_ID", help="Play the original and local clip in one viewer")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    try:
        if not np.isfinite(args.speed) or args.speed <= 0:
            raise ValueError("Speed must be positive and finite")
        report, comparisons = inspect_coordinates(args.manifest)
        report_path = args.output_dir / "coordinate_report.json"
        write_json_atomic(report_path, report)
        plot_path = args.output_dir / "xy_trajectories.png"
        plot_trajectories(plot_path, report, comparisons)
        print(f"Passed {report['passed']}/{report['segments']} segments ({report['frames']:,} frames).")
        for metric, value in report["maximum_errors"].items():
            print(f"{metric}: {value:.3e}")
        for label, segment_id in report["representative_segments"].items():
            print(f"{label}: {segment_id}")
        print(f"Report: {report_path}")
        if report["representative_segments"]:
            print(f"Plots: {plot_path}")
        if report["failed"]:
            parser.exit(1, "Coordinate verification found failed segments. See the report.\n")
        if args.playback:
            if args.playback not in comparisons:
                raise ValueError(f"Unknown segment ID: {args.playback}")
            play_sequence(
                comparisons[args.playback],
                [f"World (original) | {args.playback}", f"Local (yaw-aligned) | {args.playback}"],
                report["fps"], args.speed,
            )
    except (OSError, TypeError, ValueError, KeyError, mujoco.FatalError) as error:
        parser.exit(1, f"Coordinate inspection failed: {error}\n")


if __name__ == "__main__":
    main()
