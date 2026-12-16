import hashlib
import io
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from humodiff.data.annotation import (
    CLASS_IDS,
    SOURCE_CATEGORIES,
    AnnotationStore,
    MotionSegment,
    interval_length,
    lock_annotation_directory,
    read_json,
    write_json_atomic,
)
from humodiff.data.coordinates import local_to_world
from humodiff.data.normalization import denormalize
from humodiff.data.representation import JOINT_ANGLES, ROOT_QUATERNION, ROOT_Z
from humodiff.data.loader import ROOT, list_motions, load_config, load_motion, parse_filename
from humodiff.simulation.robot import MODEL_PATH

DATASET_VERSION = "v0.1"
DEFAULT_ANNOTATIONS = ROOT / "data/annotations/motion_segments.json"
DEFAULT_MANIFEST = ROOT / "data/manifests/dataset_v0.1.json"
DEFAULT_REPORT_DIR = ROOT / "results/dataset/v0.1"
HORIZONS = (60, 90, 120, 240)
STRIDES = (5, 10, 15, 30)
RECONSTRUCTION_TOLERANCE = 1e-5
QUATERNION_TOLERANCE = 1e-3
JOINT_LIMIT_TOLERANCE = 1e-4
SCREENING_THRESHOLDS = {
    "joint_velocity_rad_s": 15.0,
    "joint_acceleration_rad_s2": 300.0,
    "root_horizontal_velocity_m_s": 5.0,
    "root_vertical_velocity_m_s": 3.0,
}


def load_source(path):
    raw = path.read_bytes()
    try:
        motion = load_motion(io.BytesIO(raw))
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error
    return motion, hashlib.sha256(raw).hexdigest()


def load_verified_segments(manifest_path=DEFAULT_MANIFEST):
    """Read the frozen v0.1 clips, checking each original CSV against its digest."""
    dataset = load_config()
    manifest = read_json(manifest_path, None)
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected a dataset manifest at {manifest_path}")
    if manifest.get("dataset_version") != DATASET_VERSION or manifest.get("schema_version") != 1:
        raise ValueError(f"Expected the Dataset {DATASET_VERSION} manifest format")
    if manifest["verification"]["structural_status"] != "passed":
        raise ValueError("Dataset manifest must have passed structural verification")
    for key in ("fps", "num_features", "quaternion_order"):
        if manifest.get(key) != dataset[key]:
            raise ValueError(f"Manifest {key} does not match the dataset configuration")
    if manifest.get("dataset_revision") != dataset["revision"]:
        raise ValueError("Manifest revision does not match the dataset configuration")
    if manifest.get("class_mapping") != CLASS_IDS:
        raise ValueError("Manifest class mapping does not match the annotation backend")

    paths = {path.name: path for path in list_motions()}

    @lru_cache(maxsize=None)
    def source_motion(name):
        if name not in paths or name not in manifest["sources"]:
            raise ValueError(f"Source CSV missing from the dataset or manifest: {name}")
        motion, checksum = load_source(paths[name])
        source = manifest["sources"][name]
        if checksum != source["sha256"] or len(motion) != source["frames"]:
            raise ValueError(f"Source CSV does not match the verified snapshot: {name}")
        return motion

    segments = []
    for record in manifest["segments"]:
        segment = MotionSegment(**record)
        if segment.class_name not in CLASS_IDS or segment.class_id != CLASS_IDS[segment.class_name]:
            raise ValueError(f"Invalid class for segment {segment.segment_id}")
        motion = source_motion(segment.source_file)
        length = interval_length(segment.start_frame, segment.end_frame, len(motion))
        if length != segment.num_frames:
            raise ValueError(f"Inconsistent frame count for segment {segment.segment_id}")
        segments.append((segment, motion[segment.start_frame:segment.end_frame]))
    if not segments:
        raise ValueError("Manifest contains no segments")
    return manifest["fps"], segments


def check_reconstruction(tensor, provenance, stats, segments, motions):
    local_windows = denormalize(tensor, stats)
    errors = {"root_position_m": 0.0, "root_orientation_rad": 0.0, "joint_angles_rad": 0.0}
    for local, record in zip(local_windows, provenance, strict=True):
        world = local_to_world(local, record.root_frame)
        segment = segments[record.segment_id]
        source = motions[record.segment_id][
            record.start_frame - segment.start_frame : record.end_frame - segment.start_frame
        ]
        position_error = np.linalg.norm(world[:, :ROOT_Z.stop] - source[:, :ROOT_Z.stop], axis=1)
        source_rotation = Rotation.from_quat(source[:, ROOT_QUATERNION])
        output_rotation = Rotation.from_quat(world[:, ROOT_QUATERNION])
        orientation_error = (source_rotation.inv() * output_rotation).magnitude()
        joint_error = np.abs(world[:, JOINT_ANGLES] - source[:, JOINT_ANGLES])
        for name, values in zip(errors, (position_error, orientation_error, joint_error)):
            peak = float(values.max())
            if not np.isfinite(peak) or peak > RECONSTRUCTION_TOLERANCE:
                raise ValueError(f"Reconstruction of {record.segment_id} [{record.start_frame}, "
                                 f"{record.end_frame}) exceeded tolerance for {name}: {peak}")
            errors[name] = max(errors[name], peak)
    return errors


def candidate_windows(length, horizon, stride):
    return max(0, 1 + (length - horizon) // stride)


def window_counts(lengths):
    return {
        str(horizon): {
            str(stride): sum(candidate_windows(length, horizon, stride) for length in lengths)
            for stride in STRIDES
        }
        for horizon in HORIZONS
    }


def motion_derivatives(motion, fps):
    joint_velocity = np.diff(motion[:, 7:], axis=0) * fps
    root_velocity = np.diff(motion[:, :3], axis=0) * fps
    return {
        "joint_velocity_rad_s": joint_velocity,
        "joint_acceleration_rad_s2": np.diff(joint_velocity, axis=0) * fps,
        "root_horizontal_velocity_m_s": np.hypot(root_velocity[:, 0], root_velocity[:, 1]),
        "root_vertical_velocity_m_s": root_velocity[:, 2],
    }


def distribution(values):
    values = np.asarray(values)
    if not values.size:
        return dict(count=0, min=None, max=None, mean=None, median=None, p95=None)
    return dict(
        count=int(values.size),
        min=float(values.min()),
        max=float(values.max()),
        mean=float((values / values.size).sum()),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def assess_motion(motion, fps, mapping, start_frame=0):
    errors, warnings, stats = [], [], {}
    if motion.ndim != 2 or motion.shape[1] != 36 or len(motion) == 0:
        errors.append({"code": "invalid_shape", "shape": list(motion.shape), "expected": "(N, 36), N > 0"})
        return stats, errors, warnings
    nonfinite = int(np.count_nonzero(~np.isfinite(motion)))
    if nonfinite:
        errors.append({"code": "non_finite_motion", "value_count": nonfinite})
        return stats, errors, warnings

    quaternion = motion[:, 3:7]
    with np.errstate(over="ignore", invalid="ignore"):
        norm_error = np.abs(np.linalg.norm(quaternion, axis=1) - 1)
    invalid = norm_error > QUATERNION_TOLERANCE
    sign_flips = np.zeros(len(motion) - 1, dtype=bool)
    valid_pairs = ~(invalid[:-1] | invalid[1:])
    sign_flips[valid_pairs] = np.einsum(
        "ij,ij->i", quaternion[:-1][valid_pairs], quaternion[1:][valid_pairs]
    ) < 0
    stats["quaternion"] = {
        "max_norm_error": float(norm_error.max()) if np.isfinite(norm_error).all() else None,
        "invalid_norm_frames": int(invalid.sum()),
        "sign_discontinuities": int(sign_flips.sum()),
    }
    if invalid.any():
        errors.append({
            "code": "invalid_quaternion_norm",
            "frames": (np.flatnonzero(invalid) + start_frame).tolist(),
        })
    if sign_flips.any():
        warnings.append({
            "code": "quaternion_sign_discontinuity",
            "frames": (np.flatnonzero(sign_flips) + start_frame + 1).tolist(),
        })

    joint_ranges = mapping.model.jnt_range[mapping.joint_ids]
    limited = mapping.model.jnt_limited[mapping.joint_ids].astype(bool)
    joints = motion[:, 7:]
    violations = (
        (joints < joint_ranges[:, 0] - JOINT_LIMIT_TOLERANCE)
        | (joints > joint_ranges[:, 1] + JOINT_LIMIT_TOLERANCE)
    ) & limited
    stats["joint_limits"] = {
        "violating_frames": int(violations.any(axis=1).sum()),
        "violating_joint_values": int(violations.sum()),
    }
    if violations.any():
        errors.append({
            "code": "joint_limit_violation",
            "frames": (np.flatnonzero(violations.any(axis=1)) + start_frame).tolist(),
            "joint_counts": {
                name: int(count)
                for name, count in zip(mapping.joint_names, violations.sum(axis=0)) if count
            },
        })

    with np.errstate(over="ignore", invalid="ignore"):
        derivatives = motion_derivatives(motion, fps)
    for name, values in derivatives.items():
        if not np.isfinite(values).all():
            errors.append({"code": "non_finite_derivative", "metric": name})
            continue
        magnitude = np.abs(values)
        stats[name] = distribution(magnitude)
        if name == "root_vertical_velocity_m_s":
            stats[name]["signed_min"] = float(values.min()) if values.size else None
            stats[name]["signed_max"] = float(values.max()) if values.size else None
        if values.ndim == 2:
            stats[name]["by_joint"] = {
                joint: distribution(column) for joint, column in zip(mapping.joint_names, magnitude.T)
            }
        threshold = SCREENING_THRESHOLDS[name]
        above = magnitude > threshold
        if above.any():
            peak = np.unravel_index(int(magnitude.argmax()), magnitude.shape)
            offset = 2 if name == "joint_acceleration_rad_s2" else 1
            warning = {
                "code": "derivative_outlier", "metric": name, "threshold": threshold,
                "sample_count": int(above.sum()), "peak": float(magnitude[peak]),
                "peak_source_frame": start_frame + int(peak[0]) + offset,
            }
            if values.ndim == 2:
                warning["peak_joint"] = mapping.joint_names[peak[1]]
            warnings.append(warning)
    return stats, errors, warnings


def summarize_segments(segments, fps):
    lengths = [segment.num_frames for segment in segments]
    return {
        "segments": len(lengths), "frames": sum(lengths), "duration_seconds": sum(lengths) / fps,
        "segment_duration_seconds": distribution(np.asarray(lengths) / fps),
        "candidate_windows": window_counts(lengths),
    }


def dataset_statistics(segments, sources, exclusions, fps):
    total = summarize_segments(segments, fps)
    by_class, by_source = {}, {}
    for label in CLASS_IDS:
        matching = [s for s in segments if s.class_name == label]
        files = sorted({s.source_file for s in matching})
        takes = {(meta["category"], meta["motion_id"]) for meta in map(parse_filename, files)}
        summary = summarize_segments(matching, fps)
        by_class[label] = {
            **summary, "class_id": CLASS_IDS[label], "source_files": files,
            "subjects": sorted({s.subject for s in matching}),
            "takes": [f"{category}{number}" for category, number in sorted(takes)],
            "frame_share": summary["frames"] / total["frames"],
            "segment_share": summary["segments"] / total["segments"],
        }
    for name, source in sources.items():
        matching = [s for s in segments if s.source_file == name]
        summary = summarize_segments(matching, fps)
        excluded = sum(end - start for start, end in exclusions.get(name, []))
        by_source[name] = {
            **summary, **parse_filename(name), "source_frames": source["frames"],
            "annotated_fraction": summary["frames"] / source["frames"],
            "excluded_frames": excluded,
            "unlabeled_frames": source["frames"] - summary["frames"] - excluded,
            "segments_by_class": {label: sum(s.class_name == label for s in matching) for label in CLASS_IDS},
        }
    raw_frames = sum(source["frames"] for source in sources.values())
    class_frames = [summary["frames"] for summary in by_class.values()]
    return {
        "total": {
            **total, "reviewed_sources": len(sources),
            "annotated_sources": len({s.source_file for s in segments}),
            "reviewed_source_frames": raw_frames, "annotated_fraction": total["frames"] / raw_frames,
        },
        "by_class": by_class, "by_source": by_source,
        "class_frame_ratio_max_to_min": max(class_frames) / min(class_frames) if all(class_frames) else None,
    }


def verify_dataset(annotation_path, status_path, source_paths, config, mapping):
    fps = config["fps"]
    report = {
        "dataset_version": DATASET_VERSION, "dataset_revision": config["revision"], "fps": fps,
        "errors": [], "warnings": [], "segments": [],
        "verification_policy": {
            "quaternion_norm_tolerance": QUATERNION_TOLERANCE,
            "joint_limit_tolerance_rad": JOINT_LIMIT_TOLERANCE,
            "derivative_screening_thresholds": SCREENING_THRESHOLDS,
            "derivative_indexing": "First and second finite differences inside each segment. "
                                   "A derivative is indexed by the rightmost source frame used.",
            "derivative_statistics": "Magnitudes, with signed extrema also recorded for vertical root velocity.",
            "horizons_frames": list(HORIZONS), "strides_frames": list(STRIDES),
            "model_path": str(MODEL_PATH.relative_to(ROOT)),
            "model_joint_limits_rad": {
                name: mapping.model.jnt_range[joint].tolist() if mapping.model.jnt_limited[joint] else None
                for name, joint in zip(mapping.joint_names, mapping.joint_ids)
            },
        },
    }
    motions, sources = {}, {}

    def frame_count(name):
        if name not in motions:
            motions[name], checksum = load_source(source_paths[name])
            sources[name] = {"sha256": checksum, "frames": len(motions[name])}
        return len(motions[name])

    try:
        # Studio uses the same directory lock for saves. Read the annotation hash
        # and validate that exact snapshot while it is stable.
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Annotation file is missing: {annotation_path}")
        with lock_annotation_directory(annotation_path.parent):
            annotation_bytes = annotation_path.read_bytes()
            progress = json.loads(status_path.read_bytes())
            reviewed = progress.get("reviewed_files") if isinstance(progress, dict) else None
            if not isinstance(reviewed, list) or not reviewed or any(type(name) is not str for name in reviewed):
                raise ValueError("reviewed_files must be a non-empty list of source CSV filenames")
            if len(set(reviewed)) != len(reviewed):
                raise ValueError("reviewed_files contains duplicate filenames")
            reviewed = sorted(reviewed)
            report["reviewed_files"] = reviewed
            for name in reviewed:
                if name not in source_paths:
                    raise ValueError(f"Reviewed source CSV is missing: {name}")
                if parse_filename(name)["category"] not in SOURCE_CATEGORIES:
                    raise ValueError(f"Unsupported reviewed source category: {name}")
                frame_count(name)
            store = AnnotationStore(annotation_path, fps, frame_count)
            if not store.segments:
                raise ValueError("No annotated segments found")
            unreviewed = sorted({segment.source_file for segment in store.segments} - set(reviewed))
            if unreviewed:
                raise ValueError("Annotated source CSVs without review status: " + ", ".join(unreviewed))
            intervals = progress.get("excluded_intervals", {})
            if not isinstance(intervals, dict):
                raise ValueError("Excluded intervals must be grouped by source CSV")
            exclusions = {name: intervals[name] for name in reviewed if name in intervals}
            store.validate_exclusions({"excluded_intervals": exclusions}, store.segments)
            if annotation_path.read_bytes() != annotation_bytes:
                raise ValueError("Annotation file changed during verification. Run the verifier again.")
    except (OSError, ValueError, OverflowError) as error:
        report.update(status="failed", structural_status="failed")
        report["errors"].append({"code": "invalid_annotations_or_sources", "message": str(error)})
        return report, None

    annotation_hash = hashlib.sha256(annotation_bytes).hexdigest()
    segments = sorted(store.segments, key=lambda s: (s.source_file, s.start_frame))
    report.update(
        structural_status="passed", annotation_sha256=annotation_hash,
        sources=sources, class_mapping=CLASS_IDS,
        statistics=dataset_statistics(segments, sources, exclusions, fps),
    )
    for segment in segments:
        motion = motions[segment.source_file][segment.start_frame:segment.end_frame]
        stats, errors, warnings = assess_motion(motion, fps, mapping, segment.start_frame)
        context = {"segment_id": segment.segment_id, "source_file": segment.source_file}
        report["errors"].extend({**context, **issue} for issue in errors)
        report["warnings"].extend({**context, **issue} for issue in warnings)
        report["segments"].append({
            **asdict(segment), "candidate_windows": window_counts([segment.num_frames]),
            "motion_quality": stats,
            "status": "failed" if errors else "passed_with_warnings" if warnings else "passed",
        })

    report["status"] = "failed" if report["errors"] else "passed_with_warnings" if report["warnings"] else "passed"
    if report["errors"]:
        return report, None
    manifest = {
        "schema_version": 1, "dataset_version": DATASET_VERSION,
        "dataset_name": config["name"], "dataset_revision": config["revision"],
        "fps": fps, "num_features": config["num_features"], "quaternion_order": config["quaternion_order"],
        "annotation_sha256": annotation_hash, "class_mapping": CLASS_IDS, "reviewed_files": reviewed,
        "sources": sources, "excluded_intervals": exclusions,
        "segments": [asdict(segment) for segment in segments],
        "verification": {
            "structural_status": "passed", "status": report["status"],
            "warning_count": len(report["warnings"]),
        },
    }
    return report, manifest


def write_versioned_manifest(path, manifest):
    with lock_annotation_directory(path.parent):
        if path.exists():
            if read_json(path, None) != manifest:
                raise ValueError(f"{path} already contains a different snapshot. Choose a new manifest path.")
            return False
        write_json_atomic(path, manifest)
        return True
