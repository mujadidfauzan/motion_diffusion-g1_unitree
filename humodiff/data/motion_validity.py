"""Numerical and kinematic screening for generated motion."""

import numpy as np
from scipy.spatial.transform import Rotation

from humodiff.data.decoding import DecodeResult, MIN_QUATERNION_NORM, nonfinite_counts
from humodiff.data.representation import JOINT_ANGLES, NUM_FEATURES, ROOT_QUATERNION
from humodiff.data.verification import JOINT_LIMIT_TOLERANCE, QUATERNION_TOLERANCE, assess_motion, distribution
from humodiff.simulation.joint_mapping import JointMapping


def _quaternion_report(motion: np.ndarray | None) -> dict | None:
    if motion is None:
        return None
    quaternion = motion[:, ROOT_QUATERNION]
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(quaternion, axis=-1)
    finite = np.isfinite(norms)
    usable = finite & (norms >= MIN_QUATERNION_NORM)
    pairs = usable[:-1] & usable[1:]
    left = quaternion[:-1][pairs] / norms[:-1][pairs][:, None]
    right = quaternion[1:][pairs] / norms[1:][pairs][:, None]
    return {
        "norm": distribution(norms[finite]),
        "nonfinite_norm_frames": int((~finite).sum()),
        "near_zero_norm_frames": int((finite & ~usable).sum()),
        "sign_discontinuities": int((np.einsum("ij,ij->i", left, right) < 0).sum()),
    }


def _joint_limit_magnitude(joints: np.ndarray, mapping: JointMapping) -> dict:
    ranges = mapping.model.jnt_range[mapping.joint_ids]
    limited = mapping.model.jnt_limited[mapping.joint_ids].astype(bool)
    excess = np.maximum(ranges[:, 0] - joints, joints - ranges[:, 1])
    mask = limited & (excess > JOINT_LIMIT_TOLERANCE)
    violations = excess[mask]
    return {
        "max_excess_rad": float(violations.max(initial=0)),
        "mean_excess_rad": float((violations / len(violations)).sum()) if violations.size else 0.0,
    }


def _report_kinematics(motion: np.ndarray, corrected: bool, fps: int, mapping: JointMapping) -> tuple:
    stats, issues, warnings = assess_motion(motion, fps, mapping)
    joint_issues = [issue for issue in issues if issue["code"] == "joint_limit_violation"]
    errors = [issue for issue in issues if issue["code"] != "joint_limit_violation"]
    stats["joint_limits"].update(_joint_limit_magnitude(motion[:, JOINT_ANGLES], mapping))
    stats["joint_ranges_rad"] = {
        name: {"min": float(values.min()), "max": float(values.max())}
        for name, values in zip(mapping.joint_names, motion[:, JOINT_ANGLES].T, strict=True)
    }

    root = motion[:, :3]
    stats["root_xyz_m"] = {axis: distribution(column) for axis, column in zip("xyz", root.T, strict=True)}
    stats["root_height_range_m"] = [float(root[:, 2].min()), float(root[:, 2].max())]
    delta = root[-1, :2] - root[0, :2]
    displacement = np.hypot(*delta)
    stats["root_xy_displacement_m"] = float(displacement) if np.isfinite(displacement) else None
    stats["root_xy_delta_m"] = delta.tolist() if np.isfinite(delta).all() else None
    velocity = np.diff(root, axis=0) * fps
    speed = np.hypot(np.hypot(velocity[:, 0], velocity[:, 1]), velocity[:, 2])
    stats["root_linear_speed_m_s"] = distribution(speed) if np.isfinite(speed).all() else None
    stats["root_xyz_velocity_m_s"] = {
        axis: distribution(column) if np.isfinite(column).all() else None
        for axis, column in zip("xyz", velocity.T, strict=True)
    }
    if stats["root_xy_displacement_m"] is None or stats["root_linear_speed_m_s"] is None:
        errors.append({"code": "nonfinite_root_kinematics"})
    if corrected and len(motion) > 1:
        rotation = Rotation.from_quat(motion[:, ROOT_QUATERNION])
        angular_speed = (rotation[:-1].inv() * rotation[1:]).magnitude() * fps
        if np.isfinite(angular_speed).all():
            stats["root_angular_speed_rad_s"] = distribution(angular_speed)
        else:
            stats["root_angular_speed_rad_s"] = None
            errors.append({"code": "nonfinite_root_angular_velocity"})
    else:
        stats["root_angular_speed_rad_s"] = distribution([]) if corrected else None

    stats["max_joint_angular_velocity_rad_s"] = stats.get("joint_velocity_rad_s", {}).get("max")
    stats["max_joint_angular_acceleration_rad_s2"] = stats.get("joint_acceleration_rad_s2", {}).get("max")
    return stats, errors, joint_issues + warnings


def _finite_json(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {name: _finite_json(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    return value


def motion_validity_report(
    normalized: np.ndarray | None, result: DecodeResult, *, horizon: int,
    fps: int, mapping: JointMapping, elapsed_seconds: float,
) -> dict:
    """Report invalid samples as failures and keep joint limit warnings visible."""
    if type(fps) is not int or fps < 1:
        raise ValueError("fps must be a positive integer")
    raw, decoded = result.denormalized_raw, result.decoded_motion
    reference = decoded if decoded is not None else raw
    errors = list(result.errors)
    warnings, stats = [], {}
    with np.errstate(over="ignore", invalid="ignore"):
        if reference is not None and np.isfinite(reference).all():
            stats, extra_errors, warnings = _report_kinematics(reference, decoded is not None, fps, mapping)
            seen_codes = {error["code"] for error in errors}
            errors.extend(error for error in extra_errors if error["code"] not in seen_codes)
        before, after = _quaternion_report(raw), _quaternion_report(decoded)

    if decoded is None and not errors:
        errors.append({"code": "missing_decoded_motion"})
    return _finite_json({
        "status": "numerical_failure" if errors else "decoded",
        "decoding_succeeded": decoded is not None,
        "playback_allowed": decoded is not None and not errors,
        "failed_stage": (
            "sampling" if normalized is None else
            "decoding" if result.errors else
            "screening" if errors else None
        ),
        "expected_shape": [horizon, NUM_FEATURES],
        "shape": list(normalized.shape) if normalized is not None else None,
        "frame_count": int(normalized.shape[0]) if normalized is not None and normalized.ndim else None,
        "fps": fps, "sampling_elapsed_seconds": elapsed_seconds,
        "nonfinite_counts": {
            "normalized": nonfinite_counts(normalized) if normalized is not None and normalized.dtype.kind in "iuf" else None,
            "denormalized_raw": nonfinite_counts(raw) if raw is not None else None,
            "decoded": nonfinite_counts(decoded) if decoded is not None else None,
        },
        "quaternion_before": before, "quaternion_after": after,
        "kinematics": stats, "numerical_errors": errors, "kinematic_warnings": warnings,
    })


def validate_playback_motion(motion: np.ndarray, horizon: int) -> None:
    """Reject malformed poses even when a stored report permits playback."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Playback horizon must be a positive integer")
    if motion.shape != (horizon, NUM_FEATURES) or motion.dtype.kind != "f" or not np.isfinite(motion).all():
        raise ValueError("Decoded playback motion must have the expected shape and finite float values")
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(motion[:, ROOT_QUATERNION], axis=-1)
    if not np.isfinite(norms).all() or np.any(np.abs(norms - 1.0) > QUATERNION_TOLERANCE):
        raise ValueError("Decoded playback motion contains invalid quaternion norms")
