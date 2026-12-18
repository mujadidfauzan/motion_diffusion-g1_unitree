from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from humodiff.data.decoding import decode_motion
from humodiff.data.motion_validity import motion_validity_report, validate_playback_motion
from humodiff.data.normalization import NormalizationStats


def mapping():
    return SimpleNamespace(
        model=SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (29, 1)), jnt_limited=np.ones(29, dtype=bool)),
        joint_ids=np.arange(29), joint_names=[f"joint_{i}" for i in range(29)],
    )


def report_motion(raw, fps=30):
    norm = NormalizationStats(np.zeros(36), np.ones(36), 1e-8, 120)
    return motion_validity_report(raw, decode_motion(raw, norm, horizon=3), horizon=3,
                                  fps=fps, mapping=mapping(), elapsed_seconds=0.5)


def test_valid_trajectory_reports_physical_units_and_fps():
    raw = np.zeros((3, 36))
    raw[:, 0] = [0, 0.01, 0.02]
    raw[:, 2] = 0.8
    raw[:, 3:7] = Rotation.from_euler("z", [0, 0.1, 0.2]).as_quat() * [[1], [-2], [1]]
    raw[:, 7] = [0, 0.02, 0.03]
    report = report_motion(raw)
    assert report["playback_allowed"] and report["status"] == "decoded"
    assert report["shape"] == [3, 36] and report["frame_count"] == 3
    assert report["numerical_errors"] == [] and report["kinematic_warnings"] == []
    assert report["quaternion_before"]["sign_discontinuities"] == 2
    assert report["quaternion_before"]["norm"]["max"] == pytest.approx(2)
    assert report["quaternion_after"]["sign_discontinuities"] == 0
    assert report["quaternion_after"]["norm"]["min"] == pytest.approx(1)
    kinematics = report["kinematics"]
    assert kinematics["root_height_range_m"] == pytest.approx([0.8, 0.8])
    assert kinematics["root_xy_displacement_m"] == pytest.approx(0.02)
    assert kinematics["root_linear_speed_m_s"]["max"] == pytest.approx(0.3)
    assert kinematics["root_angular_speed_rad_s"]["max"] == pytest.approx(3.0)
    assert kinematics["max_joint_angular_velocity_rad_s"] == pytest.approx(0.6)
    assert kinematics["max_joint_angular_acceleration_rad_s2"] == pytest.approx(9.0)
    faster = report_motion(raw, fps=60)["kinematics"]
    assert faster["root_angular_speed_rad_s"]["max"] == pytest.approx(6.0)
    assert faster["max_joint_angular_acceleration_rad_s2"] == pytest.approx(36.0)


def test_joint_limits_and_derivative_outliers_are_reported_as_warnings():
    raw = np.zeros((3, 36))
    raw[:, 6] = 1
    raw[:, 7] = [0, 1.2, -1.1]
    report = report_motion(raw)
    assert report["playback_allowed"] and report["numerical_errors"] == []
    limits = report["kinematics"]["joint_limits"]
    assert limits["violating_frames"] == limits["violating_joint_values"] == 2
    assert limits["max_excess_rad"] == pytest.approx(0.2)
    assert limits["mean_excess_rad"] == pytest.approx(0.15)
    warnings = report["kinematic_warnings"]
    assert any(warning["code"] == "joint_limit_violation" for warning in warnings)
    metrics = {warning["metric"] for warning in warnings if warning["code"] == "derivative_outlier"}
    assert {"joint_velocity_rad_s", "joint_acceleration_rad_s2"} <= metrics


def test_invalid_quaternion_and_nonfinite_motion_block_playback():
    raw = np.zeros((3, 36))
    raw[1:, 6] = 1
    report = report_motion(raw)
    assert not report["playback_allowed"]
    assert report["status"] == "numerical_failure" and report["failed_stage"] == "decoding"
    assert report["quaternion_before"]["near_zero_norm_frames"] == 1
    with pytest.raises(ValueError, match="quaternion"):
        validate_playback_motion(raw, 3)

    raw[1, 0] = np.nan
    raw[2, 0] = np.inf
    report = report_motion(raw)
    assert report["nonfinite_counts"]["normalized"] == {"nan": 1, "inf": 1}
    assert not report["playback_allowed"] and report["numerical_errors"][0]["code"] == "nonfinite_normalized_motion"
    with pytest.raises(ValueError, match="finite"):
        validate_playback_motion(raw, 3)
