import numpy as np
import pytest

from humodiff.evaluation.baseline_evaluation import pairwise_summary, summarize
from humodiff.evaluation.common import stage_output
from humodiff.evaluation.visualization import baseline_plot


def test_aggregate_rates_use_total_values_and_expose_failures():
    rows = [
        {"generated": True, "decoded": True, "playable": True, "numerical_failure": False,
         "with_kinematic_warnings": True, "frames_screened": 4, "violating_frames": 1,
         "joint_values_screened": 116, "violating_joint_values": 29, "normalized_rms": 2.0},
        {"generated": True, "decoded": True, "playable": True, "numerical_failure": False,
         "with_kinematic_warnings": True, "frames_screened": 2, "violating_frames": 2,
         "joint_values_screened": 58, "violating_joint_values": 58, "normalized_rms": 4.0},
        {"generated": False, "decoded": False, "playable": False, "numerical_failure": True,
         "with_kinematic_warnings": False, "frames_screened": None, "violating_frames": None,
         "joint_values_screened": None, "violating_joint_values": None, "normalized_rms": None},
    ]
    from humodiff.evaluation.baseline_evaluation import METRICS
    for row in rows:
        for metric in METRICS:
            row.setdefault(metric, None)
    report = summarize(rows)
    assert report["requested"] == 3 and report["decoded"] == 2
    assert report["numerical_failure_rate"] == pytest.approx(1 / 3)
    assert report["joint_limit_violation_rate"] == pytest.approx(87 / 174)
    assert report["violating_frame_percent"] == pytest.approx(50)
    assert report["metrics"]["normalized_rms"]["mean"] == 3


def test_pairwise_normalized_distance_uses_only_unique_pairs():
    shape = (5, 36)
    values = [np.zeros(shape), np.ones(shape), np.full(shape, 3)]
    report = pairwise_summary(values)
    assert report["count"] == 3
    assert report["mean"] == pytest.approx(2.0)
    assert report["min"] == pytest.approx(1.0)
    assert pairwise_summary(values[:1])["count"] == 0


def test_stage_is_atomic_and_protects_existing_outputs(tmp_path):
    with pytest.raises(RuntimeError):
        with stage_output(tmp_path, "baseline") as stage:
            (stage / "partial").write_text("partial")
            raise RuntimeError("interrupted")
    assert not (tmp_path / "baseline").exists()
    with stage_output(tmp_path, "baseline") as stage:
        (stage / "report").write_text("complete")
    with pytest.raises(FileExistsError):
        with stage_output(tmp_path, "baseline"):
            pytest.fail("Existing stage was reopened")
    assert (tmp_path / "baseline" / "report").read_text() == "complete"


def test_headless_baseline_plot(tmp_path):
    path = tmp_path / "headless.png"
    fields = ("normalized_rms", "root_xy_displacement_m", "joint_velocity_max_rad_s",
              "joint_acceleration_max_rad_s2", "raw_quaternion_norm_mean", "root_linear_speed_max_m_s")
    rows = [{"source": source, **dict.fromkeys(fields, i + 1)}
            for i, source in enumerate(("train", "validation", "generated"))]
    baseline_plot(path, rows)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
