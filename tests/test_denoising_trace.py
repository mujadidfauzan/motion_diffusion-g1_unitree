from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from humodiff.data.normalization import NormalizationStats
from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.evaluation.denoising_trace import TracingScheduler, trace_sample
from humodiff.evaluation.visualization import feature_axes, trace_plots


class SmallDenoiser(nn.Module):
    config = SimpleNamespace(horizon=3, motion_dim=4, num_timesteps=6, class_names=("walk", "jump", "run"))

    def forward(self, x, t, class_id):
        return x * 0.2 + class_id[:, None, None] * 0.1


def test_trace_keeps_original_sampling_order_snapshots_and_rng():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=6))
    before = torch.get_rng_state()
    bundle = SimpleNamespace(model=SmallDenoiser(), scheduler=scheduler)
    result = trace_sample(bundle, "jump", 42, [6, 4, 1, 0], torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), before)
    assert [row["t"] for row in result.rows] == list(range(6, -1, -1))
    assert {key for key in result.snapshots if key.startswith("x_t_")} == {"x_t_6", "x_t_4", "x_t_1", "x_t_0"}
    assert {key for key in result.snapshots if key.startswith("x0_hat_")} == {"x0_hat_6", "x0_hat_4", "x0_hat_1"}
    assert [row["start"] for row in result.intervals] == [6, 4, 1]
    assert result.rows[0]["x0_hat_finite"] == 12
    assert "epsilon_rms" not in result.rows[-1]


def test_trace_rejects_missing_endpoint_and_invalid_steps():
    cfg = DiffusionConfig(num_timesteps=6)
    for invalid in ([6, 1], [0, 4], [6, 0, 7]):
        with pytest.raises(ValueError, match="timesteps"):
            TracingScheduler(cfg, invalid)


def test_features_follow_configured_joint_order_and_units():
    from humodiff.data.representation import load_representation_config
    config = load_representation_config()
    config["joint_names"] = list(reversed(config["joint_names"]))
    chosen = {label: (index, unit) for label, index, unit in feature_axes(config)}
    joint_start = config["feature_groups"]["joint_angles"]["columns"][0]
    assert len(chosen) == 8
    assert chosen["Left knee"] == (joint_start + config["joint_names"].index("left_knee_joint"), "rad")
    assert chosen["Root Z"] == (config["feature_groups"]["root_z"]["columns"][0], "m")


def test_trace_plots_include_physical_comparison_and_reference_zoom(tmp_path):
    real = np.zeros((3, 36))
    generated = real.copy()
    generated[:, 0] = [0.0, 2.0, 4.0]
    normalization = NormalizationStats(np.zeros(36), np.full(36, 2.0), 1e-8, 120)
    snapshots = {"x_t_1000": real, "x0_hat_1000": generated, "x_t_0": generated}
    rows = [
        {"t": 1000, "x_t_rms": 0.0, "x_t_max_abs": 0.0, "epsilon_rms": 1.0,
         "x0_hat_rms": 1.0, "update_rms": 1.0},
        {"t": 0, "x_t_rms": 1.0, "x_t_max_abs": 4.0},
    ]
    metadata = {
        "class": "walk", "seed": 42, "checkpoint": {"epoch": 495},
        "representation": "local_pose_36", "fps": 30,
    }
    references = {split: (real, {"index": 0, "segment_id": f"{split}_example"})
                  for split in ("train", "validation")}
    normalized_references = {split: real for split in references}
    trace_plots(tmp_path, rows, snapshots, metadata, references, normalized_references, normalization)

    assert {path.name for path in tmp_path.glob("*.png")} == {
        "denoising_evolution.png", "clean_estimate_evolution.png", "reverse_contact_sheet.png",
        "physical_comparison.png", "physical_comparison_reference_zoom.png", "global_denoising_statistics.png",
    }
