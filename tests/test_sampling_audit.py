from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.normalization import NormalizationStats
from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.evaluation.sampling_audit import check_identity, final_step_determinism, reconstruct_oracle
from humodiff.models import ConditionalMLPConfig


def test_audit_checks_resolved_checkpoint_schedule_and_identity():
    model = ConditionalMLPConfig(
        representation="local_pose_36", horizon=3, fps=30, motion_dim=36, class_names=tuple(CLASS_IDS),
        num_timesteps=4, timestep_embedding_dim=8, timestep_frequency_base=10000,
        class_embedding_dim=4, hidden_dims=(16,),
    )
    diffusion = DiffusionConfig(num_timesteps=4)
    identity = {"sha256": "checkpoint", "epoch": 495, "global_step": 3960}
    bundle = SimpleNamespace(model=SimpleNamespace(config=model), scheduler=DDPMScheduler(diffusion),
                             checkpoint=identity, dataset={"sha256": "dataset"})
    restored = {"model": {**asdict(model), "class_names": list(CLASS_IDS), "hidden_dims": [16]},
                "diffusion": asdict(diffusion), "checkpoint": dict(identity), "dataset": dict(bundle.dataset)}
    summary = {"checkpoint": dict(identity), "dataset_fingerprint": "dataset"}
    assert all(check_identity(bundle, restored, summary, 495).values())
    summary["checkpoint"]["sha256"] = "wrong"
    assert check_identity(bundle, restored, summary, 495)["checkpoint_sha256"] is False
    restored["diffusion"]["beta_end"] = 0.03
    assert check_identity(bundle, restored, summary, 495)["schedule"] is False


def test_oracle_reverse_reconstructs_normalized_and_physical_values():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=6))
    clean = np.zeros((3, 36))
    clean[:, 0] = [0, 0.2, 0.4]
    clean[:, 6] = 0.5
    clean[:, 7] = [0, 0.1, 0.2]
    stats = NormalizationStats(np.zeros(36), np.full(36, 2.0), 1e-8, 120)
    summary, original, restored = reconstruct_oracle(scheduler, clean, stats, {"class": "walk"})
    assert summary["transition_count"] == summary["transitions_checked_per_window"] == 6
    assert summary["reconstruction_normalized"]["max_abs"] < 1e-11
    assert summary["reconstruction_physical"]["orientation_geodesic_rad"]["max_abs"] < 1e-8
    np.testing.assert_allclose(original[:, 0], [0, 0.4, 0.8])
    np.testing.assert_allclose(restored, original, atol=1e-8)
    assert final_step_determinism(scheduler, clean)["rng_unchanged"]
