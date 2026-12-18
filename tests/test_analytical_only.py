import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from humodiff.data.normalization import NormalizationStats
from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.diffusion.sampling import AnalyticalMotionConfig, load_analytical_bundle, load_sampling_config, sample_ddpm
from humodiff.evaluation.baseline_evaluation import archived_metrics, summarize
from humodiff.evaluation.class_sensitivity import paired_trajectory_metrics
from humodiff.evaluation.common import experiment_title, sampling_records
from humodiff.evaluation.denoising_trace import divergence_diagnostics, trace_sample
from humodiff.evaluation.visualization import baseline_plot
from humodiff.models import AnalyticalEpsilonPredictor
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot
from scripts import sample_mlp


def test_formula_broadcast_indexing_and_unchanged_posterior():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=5))
    config = AnalyticalMotionConfig("local_pose_36", 2, 36, 30, 5)
    predictor = AnalyticalEpsilonPredictor(config, scheduler)
    assert list(predictor.parameters()) == []
    x = torch.arange(3 * 2 * 36, dtype=torch.float64).reshape(3, 2, 36) / 70
    t = torch.tensor([0, 1, 5], dtype=torch.int32)
    expected = (1 - scheduler.alpha_bars[t]).sqrt()[:, None, None] * x
    torch.testing.assert_close(predictor(x, t), expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="timesteps"):
        predictor(x, torch.tensor([0, 1, 6]))
    active = (x[1:], t[1:])
    output = scheduler.reverse_step(*active, predictor(*active), noise=torch.zeros_like(x[1:]))
    torch.testing.assert_close(output, scheduler.alphas[t[1:]].sqrt()[:, None, None] * x[1:])
    assert scheduler.posterior_variance[1] == 0
    assert scheduler.posterior_variance[3] < scheduler.betas[3]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_sampler_needs_no_ground_truth_and_is_reproducible_for_all_classes(device):
    device = torch.device(device)
    config = AnalyticalMotionConfig("local_pose_36", 2, 36, 30, 4)
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=4))
    model = AnalyticalEpsilonPredictor(config, scheduler)
    sample = sample_ddpm(model, scheduler, 0, 42, device)
    assert sample.dtype == torch.float32 and sample.device.type == device.type
    assert sample.shape == (1, 2, 36) and torch.isfinite(sample).all()
    for class_id in (0, 1, 2):
        assert torch.equal(sample, sample_ddpm(model, scheduler, class_id, 42, device))
    assert not torch.equal(sample, sample_ddpm(model, scheduler, 0, 43, device))
    with pytest.raises(ValueError, match="same diffusion schedule"):
        sample_ddpm(model, DDPMScheduler(DiffusionConfig(num_timesteps=4, beta_end=0.03)), 0, 42, device)


@pytest.fixture
def dataset_files(tmp_path):
    root = tmp_path / "processed"
    root.mkdir()
    normalization = NormalizationStats(np.zeros(36), np.ones(36), 1e-8, 6)
    docs = {
        "preprocessing.json": {
            "representation": "local_pose_36", "fps": 30, "window": {"horizon": 2},
            "motion_dtype": "float32", "class_mapping": {"walk": 0, "jump": 1, "run": 2},
            "normalization": {"min_std": normalization.min_std},
        },
        "normalization.json": normalization.to_dict(), "split_manifest.json": {}, "preparation_report.json": {},
    }
    for split in ("train", "validation"):
        docs[f"{split}_provenance.json"] = []
        np.save(root / f"{split}_motion.npy", np.zeros((3, 2, 36), dtype=np.float32))
        np.save(root / f"{split}_labels.npy", np.arange(3))
    for name, doc in docs.items():
        (root / name).write_text(json.dumps(doc))
    return root


def test_archive_pipeline_reuses_draws_and_evaluation_reads_all_labels(tmp_path, dataset_files, monkeypatch):
    def unexpected_checkpoint(*args, **kwargs):
        pytest.fail("Analytical sampling attempted to load a checkpoint")

    monkeypatch.setattr("humodiff.diffusion.sampling.load_checkpoint", unexpected_checkpoint)
    sampling = replace(load_sampling_config(), checkpoint=None, horizon=2, num_timesteps=4, seeds=(42,))
    bundle = load_analytical_bundle(dataset_files, sampling, DiffusionConfig(num_timesteps=4))
    records = tmp_path / "run"
    records.mkdir()
    (records / "resolved_config.json").write_text(json.dumps({
        "sampling": asdict(sampling), "checkpoint": None, "architecture": bundle.architecture,
        "model": asdict(bundle.model.config), "dataset": bundle.dataset,
    }))
    robot, _ = load_robot()
    mapping = JointMapping(robot)
    cache = {}
    device = torch.device("cpu")
    samples = [sample_mlp.save_sample(records, sampling, bundle, mapping, device, name, 42, cache)
               for name in sampling.classes]
    sample_mlp.write_summary(records, sampling, bundle, samples, "completed")
    config, resolved, summary = sampling_records(records)
    rows, motions = archived_metrics(records, config, resolved, summary)
    result = summarize(rows)
    pairs, pairing = paired_trajectory_metrics(
        {(name, 42): motions["generated", name][0] for name in config.classes}, config.classes, config.seeds,
    )
    assert len(cache) == summary["independent_draws_requested"] == 1
    assert result["generated"] == result["requested"] == 3 and summary["checkpoint"] is None
    assert pairing["same_seed_equal_pairs"] == 3 and all(row["rms_distance"] == 0 for row in pairs)
    assert samples[1]["reused_from"] == "walk/seed_0042"


def test_trace_retains_nonfinite_failure_and_extreme_rms_diagnostics():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=4))
    config = AnalyticalMotionConfig("local_pose_36", 2, 36, 30, 4)

    class NonFiniteModel(nn.Module):
        def forward(self, x_t, t, labels):
            return torch.full_like(x_t, float("inf"))

    model = NonFiniteModel()
    model.config = config
    bundle = SimpleNamespace(model=model, scheduler=scheduler, architecture="vanilla_mlp")
    traced = trace_sample(bundle, "walk", 42, (4, 2, 0), torch.device("cpu"))
    report = divergence_diagnostics(traced, (1, 1000))
    assert report["first_nonfinite_timestep"] == 4 and "x_t_0" not in traced.snapshots
    assert traced.rows[0]["epsilon_finite"] == 0
    extreme = SimpleNamespace(rows=[{"t": 3, "x_t_rms": 1e30, "x_t_max_abs": 1e31}], failure=None)
    assert divergence_diagnostics(extreme, (1000,))["first_threshold_crossing"]["1000"]["x_t_rms"] == 3


def test_class_pair_aggregation_keeps_failed_and_extreme_pairs():
    data = {("walk", 42): np.ones((2, 3)), ("run", 42): np.full((2, 3), 1e30),
            ("walk", 43): np.full((2, 3), np.nan)}
    rows, summary = paired_trajectory_metrics(data, ("walk", "run"), (42, 43))
    assert len(rows) == 4 and summary["same_seed_unavailable_pairs"] == 1
    assert summary["different_seed_unavailable_pairs"] == 2
    assert summary["same_seed_inter_class_rms"]["max"] == pytest.approx(1e30)


def test_plot_title_comes_from_run_metadata(tmp_path, monkeypatch):
    titles = []

    def capture(fig, path):
        from matplotlib import pyplot as plt
        titles.append(fig._suptitle.get_text())
        plt.close(fig)

    monkeypatch.setattr("humodiff.evaluation.visualization.save_plot", capture)
    residual = experiment_title("analytical_skip_residual_mlp", {"epoch": 271}, {"hidden_dims": [512] * 3})
    baseline_plot(tmp_path / "residual.png", [], residual)
    baseline_plot(tmp_path / "control.png", [], experiment_title("analytical_only", None))
    assert "Analytical-skip residual MLP [512, 512, 512] · epoch 271" in titles[0]
    assert "Analytical-only control" in titles[1] and "epoch" not in titles[1]
