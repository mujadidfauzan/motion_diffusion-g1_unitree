from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from humodiff.data.dataset import DEFAULT_PROCESSED_DIR
from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.diffusion.sampling import InferenceBundle, load_inference_bundle, load_sampling_config
from humodiff.evaluation.denoising_trace import TracingScheduler, trace_sample
from humodiff.evaluation.experiment_comparison import experiment_row, parameter_count
from humodiff.models import AnalyticalEpsilonPredictor, AnalyticalSkipMLP, ConditionalMLPConfig, build_mlp, load_model_config
from humodiff.models.analytical_skip import ANALYTICAL_SKIP, VANILLA_MLP, load_model_architecture
from humodiff.training.checkpoint import SCHEMA_VERSION, load_checkpoint, save_checkpoint, validate_resume
from humodiff.training.config import TrainingConfig, dataset_fingerprint
from humodiff.training.trainer import Trainer


def test_expected_architecture_and_zero_initialized_output():
    path = Path("configs/model_analytical_skip.yaml")
    config = load_model_config(path)
    scheduler = DDPMScheduler()
    model = build_mlp(config, scheduler, load_model_architecture(path))
    analytic = AnalyticalEpsilonPredictor(config, scheduler)
    assert isinstance(model, AnalyticalSkipMLP)
    assert sum(p.numel() for p in model.parameters()) == 2_838_320
    assert config.conditioned_size == 2352 and config.hidden_dims == (512, 512, 512)
    assert model.denoiser[-1].in_features == 512 and model.denoiser[-1].out_features == 2160
    x_t, t = torch.randn(3, 60, 36), torch.tensor([1, 500, 1000])
    classes = torch.tensor([0, 1, 2])
    assert model(x_t, t, classes).shape == x_t.shape
    assert torch.equal(model(x_t, t, classes), analytic(x_t, t, classes))
    assert torch.count_nonzero(model.denoiser[-1].weight) == torch.count_nonzero(model.denoiser[-1].bias) == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_loss_objective_epoch_zero_and_residual_gradient(device):
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=10))
    config = ConditionalMLPConfig("local_pose_36", 2, 30, 3, ("walk", "jump", "run"), 10, 8, 10000, 4, (12,))
    device = torch.device(device)
    trainer = Trainer(AnalyticalSkipMLP(config, scheduler), scheduler, TrainingConfig(device=str(device)), device)
    clean = torch.linspace(-1, 1, 18).reshape(3, 2, 3).to(device)
    classes = torch.arange(3, device=device)
    loader = DataLoader(TensorDataset(clean.cpu(), classes.cpu()), batch_size=3)
    epoch_zero = trainer.validate(loader)
    diagnostics = epoch_zero["analytical_skip"]
    assert diagnostics["analytical_macro_epsilon_mse"] == epoch_zero["macro_mse"]
    assert diagnostics["residual_prediction_rms"] == 0 and trainer.global_step == 0
    t, epsilon = torch.tensor([1, 5, 10], device=device), torch.ones_like(clean)
    x_t = scheduler.add_noise(clean, t, epsilon)
    analytical, residual = trainer.model.components(x_t, t, classes)
    alpha_bar = scheduler.alpha_bars.to(clean)[t][:, None, None]
    torch.testing.assert_close(epsilon - analytical, alpha_bar * epsilon - (alpha_bar * (1 - alpha_bar)).sqrt() * clean)
    expected = (analytical + residual - epsilon).square().mean()
    _, loss, _ = trainer.update(x_t, t, classes, epsilon)
    assert torch.equal(loss, expected)
    assert torch.count_nonzero(trainer.model.denoiser[-1].weight.grad) > 0
    assert torch.count_nonzero(trainer.model.denoiser[0].weight.grad) == 0
    trainer.update(x_t, t, classes, epsilon)
    assert torch.count_nonzero(trainer.model.denoiser[0].weight.grad) > 0


@pytest.mark.parametrize("architecture", [None, ANALYTICAL_SKIP])
def test_checkpoint_loading_and_cross_architecture_rejection(tmp_path, architecture):
    scheduler = DDPMScheduler()
    config = replace(load_model_config(), hidden_dims=(8,))
    model = build_mlp(config, scheduler, architecture or VANILLA_MLP)
    fingerprint = dataset_fingerprint(DEFAULT_PROCESSED_DIR)["sha256"]
    compatibility = {"model": asdict(config), "diffusion": asdict(scheduler.config), "dataset_fingerprint": fingerprint}
    state = {"schema_version": SCHEMA_VERSION, "compatibility": compatibility, "model_config": asdict(config),
             "model_state_dict": model.state_dict(), "dataset_fingerprint": fingerprint, "completed_epoch": 1,
             "training_config": {"experiment_name": "test"}, "global_step": 8, "best_val_macro_mse": 0.9}
    if architecture is not None:
        compatibility["architecture"] = state["architecture"] = architecture
    file = tmp_path / "checkpoints/best.pt"
    save_checkpoint(file, state)
    valid = architecture or VANILLA_MLP
    invalid = ANALYTICAL_SKIP if valid == VANILLA_MLP else VANILLA_MLP
    validate_resume(load_checkpoint(file), {**compatibility, "architecture": valid}, 1)
    with pytest.raises(ValueError, match="architecture"):
        validate_resume(load_checkpoint(file), {**compatibility, "architecture": invalid}, 1)
    bundle = load_inference_bundle(file, DEFAULT_PROCESSED_DIR, load_sampling_config(), torch.device("cpu"),
                                   expected_architecture=valid)
    assert bundle.architecture == valid
    x = torch.randn(1, 60, 36)
    t, c = torch.tensor([1000]), torch.tensor([1])
    assert torch.equal(model(x, t, c), bundle.model(x, t, c))
    with pytest.raises(ValueError, match="architecture"):
        load_inference_bundle(file, DEFAULT_PROCESSED_DIR, load_sampling_config(), torch.device("cpu"),
                              expected_architecture=invalid)


def test_skip_recurrence_attenuates_outside_span_and_retains_bias():
    config = DiffusionConfig(num_timesteps=4)
    trace = TracingScheduler(config, (4, 3, 0), architecture=ANALYTICAL_SKIP)
    x = torch.tensor([[[3.0, 4.0]]], dtype=torch.float64)
    t = torch.tensor([4])
    residual = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)
    epsilon = trace.analytical_epsilon(x, t) + residual
    result = trace.reverse_step(x, t, epsilon, generator=torch.Generator().manual_seed(42))
    interval = trace.intervals[0]
    assert interval["A"] < 1
    expected = interval["A"] * x[0, :, 1] + interval["B"] * residual[0, :, 1]
    expected += torch.as_tensor(trace.snapshots["innovation_to_3"][:, 1])
    torch.testing.assert_close(result[0, :, 1], expected)


def test_trace_records_both_epsilon_branches_without_changing_rng():
    config = replace(load_model_config(), horizon=2, hidden_dims=(8,), num_timesteps=4)
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=4))
    model = AnalyticalSkipMLP(config, scheduler)
    with torch.no_grad():
        model.denoiser[-1].bias.fill_(0.25)
    bundle = InferenceBundle(model, scheduler, None, None, {})
    traced = trace_sample(bundle, "walk", 42, (4, 2, 0), torch.device("cpu"))
    assert traced.failure is None and len(traced.rows) == 5
    assert traced.rows[0]["residual_rms"] == pytest.approx(0.25)
    assert traced.rows[0]["analytical_rms"] > 0


def test_comparison_reports_pending_runs_without_imputing_measurements(tmp_path, monkeypatch):
    monkeypatch.setattr("humodiff.evaluation.experiment_comparison.SAMPLING_DIR", tmp_path)
    assert experiment_row("unexecuted", 1000) == {"run_id": "unexecuted", "status": "pending"}
    config = load_model_config(Path("configs/model_analytical_skip.yaml"))
    assert parameter_count(asdict(config), ANALYTICAL_SKIP) == 2_838_320
