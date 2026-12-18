import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from torch import nn

from humodiff.data.normalization import NormalizationStats
from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.diffusion.sampling import SamplingError, load_inference_bundle, load_sampling_config, sample_ddpm
from humodiff.models import ConditionalMLP, ConditionalMLPConfig
from humodiff.training.checkpoint import SCHEMA_VERSION, save_checkpoint
from humodiff.training.config import dataset_fingerprint

CPU = torch.device("cpu")


def model_config(*, horizon=5, motion_dim=7):
    return ConditionalMLPConfig(
        representation="local_pose_36", horizon=horizon, fps=30, motion_dim=motion_dim,
        class_names=("walk", "jump", "run"), num_timesteps=4, timestep_embedding_dim=8,
        timestep_frequency_base=10000, class_embedding_dim=3, hidden_dims=(9,),
    )


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = model_config()
        self.weight = nn.Parameter(torch.tensor(0.15))
        self.calls = []

    def forward(self, x, t, class_id):
        self.calls.append((int(t.item()), int(class_id.item()), x.detach().clone(),
                           torch.is_grad_enabled(), torch.is_inference_mode_enabled(), self.training))
        return self.weight * x + class_id[:, None, None] * 0.1


class RecordingScheduler(DDPMScheduler):
    def __init__(self):
        super().__init__(DiffusionConfig(num_timesteps=4))
        self.rng_states = []

    def reverse_step(self, x_t, timesteps, epsilon, noise=None, *, generator=None):
        before = generator.get_state()
        output = super().reverse_step(x_t, timesteps, epsilon, noise, generator=generator)
        self.rng_states.append((before, generator.get_state()))
        return output


def test_sampling_configuration_matches_pilot():
    config = load_sampling_config()
    assert config.sampler == "ancestral_ddpm"
    assert (config.num_timesteps, config.fps, config.horizon, config.features) == (1000, 30, 60, 36)
    assert config.device == "cpu" and config.classes == ("walk", "jump", "run")
    assert config.seeds == (42, 43, 44, 45, 46)


def test_reverse_order_constant_class_and_inference_only():
    model, scheduler = RecordingModel(), RecordingScheduler()
    before = model.weight.detach().clone()
    sample = sample_ddpm(model, scheduler, 2, 42, CPU)
    assert sample.shape == (1, 5, 7) and sample.device == CPU and sample.dtype == torch.float32
    assert torch.isfinite(sample).all() and not sample.requires_grad
    assert [call[0] for call in model.calls] == [4, 3, 2, 1]
    assert [call[1] for call in model.calls] == [2] * 4
    assert all(not grad and inference and not training for _, _, _, grad, inference, training in model.calls)
    assert torch.equal(model.weight, before) and model.weight.grad is None
    assert all(not torch.equal(a, b) for a, b in scheduler.rng_states[:-1])
    assert torch.equal(*scheduler.rng_states[-1])


def test_seed_streams_are_reproducible_and_independent_of_class_order_and_global_rng():
    model, scheduler = RecordingModel(), RecordingScheduler()
    with torch.random.fork_rng(devices=[]):
        global_state = torch.get_rng_state()
        initial_walk = sample_ddpm(model, scheduler, 0, 42, CPU)
        assert torch.equal(torch.get_rng_state(), global_state)
        walk_x = model.calls[0][2]
        walk_rng = scheduler.rng_states[:4]
        torch.rand(20)
        run = sample_ddpm(model, scheduler, 2, 42, CPU)
        run_x = model.calls[4][2]
        run_rng = scheduler.rng_states[4:8]
        repeated_walk = sample_ddpm(model, scheduler, 0, 42, CPU)
        sample_ddpm(model, scheduler, 0, 43, CPU)
    assert torch.equal(initial_walk, repeated_walk)
    assert not torch.equal(initial_walk, run)
    assert torch.equal(walk_x, run_x)
    assert not torch.equal(walk_x, model.calls[12][2])
    for (a0, a1), (b0, b1) in zip(walk_rng, run_rng, strict=True):
        assert torch.equal(a0, b0) and torch.equal(a1, b1)


@pytest.mark.parametrize(("class_id", "seed"), [(-1, 42), (3, 42), (0, -1), (0, 2**64), (False, 43)])
def test_invalid_sampling_arguments(class_id, seed):
    with pytest.raises(ValueError):
        sample_ddpm(RecordingModel(), RecordingScheduler(), class_id, seed, CPU)


def test_wrong_diffusion_step_count_and_invalid_prediction():
    model = RecordingModel()
    with pytest.raises(ValueError, match="timestep counts"):
        sample_ddpm(model, DDPMScheduler(DiffusionConfig(num_timesteps=3)), 0, 42, CPU)

    class InvalidModel(RecordingModel):
        def forward(self, x, t, class_id):
            return torch.full_like(x, float("nan"))

    with pytest.raises(SamplingError, match="4 -> 3") as raised:
        sample_ddpm(InvalidModel(), RecordingScheduler(), 0, 42, CPU)
    assert raised.value.step == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_sampling_repeats_on_same_device():
    device = torch.device("cuda", torch.cuda.current_device())
    model, scheduler = RecordingModel().to(device), RecordingScheduler()
    a = sample_ddpm(model, scheduler, 1, 44, device)
    b = sample_ddpm(model, scheduler, 1, 44, device)
    assert a.device == device and torch.equal(a, b)


@pytest.fixture
def synthetic_checkpoint(tmp_path):
    dataset = tmp_path / "processed"
    dataset.mkdir()
    model = model_config(horizon=5, motion_dim=36)
    norm = NormalizationStats(np.zeros(36), np.ones(36), 1e-8, 15)
    docs = {
        "preprocessing.json": {
            "representation": model.representation, "fps": model.fps, "window": {"horizon": model.horizon},
            "motion_dtype": "float32", "class_mapping": model.class_mapping,
            "normalization": {"min_std": norm.min_std},
        },
        "normalization.json": norm.to_dict(), "split_manifest.json": {}, "preparation_report.json": {},
    }
    for split in ("train", "validation"):
        docs[f"{split}_provenance.json"] = []
        np.save(dataset / f"{split}_motion.npy", np.zeros((3, 5, 36), dtype=np.float32))
        np.save(dataset / f"{split}_labels.npy", np.arange(3))
    for filename, data in docs.items():
        (dataset / filename).write_text(json.dumps(data))
    fingerprint = dataset_fingerprint(dataset)["sha256"]
    with torch.random.fork_rng(devices=[]):
        weights = ConditionalMLP(model).state_dict()
    state = {
        "schema_version": SCHEMA_VERSION, "completed_epoch": 7, "global_step": 56,
        "best_val_macro_mse": 0.95, "dataset_fingerprint": fingerprint, "model_config": asdict(model),
        "compatibility": {
            "model": asdict(model), "diffusion": asdict(DiffusionConfig(num_timesteps=4)),
            "dataset_fingerprint": fingerprint,
        },
        "model_state_dict": weights, "training_config": {"experiment_name": "test"},
    }
    path = tmp_path / "training_example/checkpoints/best.pt"
    save_checkpoint(path, state)
    return path, dataset, replace(load_sampling_config(), horizon=5, num_timesteps=4), state


def test_inference_loads_resolved_config_without_consuming_rng(synthetic_checkpoint):
    path, dataset, config, state = synthetic_checkpoint
    original_rng = torch.get_rng_state()
    bundle = load_inference_bundle(path, dataset, config, CPU)
    assert torch.equal(torch.get_rng_state(), original_rng)
    assert bundle.checkpoint["source_training_run"] == "training_example"
    assert bundle.checkpoint["epoch"] == 7 and bundle.checkpoint["global_step"] == 56
    assert bundle.scheduler.num_timesteps == 4
    assert bundle.model.config.hidden_dims == (9,)
    assert not bundle.model.training
    assert all(torch.equal(bundle.model.state_dict()[name], weight) for name, weight in state["model_state_dict"].items())


def test_inference_rejects_replaced_dataset_and_missing_weights(synthetic_checkpoint):
    path, dataset, config, state = synthetic_checkpoint
    state["model_state_dict"].pop("class_embedding.weight")
    save_checkpoint(path, state)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_inference_bundle(path, dataset, config, CPU)
    (dataset / "normalization.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        load_inference_bundle(path, dataset, config, CPU)
