from dataclasses import replace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from humodiff.data.dataset import MotionDataset
from humodiff.diffusion import DDPMScheduler, DiffusionConfig, load_diffusion_config
from humodiff.models import ConditionalMLP, ConditionalMLPConfig, load_model_config
from humodiff.training.checkpoint import SCHEMA_VERSION, load_checkpoint, save_checkpoint
from humodiff.training.config import TrainingConfig, load_training_config, validate_dataset_contract
from humodiff.training.trainer import Trainer, make_noisy_batch


def small_config():
    return ConditionalMLPConfig(
        representation="synthetic", horizon=2, fps=30, motion_dim=3, class_names=("walk", "jump", "run"),
        num_timesteps=10, timestep_embedding_dim=8, timestep_frequency_base=10000,
        class_embedding_dim=4, hidden_dims=(12,),
    )


def make_trainer(device=torch.device("cpu"), **settings):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = ConditionalMLP(small_config())
    return Trainer(model, DDPMScheduler(DiffusionConfig(num_timesteps=10)),
                   TrainingConfig(device=str(device), batch_size=3, **settings), device)


def small_loader():
    motions = torch.linspace(-1, 1, 30).reshape(5, 2, 3)
    classes = torch.tensor([0, 1, 2, 0, 1])
    return DataLoader(TensorDataset(motions, classes), batch_size=3, shuffle=False)


def test_cpu_updates_embedding_and_mlp_with_incomplete_batches():
    trainer = make_trainer()
    before = {name: param.detach().clone() for name, param in trainer.model.named_parameters()}
    metrics = trainer.train_epoch(small_loader())
    assert trainer.global_step == 2
    assert metrics["class_counts"] == {"walk": 2, "jump": 2, "run": 1}
    assert metrics["elements"] == 30
    assert metrics["mse"] > 0
    for name, param in trainer.model.named_parameters():
        assert not torch.equal(param, before[name]), name


def test_gradients_are_clipped_and_norm_is_measured_before_clipping():
    trainer = make_trainer(max_grad_norm=1e-4)
    clean, classes = next(iter(small_loader()))
    x_t, t, epsilon = make_noisy_batch(clean, trainer.scheduler, *trainer.train_generators.values())
    _, _, preclip = trainer.update(x_t, t, classes, epsilon)
    clipped = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in trainer.model.parameters()]))
    assert preclip.item() > trainer.config.max_grad_norm
    assert clipped.item() <= trainer.config.max_grad_norm * 1.001


def test_nonfinite_loss_and_nonfinite_gradient_fail_before_optimizer_update():
    trainer = make_trainer()
    clean, classes = next(iter(small_loader()))
    x_t, t, epsilon = make_noisy_batch(clean, trainer.scheduler, *trainer.train_generators.values())
    with pytest.raises(FloatingPointError, match="Nonfinite training MSE"):
        trainer.update(x_t, t, classes, torch.full_like(epsilon, float("inf")))
    handle = trainer.model.class_embedding.weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    try:
        with pytest.raises(RuntimeError, match="Gradient clipping failed"):
            trainer.update(x_t, t, classes, epsilon)
    finally:
        handle.remove()
    assert trainer.global_step == 0
    assert not trainer.optimizer.state


def test_validation_repeats_noise_and_leaves_parameters_and_training_rng_unchanged():
    trainer = make_trainer()
    validation = small_loader()  # Deliberately has no iterator generator.
    before = {name: param.clone() for name, param in trainer.model.state_dict().items()}
    rng = {name: generator.get_state() for name, generator in trainer.train_generators.items()}
    global_rng = torch.get_rng_state()
    first = trainer.validate(validation)
    second = trainer.validate(validation)
    assert first == second and first["macro_mse"] > 0
    assert torch.equal(torch.get_rng_state(), global_rng)
    assert trainer.model.training
    for name, param in trainer.model.state_dict().items():
        assert torch.equal(before[name], param)
    for name, generator in trainer.train_generators.items():
        assert torch.equal(rng[name], generator.get_state())
    assert trainer.global_step == 0


def test_config_and_pilot_contract():
    training, model, diffusion = load_training_config(), load_model_config(), load_diffusion_config()
    assert training == TrainingConfig()
    dataset = MotionDataset(split="validation")
    validate_dataset_contract(dataset, model, diffusion, training)
    with pytest.raises(ValueError, match="configuration is incompatible"):
        validate_dataset_contract(dataset, replace(model, horizon=30), diffusion, training)
    with pytest.raises(ValueError, match="configuration is incompatible"):
        validate_dataset_contract(dataset, model, replace(diffusion, num_timesteps=20), training)


@pytest.mark.parametrize("settings", [{"device": "gpu"}, {"epochs": 0}, {"adam_betas": (0.9, 1.0)},
                                      {"precision": "bf16"}, {"validation_every": 2}, {"validation_seed": -1}])
def test_invalid_training_config(settings):
    with pytest.raises(ValueError):
        TrainingConfig(**settings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_train_validate_and_adamw_state_load(tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda", torch.cuda.current_device())
    trainer = make_trainer(device)
    train = trainer.train_epoch(small_loader())
    validation = trainer.validate(small_loader())
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"schema_version": SCHEMA_VERSION, "optimizer": trainer.optimizer.state_dict()})
    state = load_checkpoint(path)["optimizer"]
    restored = make_trainer(device)
    restored.optimizer.load_state_dict(state)
    assert trainer.global_step == 2 and train["mse"] > 0 and validation["mse"] > 0
    for param, state in restored.optimizer.state.items():
        assert state["exp_avg"].device == param.device
        assert state["exp_avg_sq"].device == param.device
