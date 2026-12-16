import json
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from humodiff.diffusion import DDPMScheduler, DiffusionConfig
from humodiff.models import ConditionalMLP, ConditionalMLPConfig
from humodiff.training.checkpoint import load_checkpoint
from humodiff.training.config import TrainingConfig
from humodiff.training.reproducibility import capture_rng, make_generator, restore_rng, seed_everything
from humodiff.training.run import fit
from humodiff.training.trainer import Trainer

CPU = torch.device("cpu")


def test_rng_snapshot_restores_python_numpy_torch_and_explicit_generators():
    generator = make_generator(CPU, 44)
    original = capture_rng(CPU, {"noise": generator})
    try:
        def sample():
            return (random.random(), np.random.rand(), torch.rand(4), torch.rand(4, generator=generator))

        expected = sample()
        restore_rng(original, CPU, {"noise": generator})
        actual = sample()
        assert actual[:2] == expected[:2]
        for left, right in zip(actual[2:], expected[2:], strict=True):
            assert torch.equal(left, right)
    finally:
        restore_rng(original, CPU, {"noise": generator})


def build_run(epochs):
    config = TrainingConfig(device="cpu", epochs=epochs, batch_size=3, checkpoint_every=2)
    seed_everything(config.seed, CPU)
    model_config = ConditionalMLPConfig(
        representation="synthetic", horizon=2, fps=30, motion_dim=3, class_names=("walk", "jump", "run"),
        num_timesteps=12, timestep_embedding_dim=8, timestep_frequency_base=10000,
        class_embedding_dim=4, hidden_dims=(10,),
    )
    model = ConditionalMLP(model_config)
    trainer = Trainer(model, DDPMScheduler(DiffusionConfig(num_timesteps=12)), config, CPU)
    motion = torch.arange(42, dtype=torch.float32).reshape(7, 2, 3) / 42
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0])
    dataset = TensorDataset(motion, labels)
    sampler = WeightedRandomSampler(torch.bincount(labels)[labels].double().reciprocal(),
                                    len(dataset), replacement=True, generator=make_generator(CPU, config.seed))
    train = DataLoader(dataset, batch_size=3, sampler=sampler, generator=make_generator(CPU, config.seed))
    val = DataLoader(dataset, batch_size=3, shuffle=False, generator=make_generator(CPU, config.seed))
    return trainer, train, val


def test_continuous_four_epochs_match_two_then_resume_two(tmp_path):
    original_rng = capture_rng(CPU, {})
    deterministic = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    dataset = {"sha256": "synthetic-test-dataset"}
    loader_settings = {"batch_size": 3, "train_sampling": "balanced"}
    continuous, resumed = tmp_path / "continuous", tmp_path / "resumed"
    try:
        fit(*build_run(4), continuous, dataset, loader_settings, {})
        fit(*build_run(2), resumed, dataset, loader_settings, {})
        # Simulate interruption after the checkpoint commit but before log/archive publication.
        (resumed / "checkpoints" / "epoch_0002.pt").unlink()
        (resumed / "metrics.json").write_text("[]")
        fit(*build_run(4), resumed, dataset, loader_settings, {}, resume=True)
    finally:
        restore_rng(original_rng, CPU, {})
        torch.use_deterministic_algorithms(deterministic)
        torch.set_float32_matmul_precision(precision)

    left = load_checkpoint(continuous / "checkpoints" / "last.pt")
    right = load_checkpoint(resumed / "checkpoints" / "last.pt")
    assert left["global_step"] == right["global_step"] == 12
    assert left["completed_epoch"] == right["completed_epoch"] == 4
    assert left["best_epoch"] == right["best_epoch"]
    assert left["best_val_macro_mse"] == pytest.approx(right["best_val_macro_mse"], abs=1e-8)
    for name, value in left["model_state_dict"].items():
        torch.testing.assert_close(value, right["model_state_dict"][name], atol=1e-8, rtol=0)
    assert left["optimizer_state_dict"]["param_groups"] == right["optimizer_state_dict"]["param_groups"]
    for parameter, state in left["optimizer_state_dict"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(value, right["optimizer_state_dict"]["state"][parameter][key], atol=1e-8, rtol=0)
    assert torch.equal(left["rng"]["torch_cpu"], right["rng"]["torch_cpu"])
    assert left["rng"]["python"] == right["rng"]["python"]
    np.testing.assert_equal(left["rng"]["numpy"], right["rng"]["numpy"])
    for name, state in left["rng"]["generators"].items():
        assert torch.equal(state, right["rng"]["generators"][name]), name
    assert "train_sampler" in right["rng"]["generators"]
    assert [row["epoch"] for row in right["history"]] == list(range(5))
    assert [row["global_step"] for row in right["history"]] == [0, 3, 6, 9, 12]
    for expected, actual in zip(left["history"], right["history"], strict=True):
        assert expected["validation"]["mse"] == pytest.approx(actual["validation"]["mse"], abs=1e-8)
        assert expected["validation"]["per_class_mse"] == pytest.approx(actual["validation"]["per_class_mse"], abs=1e-8)
        if expected["train"] is not None:
            assert expected["train"]["mse"] == pytest.approx(actual["train"]["mse"], abs=1e-8)
            assert expected["train"]["class_counts"] == actual["train"]["class_counts"]
    for epoch in (2, 4):
        saved = load_checkpoint(resumed / "checkpoints" / f"epoch_{epoch:04d}.pt")
        assert saved["completed_epoch"] == epoch
    metrics = json.loads((resumed / "metrics.json").read_text())
    assert [row["epoch"] for row in metrics] == list(range(5))
