from dataclasses import replace

import pytest
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from humodiff.models import ConditionalMLP, load_model_config


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        return ConditionalMLP()


def make_inputs(batch_size, *, dtype=torch.float32, device="cpu"):
    generator = torch.Generator().manual_seed(72)
    motion = torch.randn((batch_size, 60, 36), dtype=dtype, generator=generator).to(device)
    timestep = torch.arange(1, batch_size + 1, device=device)
    class_id = torch.arange(batch_size, device=device) % 3
    return motion, timestep, class_id


def test_baseline_parameter_breakdown_and_architecture(model):
    expected = [
        nn.Linear, nn.SiLU, nn.Linear, nn.SiLU, nn.Linear, nn.SiLU, nn.Linear,
    ]
    assert [type(layer) for layer in model.denoiser] == expected
    linears = [layer for layer in model.denoiser if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linears] == [
        (2352, 512), (512, 512), (512, 512), (512, 2160),
    ]
    assert [sum(p.numel() for p in layer.parameters()) for layer in linears] == [
        1_204_736, 262_656, 262_656, 1_108_080,
    ]
    assert model.class_embedding.weight.shape == (3, 64)
    assert model.class_embedding.weight.numel() == 192
    assert not list(model.timestep_embedding.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2_838_320
    assert model.config.class_mapping == {"walk": 0, "jump": 1, "run": 2}


@pytest.mark.parametrize("batch_size", [1, 12, 24, 64])
def test_valid_batch_shapes_and_finite_noise(model, batch_size):
    inputs = make_inputs(batch_size)
    predicted = model(*inputs)
    assert predicted.shape == (batch_size, 60, 36)
    assert predicted.device.type == "cpu" and predicted.dtype == torch.float32
    assert torch.isfinite(predicted).all()


def test_deterministic_evaluation_accepts_int32_indices_and_noncontiguous_motion(model):
    motion, t, classes = make_inputs(4)
    motion = motion.transpose(1, 2).contiguous().transpose(1, 2)
    assert not motion.is_contiguous()
    model.eval()
    with torch.no_grad():
        first = model(motion, t.int(), classes.int())
        second = model(motion, t.int(), classes.int())
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_timestep_and_class_conditioning_change_noise_without_clipping():
    config = replace(load_model_config(), hidden_dims=(2,))
    model = ConditionalMLP(config)
    motion = torch.zeros(1, config.horizon, config.motion_dim)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.class_embedding.weight[1, 0] = 2.0
        model.denoiser[0].weight[0, config.motion_size] = 1.0
        model.denoiser[0].weight[1, config.motion_size + config.timestep_embedding_dim] = 1.0
        model.denoiser[-1].weight[0, :2] = 1.0
        baseline = model(motion, torch.tensor([1]), torch.tensor([0]))
        new_step = model(motion, torch.tensor([2]), torch.tensor([0]))
        new_class = model(motion, torch.tensor([1]), torch.tensor([1]))
    assert not torch.allclose(baseline, new_step)
    assert not torch.allclose(baseline, new_class)
    assert new_class[0, 0, 0] > 1.0


def test_finite_gradients_and_only_selected_embedding_row_receives_direct_gradient(model):
    motion, steps, _ = make_inputs(3)
    class_id = torch.full((len(motion),), 1, dtype=torch.int64)
    epsilon = torch.randn(motion.shape, generator=torch.Generator().manual_seed(73))
    loss = F.mse_loss(model(motion, steps, class_id), epsilon)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad
        assert parameter.grad is not None, name
        assert parameter.grad.shape == parameter.shape
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    embedding_gradient = model.class_embedding.weight.grad
    assert torch.count_nonzero(embedding_gradient[1]) > 0
    assert torch.count_nonzero(embedding_gradient[[0, 2]]) == 0


def test_state_dict_file_roundtrip(model, tmp_path):
    model.eval()
    inputs = make_inputs(2)
    path = tmp_path / "denoiser_state.pt"
    torch.save(model.state_dict(), path)
    restored = ConditionalMLP(model.config).eval()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(*inputs), model(*inputs), rtol=0, atol=0)


def test_model_double_cpu_and_inclusive_final_timestep(model):
    model.double()
    motion, _, classes = make_inputs(2, dtype=torch.float64)
    steps = torch.tensor([1, model.config.num_timesteps])
    predicted = model(motion, steps, classes)
    assert predicted.dtype == torch.float64 and predicted.device.type == "cpu"
    assert torch.isfinite(predicted).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_model_cuda_matches_cpu_forward_and_backpropagates(model):
    inputs = make_inputs(3)
    with torch.no_grad():
        expected = model(*inputs)
    model.cuda()
    predicted = model(*(tensor.cuda() for tensor in inputs))
    assert predicted.device.type == "cuda"
    torch.testing.assert_close(predicted.detach().cpu(), expected, atol=1e-5, rtol=1e-4)
    predicted.square().mean().backward()
    assert torch.isfinite(model.class_embedding.weight.grad).all()


@pytest.mark.parametrize(("invalid", "message"), [
    ("flat", "shape"), ("features", "shape"), ("horizon", "shape"), ("empty", "shape"),
    ("integer", "floating-point dtype"), ("double", "floating-point dtype"), ("nan", "finite"),
])
def test_rejects_invalid_motion(model, invalid, message):
    motion, t, classes = make_inputs(2)
    motion = {
        "flat": motion.flatten(1), "features": motion[..., :-1], "horizon": motion[:, :-1],
        "empty": motion[:0], "integer": motion.long(), "double": motion.double(),
        "nan": torch.full_like(motion, float("nan")),
    }[invalid]
    with pytest.raises(ValueError, match=message):
        model(motion, t, classes)


@pytest.mark.parametrize(("t", "classes", "message"), [
    ([0, 2], [0, 1], "diffusion timesteps"),
    ([1, 1001], [0, 1], "diffusion timesteps"),
    ([1, 2], [-1, 1], "class_id must be in"),
    ([1, 2], [0, 3], "class_id must be in"),
    ([[1], [2]], [0, 1], "t must be an"),
    ([1.0, 2.0], [0, 1], "t must be an"),
    ([1, 2], [0.0, 1.0], "class_id must be an"),
    ([1, 2], [0], "class_id must be an"),
])
def test_rejects_invalid_conditions(model, t, classes, message):
    motion, _, _ = make_inputs(2)
    with pytest.raises(ValueError, match=message):
        model(motion, torch.tensor(t), torch.tensor(classes))


def test_rejects_device_mismatches_before_compute(model):
    x_t, t, classes = make_inputs(2)
    with pytest.raises(ValueError, match="model device"):
        model(x_t.to("meta"), t, classes)
    with pytest.raises(ValueError, match="same device as x_t"):
        model(x_t, t.to("meta"), classes)
    with pytest.raises(ValueError, match="same device as x_t"):
        model(x_t, t, classes.to("meta"))


def test_loads_configurable_architecture_and_inherits_shared_settings(tmp_path):
    model_path = tmp_path / "model.yaml"
    model_path.write_text(yaml.safe_dump({"model": {
        "timestep_embedding_dim": 16, "timestep_frequency_base": 2000,
        "class_embedding_dim": 8, "hidden_dims": [32, 24],
    }}))
    preprocess_path = tmp_path / "preprocess.yaml"
    preprocess_path.write_text(yaml.safe_dump({"preprocessing": {
        "representation": "local_pose_36", "window": {"horizon": 20, "stride": 5},
    }}))
    diffusion_path = tmp_path / "diffusion.yaml"
    diffusion_path.write_text(yaml.safe_dump({"diffusion": {"num_timesteps": 50}}))
    config = load_model_config(model_path, preprocessing_path=preprocess_path, diffusion_path=diffusion_path)
    assert (config.horizon, config.motion_dim, config.fps, config.num_timesteps) == (20, 36, 30, 50)
    assert config.hidden_dims == (32, 24)
    model = ConditionalMLP(config)
    assert model.denoiser[0].in_features == 20 * 36 + 16 + 8
    assert model(torch.zeros(1, 20, 36), torch.tensor([50]), torch.tensor([2])).shape == (1, 20, 36)


def test_rejects_incompatible_configuration_sources(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("preprocessing: {representation: incompatible, window: {horizon: 60, stride: 15}}\n")
    with pytest.raises(ValueError, match="Preprocessing representation"):
        load_model_config(preprocessing_path=path)
    path.write_text("diffusion: {prediction_type: velocity}\n")
    with pytest.raises(ValueError, match="prediction_type"):
        load_model_config(diffusion_path=path)
    path.write_text("model: {horizon: 120}\n")
    with pytest.raises(ValueError, match="model architecture fields"):
        load_model_config(path)
