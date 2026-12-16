import numpy as np
import pytest
import torch

from humodiff.diffusion import DDPMScheduler, DiffusionConfig, load_diffusion_config


@pytest.fixture
def scheduler():
    return DDPMScheduler(load_diffusion_config())


@pytest.fixture
def inputs():
    x0 = torch.linspace(-4, 5, 24, dtype=torch.float64).reshape(3, 4, 2)
    epsilon = torch.linspace(1.5, -2, 24, dtype=torch.float64).reshape_as(x0)
    return x0, epsilon


def test_linear_schedule_and_alpha_products(scheduler):
    expected_betas = np.r_[0.0, np.linspace(1e-4, 0.02, 1000)]
    expected_alphas = 1 - expected_betas
    expected_alpha_bars = np.cumprod(expected_alphas)
    assert scheduler.betas.dtype == torch.float64
    assert scheduler.betas[1] == 1e-4
    assert scheduler.betas[-1] == 0.02
    assert torch.all(scheduler.betas.diff() > 0)
    np.testing.assert_allclose(scheduler.betas, expected_betas, atol=4e-18, rtol=1e-14)
    np.testing.assert_allclose(scheduler.alphas, expected_alphas, atol=1e-16)
    np.testing.assert_allclose(scheduler.alpha_bars, expected_alpha_bars, atol=1e-15, rtol=1e-14)
    np.testing.assert_array_equal(scheduler.previous_alpha_bars[1:], scheduler.alpha_bars[:-1])
    assert scheduler.alpha_bars[0] == 1
    assert scheduler.sqrt_alpha_bars[0] == 1
    assert scheduler.sqrt_one_minus_alpha_bars[0] == 0
    assert torch.all(scheduler.alpha_bars.diff() < 0)


def test_small_betas_keep_noise_and_posterior_finite():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=2, beta_start=1e-20, beta_end=2e-20))
    assert scheduler.sqrt_one_minus_alpha_bars[1].item() == pytest.approx(1e-10)
    assert scheduler.posterior_variance[2].item() == pytest.approx(2e-20 / 3, abs=1e-26)


def test_single_transition():
    scheduler = DDPMScheduler(DiffusionConfig(num_timesteps=1, beta_start=0.01, beta_end=0.01))
    assert scheduler.sample_timesteps(5).tolist() == [1] * 5
    assert scheduler.posterior_variance.tolist() == [0, 0]


def test_known_forward_formula_and_broadcasting(scheduler, inputs):
    x0, epsilon = inputs
    timesteps = torch.tensor([0, 250, 1000], dtype=torch.int32)
    cumulative = np.cumprod(np.r_[1.0, 1 - np.linspace(1e-4, 0.02, 1000)])
    signal = torch.from_numpy(np.sqrt(cumulative[timesteps.numpy()])).reshape(-1, 1, 1)
    noise_scale = (1 - signal.square()).sqrt()
    expected = signal * x0 + noise_scale * epsilon
    actual = scheduler.add_noise(x0, timesteps, epsilon)
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)


def test_forward_t0_bitwise_identity_and_no_generator_draw(scheduler):
    clean = torch.tensor([[[-0.0, 0.0, -5.0, 6.0]]])
    timesteps = torch.tensor([0])
    generator = torch.Generator().manual_seed(37)
    before = generator.get_state()
    actual = scheduler.add_noise(clean, timesteps, generator=generator)
    assert torch.equal(actual.view(torch.int32), clean.view(torch.int32))
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(scheduler.predict_x0(actual, timesteps, torch.ones_like(clean)), clean)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_dtype_shape_and_device_preservation(scheduler, inputs, dtype):
    x0, epsilon = (tensor.to(dtype) for tensor in inputs)
    timesteps = torch.tensor([1, 30, 50])
    noisy = scheduler.add_noise(x0, timesteps, epsilon)
    recovered = scheduler.predict_x0(noisy, timesteps, epsilon)
    mean, var = scheduler.posterior_mean_variance(noisy, timesteps, recovered)
    previous = scheduler.reverse_step(noisy, timesteps, epsilon, noise=epsilon)
    for output in (noisy, recovered, mean, previous):
        assert output.shape == x0.shape
        assert output.dtype == x0.dtype and output.device == x0.device
        assert torch.isfinite(output).all()
    assert var.shape == (len(x0), 1, 1) and var.dtype == x0.dtype and var.device == x0.device


def test_predict_x0_recovers_high_noise_motion_without_clipping(scheduler, inputs):
    x0, epsilon = inputs
    t = torch.tensor([1, 750, 1000])
    noisy = scheduler.add_noise(x0, t, epsilon)
    recovered = scheduler.predict_x0(noisy, t, epsilon)
    torch.testing.assert_close(recovered, x0, rtol=0, atol=5e-14)
    assert recovered.max() > 1 and recovered.min() < -1


def test_posterior_against_gaussian_conditioning_and_epsilon_formula(scheduler, inputs):
    x0, epsilon = inputs
    t = torch.tensor([1, 321, 1000])
    noisy = scheduler.add_noise(x0, t, epsilon)
    betas = np.r_[0.0, np.linspace(1e-4, 0.02, 1000)]
    alphas = 1 - betas
    bars = np.cumprod(alphas)
    for i, step in enumerate(t.tolist()):
        mean, var = scheduler.posterior_mean_variance(noisy[i:i + 1], t[i:i + 1], x0[i:i + 1])
        prior_mean = np.sqrt(bars[step - 1]) * x0[i]
        prior_var = 1 - bars[step - 1]
        marginal_var = prior_var * alphas[step] + betas[step]
        gain = np.sqrt(alphas[step]) * prior_var / marginal_var
        reference_mean = prior_mean + gain * (noisy[i] - np.sqrt(alphas[step]) * prior_mean)
        reference_var = prior_var * betas[step] / marginal_var
        epsilon_mean = (noisy[i] - betas[step] * epsilon[i] / np.sqrt(1 - bars[step])) / np.sqrt(alphas[step])
        torch.testing.assert_close(mean[0], reference_mean, atol=1e-14, rtol=1e-14)
        torch.testing.assert_close(mean[0], epsilon_mean, atol=1e-14, rtol=1e-14)
        assert var.item() == pytest.approx(reference_var, rel=1e-12, abs=1e-15)
    assert torch.all(scheduler.posterior_variance >= 0)
    assert scheduler.posterior_variance[1].item() == 0


def test_reverse_mixed_steps_apply_noise_only_where_t_greater_than_one(scheduler, inputs):
    x0, epsilon = inputs
    t = torch.tensor([1, 250, 1000])
    noisy = scheduler.add_noise(x0, t, epsilon)
    recovered = scheduler.predict_x0(noisy, t, epsilon)
    mean, var = scheduler.posterior_mean_variance(noisy, t, recovered)
    z = torch.full_like(x0, 2.5)
    actual = scheduler.reverse_step(noisy, t, epsilon, noise=z)
    torch.testing.assert_close(actual, mean + z * var.sqrt())
    assert torch.equal(actual[0], mean[0])
    assert not torch.equal(actual[1:], mean[1:])


def test_final_reverse_draw_ignores_noise_and_preserves_rng(scheduler, inputs):
    x0, epsilon = inputs
    timesteps = torch.ones(len(x0), dtype=torch.int64)
    noisy = scheduler.add_noise(x0, timesteps, epsilon)
    generator = torch.Generator().manual_seed(11)
    before = generator.get_state()
    actual = scheduler.reverse_step(noisy, timesteps, epsilon, generator=generator)
    with_noise = scheduler.reverse_step(noisy, timesteps, epsilon, noise=torch.full_like(x0, 500.0))
    assert torch.equal(actual, with_noise)
    assert torch.equal(generator.get_state(), before)
    torch.testing.assert_close(actual, x0, atol=1e-14, rtol=0)


def test_seeded_timestep_forward_reverse_sequence_is_reproducible(scheduler, inputs):
    x0, epsilon = inputs

    def run(seed):
        generator = torch.Generator().manual_seed(seed)
        t = scheduler.sample_timesteps(len(x0), generator=generator)
        x_t = scheduler.add_noise(x0, t, generator=generator)
        return t, x_t, scheduler.reverse_step(x_t, t, epsilon, generator=generator)

    for left, right in zip(run(42), run(42), strict=True):
        assert torch.equal(left, right)
    assert not torch.equal(run(42)[1], run(43)[1])
    sampled = scheduler.sample_timesteps(10_000, generator=torch.Generator().manual_seed(38))
    assert sampled.shape == (10_000,) and sampled.dtype == torch.int64
    assert sampled.min() == 1 and sampled.max() == 1000
    alias = scheduler.sample_timesteps(10_000, device="cpu:0", generator=torch.Generator().manual_seed(38))
    assert torch.equal(alias, sampled)


@pytest.mark.parametrize("config", [
    {"num_timesteps": 0}, {"num_timesteps": True}, {"num_timesteps": 1},
    {"beta_start": -0.001}, {"beta_end": 1.0}, {"beta_end": float("inf")},
    {"beta_end": float("nan")}, {"beta_start": "0.01"}, {"beta_start": 0.03},
    {"beta_schedule": "cosine"}, {"prediction_type": "velocity"}, {"variance_type": "learned"},
])
def test_rejects_invalid_configuration(config):
    with pytest.raises(ValueError):
        DiffusionConfig(**config)


def test_config_loader_rejects_invalid_mapping_and_unknown_keys(tmp_path):
    config_path = tmp_path / "diffusion.yaml"
    for data in ("diffusion: []\n", "diffusion:\n  unknown: 1\n"):
        config_path.write_text(data)
        with pytest.raises(ValueError):
            load_diffusion_config(config_path)


@pytest.mark.parametrize("timesteps", [
    torch.tensor(1), torch.tensor([1, 2]), torch.tensor([1., 2., 3.]),
    torch.tensor([-1, 2, 3]), torch.tensor([1, 2, 1001]), torch.tensor([True, True, True]),
    torch.empty(3, dtype=torch.long, device="meta"),
])
def test_bad_timesteps_rejected(scheduler, inputs, timesteps):
    x0, epsilon = inputs
    with pytest.raises(ValueError, match="timesteps"):
        scheduler.add_noise(x0, timesteps, epsilon)


@pytest.mark.parametrize("bad_tensor", [
    torch.ones(3, 4), torch.empty(3, 0, 2), torch.ones(3, 4, 2, dtype=torch.long),
    torch.full((3, 4, 2), float("nan")), torch.full((3, 4, 2), float("inf")),
])
def test_invalid_motion_rejected(scheduler, bad_tensor):
    with pytest.raises(ValueError, match="motion"):
        scheduler.add_noise(bad_tensor, torch.tensor([1, 2, 3]))


def test_invalid_noise_epsilon_or_posterior_inputs(scheduler, inputs):
    x0, epsilon = inputs
    t = torch.tensor([1, 2, 3])
    for invalid in (epsilon[:1], epsilon.float(), epsilon.to("meta"), torch.full_like(epsilon, float("nan"))):
        with pytest.raises(ValueError, match="noise"):
            scheduler.add_noise(x0, t, invalid)
        with pytest.raises(ValueError, match="epsilon"):
            scheduler.predict_x0(x0, t, invalid)
        with pytest.raises(ValueError, match="x0"):
            scheduler.posterior_mean_variance(x0, t, invalid)
    with pytest.raises(ValueError, match="noise or a generator"):
        scheduler.reverse_step(x0, t, epsilon, noise=epsilon, generator=torch.Generator())
    with pytest.raises(ValueError, match="torch.Generator"):
        scheduler.add_noise(x0, t, generator=9)


def test_t0_has_no_reverse_transition(scheduler, inputs):
    x0, epsilon = inputs
    t = torch.tensor([0, 1, 2])
    with pytest.raises(ValueError, match="timesteps must be in"):
        scheduler.reverse_step(x0, t, epsilon)
    with pytest.raises(ValueError, match="timesteps must be in"):
        scheduler.posterior_mean_variance(x0, t, x0)


def test_does_not_mutate_inputs(scheduler, inputs):
    x0, epsilon = inputs
    steps = torch.tensor([0, 1, 99])
    before = (x0.clone(), epsilon.clone(), steps.clone())
    noisy = scheduler.add_noise(x0, steps, epsilon)
    noisy_before = noisy.clone()
    recovered = scheduler.predict_x0(noisy, steps, epsilon)
    reverse_steps = steps.clamp_min(1)
    scheduler.posterior_mean_variance(noisy, reverse_steps, recovered)
    scheduler.reverse_step(noisy, reverse_steps, epsilon, noise=epsilon)
    for original, current in zip(before, (x0, epsilon, steps), strict=True):
        assert torch.equal(original, current)
    assert torch.equal(noisy_before, noisy)
