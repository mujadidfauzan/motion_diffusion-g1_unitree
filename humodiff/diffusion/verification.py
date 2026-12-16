"""Independent CPU numerical checks and experiment data for the DDPM plots."""

from dataclasses import asdict

import numpy as np
import torch
from scipy.stats import chi2, f, norm
from torch.nn.functional import mse_loss

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.dataloader import create_dataloaders
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset

SEED = 42
MONTE_CARLO_SAMPLES = 20_000
# Use the same three windows that were visually inspected in Phase 2.
PILOT_INDICES = {"walk": 315, "jump": 2, "run": 152}
PILOT_TIMESTEPS = (0, 1, 100, 250, 500, 750, 1000)


def checkpoints(scheduler):
    """Use pilot checkpoints up to the configured final step, including that step."""
    final = scheduler.num_timesteps
    return sorted({t for t in PILOT_TIMESTEPS if t <= final} | {final})


def reference_schedule(scheduler):
    config = scheduler.config
    beta = np.r_[0.0, np.linspace(config.beta_start, config.beta_end, config.num_timesteps)]
    alpha = 1 - beta
    alpha_bar = np.cumprod(alpha)
    return beta, alpha, alpha_bar


def verify_schedule(scheduler):
    beta, alpha, alpha_bar = reference_schedule(scheduler)
    if (
        np.any(np.diff(beta) < 0) or np.any(np.diff(alpha_bar) > 0) or alpha_bar[0] != 1
        or torch.any(scheduler.posterior_variance < 0) or scheduler.posterior_variance[1] != 0
    ):
        raise ValueError("Invalid DDPM schedule or final posterior variance")
    references = {
        "betas": beta, "alphas": alpha, "alpha_bars": alpha_bar,
        "previous_alpha_bars": np.r_[1.0, alpha_bar[:-1]],
        "sqrt_alpha_bars": np.sqrt(alpha_bar), "sqrt_one_minus_alpha_bars": np.sqrt(1 - alpha_bar),
    }
    errors = {}
    for key, expected in references.items():
        actual = getattr(scheduler, key).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12, err_msg=key)
        errors[key] = float(np.max(np.abs(actual - expected)))
    return {
        "max_table_errors": errors,
        "checkpoints": [
            {
                "t": t, "beta": float(scheduler.betas[t]), "alpha": float(scheduler.alphas[t]),
                "alpha_bar": float(scheduler.alpha_bars[t]),
                "signal_coefficient": float(scheduler.sqrt_alpha_bars[t]),
                "noise_coefficient": float(scheduler.sqrt_one_minus_alpha_bars[t]),
                "posterior_variance": float(scheduler.posterior_variance[t]) if t else None,
            }
            for t in checkpoints(scheduler)
        ],
    }


def representative_windows(directory=DEFAULT_PROCESSED_DIR):
    dataset = MotionDataset(directory, "validation")
    motions, metadata = [], []
    for name, index in PILOT_INDICES.items():
        motion, label = dataset[index]
        if label.item() != CLASS_IDS[name]:
            raise ValueError(f"Unexpected class for the pilot sample validation[{index}]")
        provenance = dataset.provenance_at(index)
        motions.append(motion)
        metadata.append({
            "class": name, "class_id": label.item(), "split": "validation", "index": index,
            "segment_id": provenance.segment_id, "source_file": provenance.source_file,
            "start_frame": provenance.start_frame, "end_frame": provenance.end_frame,
        })
    return torch.stack(motions), metadata


def monte_carlo_forward(scheduler):
    """Compare Gaussian marginals using independently drawn iterative/closed-form states."""
    beta, alpha, alpha_bar = reference_schedule(scheduler)
    times = checkpoints(scheduler)
    n = MONTE_CARLO_SAMPLES
    trials = 6 * (len(times) - 1)
    tail = 0.01 / (2 * trials)  # Two tails per Bonferroni-adjusted comparison.
    z = norm.isf(tail)
    df = n - 1
    chi_bounds = chi2.ppf([tail, 1 - tail], df) / df
    ratio_bounds = f.ppf([tail, 1 - tail], df, df)
    generator = torch.Generator().manual_seed(SEED + 1)
    iterative_rng = np.random.default_rng(SEED)
    clean_value = 1.5
    clean = torch.full((n, 1, 1), clean_value, dtype=torch.float64)

    x = np.full(n, clean_value)
    previous, rows, last_samples = 0, [], None
    for t in times:
        for step in range(previous + 1, t + 1):
            x = np.sqrt(alpha[step]) * x + np.sqrt(beta[step]) * iterative_rng.standard_normal(n)
        closed = scheduler.add_noise(clean, torch.full((n,), t), generator=generator).numpy().ravel()
        expected_mean, expected_var = np.sqrt(alpha_bar[t]) * clean_value, 1 - alpha_bar[t]
        mean_bound = z * np.sqrt(expected_var / n)
        mean_difference_bound = np.sqrt(2.0) * mean_bound
        var_bounds = chi_bounds * expected_var
        stats = {}
        for name, sample in (("iterative", x), ("closed_form", closed)):
            mean, variance = float(sample.mean()), float(sample.var(ddof=1))
            if not abs(mean - expected_mean) <= mean_bound or not var_bounds[0] <= variance <= var_bounds[1]:
                raise ValueError(f"{name} mean or variance outside Gaussian bounds at t={t}")
            stats[name] = {"mean": mean, "variance": variance}
        mean_diff = abs(stats["iterative"]["mean"] - stats["closed_form"]["mean"])
        variance_ratio = stats["iterative"]["variance"] / stats["closed_form"]["variance"] if t else None
        if mean_diff > mean_difference_bound or (
            variance_ratio is not None and not ratio_bounds[0] <= variance_ratio <= ratio_bounds[1]
        ):
            raise ValueError(f"Iterative and closed-form samples disagree at t={t}")
        rows.append({
            "t": t, "theoretical_mean": float(expected_mean), "theoretical_variance": float(expected_var),
            "per_method_mean_tolerance": float(mean_bound), "per_method_variance_bounds": var_bounds.tolist(),
            "between_methods_mean_difference": float(mean_diff),
            "between_methods_mean_tolerance": float(mean_difference_bound),
            "between_methods_variance_ratio": variance_ratio, **stats,
        })
        previous = t
        last_samples = (x, closed)
    return {
        "clean_value": clean_value, "samples_per_method": n,
        "iterative_seed": SEED, "closed_form_seed": SEED + 1,
        "familywise_alpha": 0.01, "two_sided_comparisons": trials,
        "per_comparison_alpha": 2 * tail, "between_methods_variance_ratio_bounds": ratio_bounds.tolist(),
        "checkpoints": rows,
    }, last_samples


def _error_rows(error, metadata):
    return {
        record["class"]: {
            "max_abs": float(motion.abs().max()),
            "rmse": float(motion.square().mean().sqrt()),
        }
        for motion, record in zip(error, metadata, strict=True)
    }


def verify_known_noise(scheduler, clean, metadata):
    output = {}
    for dtype, rtol, atol in ((torch.float32, 0.0, 1e-4), (torch.float64, 0.0, 1e-11)):
        clean_typed = clean.to(dtype=dtype)
        generator = torch.Generator().manual_seed(SEED + 2)
        rows = []
        for t in checkpoints(scheduler):
            epsilon = torch.randn(clean.shape, dtype=dtype, generator=generator)
            timesteps = torch.full((len(clean),), t)
            x_t = scheduler.add_noise(clean_typed, timesteps, epsilon)
            recovered = scheduler.predict_x0(x_t, timesteps, epsilon)
            torch.testing.assert_close(recovered, clean_typed, atol=atol, rtol=rtol)
            rows.append({"t": t, "classes": _error_rows(recovered - clean_typed, metadata)})
        output[str(dtype)] = {"absolute_tolerance": atol, "checkpoints": rows}
    return output


def oracle_reverse(scheduler, clean, metadata):
    beta, alpha, alpha_bar = reference_schedule(scheduler)
    timepoints = set(checkpoints(scheduler))
    generator = torch.Generator().manual_seed(SEED + 3)
    clean = clean.to(torch.float64)
    final = scheduler.num_timesteps
    state = scheduler.add_noise(clean, torch.full((len(clean),), final), generator=generator)
    snapshots = {final: state}
    maxima = {"posterior_mean": 0.0, "posterior_variance": 0.0, "sampled_transition": 0.0}
    tolerance = 1e-11

    for t in range(final, 0, -1):
        # Infer fresh epsilon from the current state and the clean trajectory.
        epsilon = (state - np.sqrt(alpha_bar[t]) * clean) / np.sqrt(1 - alpha_bar[t])
        timesteps = torch.full((len(clean),), t)
        estimated_x0 = scheduler.predict_x0(state, timesteps, epsilon)
        mean, variance = scheduler.posterior_mean_variance(state, timesteps, estimated_x0)

        # Gaussian conditioning using the prior mean, marginal variance and covariance.
        prior_mean = np.sqrt(alpha_bar[t - 1]) * clean
        prior_var = 1 - alpha_bar[t - 1]
        marginal_var = alpha[t] * prior_var + beta[t]
        gain = np.sqrt(alpha[t]) * prior_var / marginal_var
        ref_mean = prior_mean + gain * (state - np.sqrt(alpha[t]) * prior_mean)
        ref_var = prior_var * beta[t] / marginal_var
        z = torch.randn(clean.shape, dtype=clean.dtype, generator=generator) if t > 1 else None
        previous = scheduler.reverse_step(state, timesteps, epsilon, noise=z)
        expected_sample = ref_mean + np.sqrt(ref_var) * z if t > 1 else ref_mean
        for key, error in (("posterior_mean", (mean - ref_mean).abs().max().item()),
                           ("posterior_variance", (variance - ref_var).abs().max().item()),
                           ("sampled_transition", (previous - expected_sample).abs().max().item())):
            if not error <= tolerance:
                raise ValueError(f"Oracle transition {t} -> {t - 1} failed the {key} check: {error}")
            maxima[key] = max(maxima[key], error)
        state = previous
        if t - 1 in timepoints:
            snapshots[t - 1] = state

    torch.testing.assert_close(state, clean, atol=tolerance, rtol=0)
    return {
        "mode": "oracle with ground-truth x0 and a fresh epsilon at each transition",
        "seed": SEED + 3, "transitions_checked_per_window": final,
        "absolute_tolerance": tolerance, "max_intermediate_errors": maxima,
        "final_errors": _error_rows(state - clean, metadata),
        "checkpoint_errors": [
            {"t": t, "classes": _error_rows(state - clean, metadata)}
            for t, state in sorted(snapshots.items())
        ],
    }, snapshots


def verify_dataloader_integration(scheduler):
    results = {}
    for offset, loader in enumerate(create_dataloaders()):
        dataset = loader.dataset
        generator = torch.Generator().manual_seed(SEED + 4 + offset)
        batches = 0
        windows = 0
        epsilon_energy = 0.0
        grad_max_error = 0.0
        min_t, max_t = scheduler.num_timesteps, 0
        all_timesteps = set()
        batch_shapes = []
        class_ids = set(CLASS_IDS.values())
        for motion, labels in loader:
            if (
                motion.dtype != torch.float32 or motion.shape != (len(labels), dataset.horizon, 36)
                or labels.dtype != torch.int64 or labels.ndim != 1 or not set(labels.tolist()) <= class_ids
            ):
                raise ValueError("Unexpected motion or class labels from DataLoader")
            timesteps = scheduler.sample_timesteps(len(motion), device=motion.device, generator=generator)
            epsilon = torch.randn(motion.shape, dtype=motion.dtype, generator=generator)
            noisy = scheduler.add_noise(motion, timesteps, epsilon)
            dummy_prediction = torch.zeros_like(noisy, requires_grad=True)
            loss = mse_loss(dummy_prediction, epsilon)
            loss.backward()
            if (
                noisy.shape != motion.shape or noisy.device != motion.device or noisy.dtype != motion.dtype
                or timesteps.shape != (len(motion),) or not torch.isfinite(loss)
                or mse_loss(epsilon, epsilon).item() != 0.0
            ):
                raise ValueError("Batch is incompatible with epsilon-prediction MSE")
            expected_grad = -2 * epsilon / epsilon.numel()
            torch.testing.assert_close(dummy_prediction.grad, expected_grad, atol=1e-10, rtol=1e-6)
            grad_max_error = max(grad_max_error, (dummy_prediction.grad - expected_grad).abs().max().item())
            batches += 1
            windows += len(motion)
            batch_shapes.append(list(noisy.shape))
            epsilon_energy += loss.item() * len(motion)
            all_timesteps.update(timesteps.tolist())
            min_t, max_t = min(min_t, timesteps.min().item()), max(max_t, timesteps.max().item())
        if batches != len(loader) or windows != len(dataset) or not 1 <= min_t <= max_t <= scheduler.num_timesteps:
            raise ValueError("DataLoader coverage or timestep sampling is invalid")
        results[dataset.split] = {
            "windows": windows, "batches": batches, "batch_shapes": batch_shapes,
            "motion_dtype": "torch.float32", "label_dtype": "torch.int64",
            "timestep_min": min_t, "timestep_max": max_t, "distinct_timesteps": len(all_timesteps),
            "seed": SEED + 4 + offset, "zero_prediction_mse": epsilon_energy / windows,
            "exact_epsilon_mse": 0.0, "max_mse_gradient_error": grad_max_error,
        }
    return results


def verify_diffusion(scheduler):
    clean, metadata = representative_windows()
    schedule = verify_schedule(scheduler)
    monte_carlo, _ = monte_carlo_forward(scheduler)
    known_noise = verify_known_noise(scheduler, clean, metadata)
    oracle, _ = oracle_reverse(scheduler, clean, metadata)
    return {
        "status": "passed", "device": "cpu", "config": asdict(scheduler.config),
        "representative_windows": metadata, "schedule": schedule, "forward_monte_carlo": monte_carlo,
        "known_noise_reconstruction": known_noise, "oracle_reverse": oracle,
        "dataloader_integration": verify_dataloader_integration(scheduler),
    }
