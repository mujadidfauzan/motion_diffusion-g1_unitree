"""Float64 affine output-span analysis and projected reverse recurrence."""

import numpy as np
import torch
from torch import nn

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.dataset import MotionDataset
from humodiff.diffusion.sampling import SamplingError, sample_ddpm
from humodiff.evaluation.common import experiment_title, required_json, rms, write_csv
from humodiff.evaluation.denoising_trace import TracingScheduler
from humodiff.evaluation.timestep_analysis import training_validation_protocol, validation_batches
from humodiff.evaluation.visualization import subspace_plots
from humodiff.models.analytical_skip import ANALYTICAL_SKIP


def project(values, basis):
    return (values @ basis) @ basis.T


def decompose(values, basis):
    if basis.shape[0] == basis.shape[1]:
        return values, np.zeros_like(values)
    inside = project(values, basis)
    return inside, values - inside


class StateProjection:
    """Project small blocks of states and retain only scalar data."""

    def __init__(self, basis, block=32):
        self.basis, self.block = basis, block
        self.pending, self.rows = [], []

    def observe(self, step, state):
        self.pending.append((step, np.asarray(state, dtype=np.float64).reshape(-1)))
        if len(self.pending) >= self.block:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        steps, states = zip(*self.pending, strict=True)
        states = np.stack(states)
        inside, outside = decompose(states, self.basis)
        total = np.square(states).mean(axis=1)
        in_energy, out_energy = np.square(inside).mean(axis=1), np.square(outside).mean(axis=1)
        for step, denominator, in_mse, out_mse in zip(steps, total, in_energy, out_energy, strict=True):
            self.rows.append({
                "t": step, "inside_rms": float(np.sqrt(in_mse)), "outside_rms": float(np.sqrt(out_mse)),
                "inside_energy_ratio": float(in_mse / denominator) if denominator else 0.0,
                "outside_energy_ratio": float(out_mse / denominator) if denominator else 0.0,
            })
        self.pending.clear()


def output_basis(weight, bias):
    matrix, bias = np.asarray(weight, dtype=np.float64), np.asarray(bias, dtype=np.float64)
    if matrix.ndim != 2 or not all(matrix.shape) or bias.shape != (matrix.shape[0],):
        raise ValueError("Expected a nonempty final weight matrix and matched bias")
    u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * singular[0]
    rank = int((singular > tolerance).sum())
    basis = u[:, :rank]
    dimension = matrix.shape[0]
    bias_perp = decompose(bias, basis)[1]
    return basis, {
        "weight_shape": list(matrix.shape), "bias_shape": list(bias.shape), "output_dimension": dimension,
        "singular_values": singular.tolist(), "tolerance": float(tolerance), "rank": rank,
        "max_theoretical_rank": min(matrix.shape), "representable_ratio": rank / dimension,
        "unrepresentable_ratio": (dimension - rank) / dimension,
        "perpendicular_bias_mse": rms(bias_perp) ** 2,
        "population_affine_mse_floor": (dimension - rank) / dimension + rms(bias_perp) ** 2,
    }


def projection_components(target, prediction, bias, basis):
    target_offset = target - bias
    residual = target - prediction
    floor = decompose(target_offset, basis)[1]
    inside_error = project(residual, basis)
    leakage = decompose(prediction - bias, basis)[1]
    return {"floor": floor, "inside_error": inside_error, "residual": residual, "leakage": leakage}


def projected_reverse_interval(start, bias, innovation, basis, amplification, bias_coefficient):
    """Project the closed recurrence over one interval, including the observed posterior draws."""
    return (
        amplification * decompose(start, basis)[1],
        bias_coefficient * decompose(bias, basis)[1],
        decompose(innovation, basis)[1],
    )


@torch.inference_mode()
def noise_projection(bundle, dataset, device, batch_size, seed, basis, bias):
    sums = dict.fromkeys(("floor", "inside_error", "residual", "leakage"), 0.0)
    count, max_leakage, prediction_energy = 0, 0.0, 0.0
    branch_sums = dict.fromkeys(("analytical_inside", "analytical_outside", "residual_inside", "residual_outside"), 0.0)
    skip = bundle.architecture == ANALYTICAL_SKIP
    for _, labels, x_t, t, epsilon in validation_batches(dataset, bundle.scheduler, device, batch_size, seed):
        target = epsilon.flatten(1).cpu().numpy().astype(np.float64)
        if skip:
            analytical, residual = bundle.model.components(x_t, t, labels)
            analytical = analytical.flatten(1).cpu().numpy().astype(np.float64)
            predicted = residual.flatten(1).cpu().numpy().astype(np.float64)
            target -= analytical
            for name, values in (("analytical", analytical), ("residual", predicted)):
                inside, outside = decompose(values, basis)
                branch_sums[f"{name}_inside"] += float(np.square(inside).sum())
                branch_sums[f"{name}_outside"] += float(np.square(outside).sum())
        else:
            predicted = bundle.model(x_t, t, labels).flatten(1).cpu().numpy().astype(np.float64)
        components = projection_components(target, predicted, bias, basis)
        for name, values in components.items():
            sums[name] += float(np.square(values).sum())
        count += target.size
        prediction_energy += float(np.square(predicted - bias).sum())
        max_leakage = max(max_leakage, float(np.abs(components["leakage"]).max()))
    mse = {name: value / count for name, value in sums.items()}
    reconstruction_difference = mse["residual"] - mse["floor"] - mse["inside_error"]
    output_rms = float(np.sqrt(prediction_energy / count))
    return {
        "protocol": "matched training random-timestep validation replay",
        "validation_windows": len(dataset), "batch_size": batch_size, "validation_seed": seed, "device": str(device),
        "empirical_affine_floor": mse["floor"], "additional_in_span_mse": mse["inside_error"],
        "observed_mse": mse["residual"], "decomposition_rounding_residual": reconstruction_difference,
        "centered_prediction_rms": output_rms,
        "prediction_perpendicular_rms": float(np.sqrt(mse["leakage"])), "prediction_perpendicular_max_abs": max_leakage,
        "affine_constraint_matches": bool(np.sqrt(mse["leakage"]) <= 2e-5 * max(1, output_rms)),
        "fit_target": "epsilon minus analytical branch" if skip else "epsilon",
        "branch_projection_rms": {name: float(np.sqrt(value / count)) for name, value in branch_sums.items()}
        if skip else None,
    }


def analyze_trace(directory, basis, bias):
    metadata = required_json(directory / "trace_metadata.json")
    snapshots, intervals, branches = [], [], []
    with np.load(directory / "snapshots.npz", allow_pickle=False) as stored:
        for t in metadata["snapshot_timesteps"]:
            key = f"x_t_{t}"
            if key not in stored:
                continue
            state = stored[key].reshape(-1).astype(np.float64)
            inside, outside = decompose(state, basis)
            total = float(np.dot(state, state))
            snapshots.append({"t": t, "inside_rms": rms(inside), "outside_rms": rms(outside),
                              "inside_energy_ratio": float(np.dot(inside, inside) / total) if total else 0.0,
                              "outside_energy_ratio": float(np.dot(outside, outside) / total) if total else 0.0})
            for name in ("analytical", "residual"):
                key = f"{name}_{t}"
                if key in stored and np.isfinite(stored[key]).all():
                    bin_, bout = decompose(stored[key].reshape(-1).astype(np.float64), basis)
                    branches.append({"t": t, "branch": name, "inside_rms": rms(bin_), "outside_rms": rms(bout)})
        for interval in metadata["innovation_intervals"]:
            start = stored[f"x_t_{interval['start']}"].reshape(-1).astype(np.float64)
            end = stored[f"x_t_{interval['end']}"].reshape(-1).astype(np.float64)
            terms = projected_reverse_interval(start, bias, stored[interval["innovation_key"]].reshape(-1),
                                               basis, interval["A"], interval["B"])
            observed = decompose(end, basis)[1]
            diff = observed - sum(terms)
            tolerance = 5e-5 * max(1.0, rms(observed))
            intervals.append({**interval, "deterministic_state_rms": rms(terms[0]), "affine_bias_rms": rms(terms[1]),
                              "posterior_innovation_rms": rms(terms[2]), "observed_outside_rms": rms(observed),
                              "recurrence_rmse": rms(diff), "recurrence_tolerance": tolerance,
                              "matches": rms(diff) <= tolerance})
    ratio = None
    if snapshots and snapshots[-1]["t"] == 0 and snapshots[0]["outside_rms"]:
        ratio = snapshots[-1]["outside_rms"] / snapshots[0]["outside_rms"]
    return {"class": metadata["class"], "seed": metadata["seed"], "snapshots": snapshots, "intervals": intervals,
            "branches": branches, "failure": metadata.get("failure"), "measured_outside_rms_ratio": ratio}


def project_trace_timesteps(directory, bundle, device, basis):
    metadata = required_json(directory / "trace_metadata.json")
    projection = StateProjection(basis)
    traced = TracingScheduler(bundle.scheduler.config, metadata["snapshot_timesteps"], projection.observe,
                              architecture=bundle.architecture)
    try:
        sample_ddpm(bundle.model, traced, CLASS_IDS[metadata["class"]], metadata["seed"], device)
    except SamplingError as error:
        failure = metadata.get("failure")
        if not failure or failure["timestep"] != error.step:
            raise
    else:
        if metadata.get("failure"):
            raise ValueError("Projected trace replay completed a previously failed trajectory")
    projection.flush()
    with np.load(directory / "snapshots.npz", allow_pickle=False) as archived:
        for t in metadata["snapshot_timesteps"]:
            key = f"x_t_{t}"
            if key not in archived:
                continue
            np.testing.assert_allclose(traced.snapshots[key], archived[key], atol=1e-5, rtol=1e-5,
                                       err_msg=f"Projected trace replay differs at timestep {t}")
    return projection.rows


def run_subspace(output, trace_directory, training_run, bundle, dataset_dir, device):
    final = bundle.model.denoiser[-1]
    if not isinstance(final, nn.Linear) or final.bias is None:
        raise ValueError("The checkpoint must have a biased final linear output layer")
    weight, bias = (param.detach().cpu().numpy().astype(np.float64) for param in (final.weight, final.bias))
    basis, rank = output_basis(weight, bias)
    skip = bundle.architecture == ANALYTICAL_SKIP
    if skip:
        rank["population_affine_mse_floor"] = None
    batch_size, seed, _, _ = training_validation_protocol(training_run, bundle)
    projection = noise_projection(bundle, MotionDataset(dataset_dir, "validation"), device, batch_size, seed, basis, bias)
    requested = required_json(trace_directory / "trace_summary.json")["samples"]
    if not requested:
        raise ValueError("Run denoising tracing before output subspace analysis")
    traces = []
    for row in requested:
        directory = trace_directory / row["class"] / f"seed_{row['seed']:04d}"
        trace = analyze_trace(directory, basis, bias)
        trace["timesteps"] = project_trace_timesteps(directory, bundle, device, basis)
        traces.append(trace)
    interval_checks = [interval["matches"] for trace in traces for interval in trace["intervals"]]
    recurrence_matches = all(interval_checks) if interval_checks else None
    signal = float(bundle.scheduler.sqrt_alpha_bars[-1])
    report = {
        "checkpoint": bundle.checkpoint, "rank": rank, "noise_projection": projection, "reverse_traces": traces,
        "architecture": bundle.architecture,
        "experiment_title": experiment_title(bundle.architecture, bundle.checkpoint, asdict(bundle.model.config)),
        "deterministic_amplification_total": signal if skip else 1.0 / signal,
        "projected_reverse_recurrence_matches": recurrence_matches,
        "scope": ("Rank applies to the learned residual only. Outside its span, state coefficient = sqrt(alpha_t)."
                  if skip else "Population affine bound assumes independent isotropic Gaussian noise."),
    }
    write_json_atomic(output / "output_subspace_report.json", report)
    rows = [
        {"class": trace["class"], "seed": trace["seed"], **row}
        for trace in traces for row in trace["timesteps"]
    ]
    if rows:
        write_csv(output / "reverse_subspace_energy.csv", rows)
    branch_rows = [{"class": trace["class"], "seed": trace["seed"], **row}
                   for trace in traces for row in trace["branches"]]
    if branch_rows:
        write_csv(output / "branch_subspace_energy.csv", branch_rows)
    subspace_plots(output, report)
