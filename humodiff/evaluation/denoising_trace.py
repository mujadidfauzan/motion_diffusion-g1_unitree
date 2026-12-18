"""Observe the existing sampler without changing its math or random draws."""

from dataclasses import asdict
import math

import numpy as np
import torch

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.dataset import MotionDataset
from humodiff.data.normalization import denormalize
from humodiff.diffusion import DDPMScheduler
from humodiff.diffusion.sampling import SamplingError, sample_ddpm
from humodiff.evaluation.common import artifact_directory, error_measures, experiment_title, required_json, rms, write_csv
from humodiff.evaluation.visualization import trace_plots
from humodiff.models.analytical_skip import ANALYTICAL_ONLY, ANALYTICAL_SKIP, VANILLA_MLP
from humodiff.training.reproducibility import environment_info


def _stats(values, prefix):
    array = values.detach().cpu().numpy().astype(np.float64)
    n = int(np.isfinite(array).sum())
    return {
        f"{prefix}_finite": n, f"{prefix}_elements": array.size,
        f"{prefix}_rms": rms(array) if n == array.size else None,
        f"{prefix}_max_abs": float(np.max(np.abs(array))) if n == array.size else None,
    }


class TracingScheduler(DDPMScheduler):
    def __init__(self, config, timesteps, observe_state=None, architecture=VANILLA_MLP):
        super().__init__(config)
        self.selected = set(timesteps)
        if (
            0 not in self.selected or self.num_timesteps not in self.selected
            or any(type(t) is not int or not 0 <= t <= self.num_timesteps for t in self.selected)
        ):
            raise ValueError("Trace snapshot timesteps must include 0 and T")
        self.rows = []
        self.snapshots = {}
        self.intervals = []
        self.interval_start = self.num_timesteps
        self.amplification, self.bias_coefficient = 1.0, 0.0
        self.innovation = None
        self.observe_state = observe_state
        self.architecture = architecture
        self.failure = None
        self.branches = None

    def observe_branches(self, analytical, residual):
        self.branches = (analytical, residual)

    def reverse_step(self, x_t, timesteps, epsilon, noise=None, *, generator=None):
        if x_t.shape[0] != 1 or generator is None or noise is not None:
            raise ValueError("Trace expects the original B=1 sampler with its dedicated generator")
        step = int(timesteps.item())
        # Replay the draw on a shadow RNG for diagnosis only.
        shadow = torch.Generator(device=x_t.device)
        shadow.set_state(generator.get_state())
        z = (torch.randn(x_t.shape, dtype=x_t.dtype, device=x_t.device, generator=shadow)
             if step > 1 else torch.zeros_like(x_t))
        try:
            previous = super().reverse_step(x_t, timesteps, epsilon, generator=generator)
        except (ValueError, RuntimeError):
            self._record(step, x_t, epsilon, self._predict_x0(x_t, timesteps, epsilon), None)
            raise
        if not torch.equal(shadow.get_state(), generator.get_state()):
            raise ValueError(f"Shadow RNG consumption differs at timestep {step}")
        estimated_x0 = self._predict_x0(x_t, timesteps, epsilon)
        self._record(step, x_t, epsilon, estimated_x0, previous)
        self._accumulate_innovation(step, z)
        return previous

    def _record(self, step, x_t, epsilon, estimate, previous):
        state = x_t.detach().cpu().numpy()
        if self.observe_state is not None:
            self.observe_state(step, state[0])
        row = {"t": step, "x_t_mean": float(state.mean(dtype=np.float64)),
               "x_t_std": float(state.std(dtype=np.float64)),
               **_stats(x_t, "x_t"), **_stats(epsilon, "epsilon"), **_stats(estimate, "x0_hat")}
        if previous is not None:
            row.update(_stats(previous - x_t, "update"))
        if self.architecture in (ANALYTICAL_ONLY, ANALYTICAL_SKIP):
            if self.branches is None:
                analytical, residual = epsilon, torch.zeros_like(epsilon)
            else:
                analytical, residual = self.branches
            self.branches = None
            row.update(_stats(analytical, "analytical"))
            row.update(_stats(residual, "residual"))
            if step in self.selected:
                self.snapshots[f"analytical_{step}"] = analytical[0].cpu().numpy().copy()
                self.snapshots[f"residual_{step}"] = residual[0].cpu().numpy().copy()
        self.rows.append(row)
        if step in self.selected:
            self.snapshots[f"x_t_{step}"] = state[0].copy()
            self.snapshots[f"x0_hat_{step}"] = estimate[0].cpu().numpy().copy()
        if step == 1 and previous is not None:
            final = previous[0].cpu().numpy().copy()
            self.snapshots["x_t_0"] = final
            if self.observe_state is not None:
                self.observe_state(0, final)
            self.rows.append({"t": 0, "x_t_mean": float(final.mean(dtype=np.float64)),
                              "x_t_std": float(final.std(dtype=np.float64)), **_stats(previous, "x_t")})

    def _accumulate_innovation(self, step, z):
        # On each snapshot interval, x_perp(end) = A*x_perp(start) + B*b_perp + P_perp(Z).
        inverse_sqrt_alpha = 1.0 / math.sqrt(self.alphas[step].item())
        factor = 1 / inverse_sqrt_alpha if self.architecture in (ANALYTICAL_ONLY, ANALYTICAL_SKIP) else inverse_sqrt_alpha
        bias_step = -inverse_sqrt_alpha * self.betas[step].item() / self.sqrt_one_minus_alpha_bars[step].item()
        sigma = math.sqrt(self.posterior_variance[step].item())
        innovation = z[0].cpu().numpy().astype(np.float64) * sigma
        self.innovation = innovation if self.innovation is None else factor * self.innovation + innovation
        self.amplification *= factor
        self.bias_coefficient = factor * self.bias_coefficient + bias_step
        if step - 1 in self.selected:
            end = step - 1
            key = f"innovation_to_{end}"
            self.snapshots[key] = self.innovation
            self.intervals.append({"start": self.interval_start, "end": end, "A": self.amplification,
                                   "B": self.bias_coefficient, "innovation_key": key})
            self.interval_start = end
            self.amplification, self.bias_coefficient, self.innovation = 1.0, 0.0, None


def trace_sample(bundle, name, seed, timesteps, device):
    traced = TracingScheduler(bundle.scheduler.config, timesteps,
                              architecture=getattr(bundle, "architecture", VANILLA_MLP))
    class_id = CLASS_IDS[name]
    try:
        final = sample_ddpm(bundle.model, traced, class_id, seed, device)
    except SamplingError as error:
        traced.failure = {"timestep": error.step, "nonfinite": error.nonfinite, "message": str(error)}
        return traced
    control = sample_ddpm(bundle.model, bundle.scheduler, class_id, seed, device)
    if not torch.equal(final, control):
        raise ValueError("Tracing changed the final output relative to the original sampler")
    return traced


def compare_archive(trace, archive_run, name, seed, device, checkpoint):
    folder = artifact_directory(archive_run, name, seed)
    original_env = required_json(archive_run / "environment.json")
    original = required_json(folder / "metadata.json")
    if (original["checkpoint"] or {}).get("sha256") != (checkpoint or {}).get("sha256"):
        raise ValueError("Archive comparison uses a different checkpoint")
    if original["class_name"] != name or original["seed"] != seed:
        raise ValueError("Archive comparison requested a different class or seed")
    current = environment_info(device)
    keys = ("device", "torch", "cuda_build", "platform", "torch_threads", "gpu_name",
            "deterministic_algorithms", "float32_matmul_precision")
    mismatch = [key for key in keys if current.get(key) != original_env.get(key)]
    if mismatch:
        return {"status": "different_execution_environment", "differences": mismatch}
    if trace.failure:
        archived_report = required_json(folder / "validity_report.json")
        matched = any(
            entry["code"] == "reverse_transition_failed" and entry["timestep"] == trace.failure["timestep"]
            for entry in archived_report["numerical_errors"]
        )
        return {"status": "matched_failure" if matched else "mismatch"}
    if not (folder / "normalized_motion.npy").is_file():
        return {"status": "mismatch"}
    prior = np.load(folder / "normalized_motion.npy", allow_pickle=False)
    final = trace.snapshots["x_t_0"]
    if prior.shape != final.shape or not np.isfinite(prior).all():
        raise ValueError("Archived motion has the wrong shape or nonfinite values")
    identical = np.array_equal(prior, final)
    close = bool(np.allclose(prior, final, rtol=1e-5, atol=1e-5))
    return {"status": "matched" if close else "mismatch", "bitwise_equal": identical,
            **error_measures(final.astype(np.float64) - prior.astype(np.float64))}


def divergence_diagnostics(trace, thresholds):
    rows = trace.rows
    first_nonfinite = next((
        row["t"] for row in rows if any(
            value < row[key.removesuffix("_finite") + "_elements"]
            for key, value in row.items() if key.endswith("_finite")
        )
    ), None)
    if first_nonfinite is None and trace.failure and trace.failure["nonfinite"]:
        first_nonfinite = trace.failure["timestep"]
    return {
        "first_nonfinite_timestep": first_nonfinite,
        "failure": trace.failure,
        "first_threshold_crossing": {
            f"{threshold:g}": {
                key: next((row["t"] for row in rows if row.get(key) is not None and row[key] > threshold), None)
                for key in ("x_t_rms", "x_t_max_abs", "x0_hat_rms", "x0_hat_max_abs")
            }
            for threshold in thresholds
        },
    }


def run_traces(output, dataset_dir, archive_run, bundle, classes, seeds, timesteps, device,
               thresholds=(10, 100, 1000)):
    if not thresholds or len(set(thresholds)) != len(thresholds) or any(
        not math.isfinite(value) or value <= 0 for value in thresholds
    ):
        raise ValueError("Choose distinct, finite, positive divergence thresholds")
    datasets = {split: MotionDataset(dataset_dir, split) for split in ("train", "validation")}
    reports = []
    analytical_traces = {}
    title = experiment_title(bundle.architecture, bundle.checkpoint, asdict(bundle.model.config))
    for name in classes:
        references, normalized_references = {}, {}
        for split, dataset in datasets.items():
            index = next(i for i, item in enumerate(dataset.provenance) if item.class_id == CLASS_IDS[name])
            window, _ = dataset[index]
            provenance = asdict(dataset.provenance_at(index))
            references[split] = (denormalize(window.numpy(), bundle.normalization), {"index": index, **provenance})
            normalized_references[split] = window.numpy()
        for seed in seeds:
            print(f"Tracing {name}, seed {seed}", flush=True)
            if seed in analytical_traces:
                trace = analytical_traces[seed]
            else:
                trace = trace_sample(bundle, name, seed, timesteps, device)
                if bundle.architecture == ANALYTICAL_ONLY:
                    analytical_traces[seed] = trace
            folder = artifact_directory(output, name, seed)
            folder.mkdir(parents=True, exist_ok=False)
            if trace.rows:
                write_csv(folder / "trace_statistics.csv", trace.rows)
            np.savez_compressed(folder / "snapshots.npz", **trace.snapshots)
            archive = compare_archive(trace, archive_run, name, seed, device, bundle.checkpoint)
            metadata = {
                "class": name, "seed": seed, "checkpoint": bundle.checkpoint,
                "architecture": bundle.architecture, "experiment_title": title,
                "representation": bundle.model.config.representation, "fps": bundle.model.config.fps,
                "bitwise_control_match": True if trace.failure is None else None,
                "shadow_rng_state_match_each_completed_transition": True,
                "archive_comparison": archive, "snapshot_timesteps": sorted(trace.selected, reverse=True),
                "innovation_intervals": trace.intervals,
                "references": {split: meta for split, (_, meta) in references.items()},
            }
            diagnostics = divergence_diagnostics(trace, thresholds)
            metadata.update(diagnostics)
            write_json_atomic(folder / "trace_metadata.json", metadata)
            if trace.rows:
                trace_plots(folder, trace.rows, trace.snapshots, metadata, references,
                            normalized_references, bundle.normalization)
            reports.append({"class": name, "seed": seed, "archive_comparison": archive,
                            "control_match": metadata["bitwise_control_match"], **diagnostics})
    write_json_atomic(output / "trace_summary.json", {"samples": reports})
    return all(row["archive_comparison"]["status"] != "mismatch" for row in reports)
