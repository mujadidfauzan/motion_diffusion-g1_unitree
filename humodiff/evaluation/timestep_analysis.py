"""Matched-input fixed-timestep evaluation and replay of the training validation protocol."""

from dataclasses import asdict
from math import sqrt

import torch
from torch.utils.data import DataLoader

from humodiff.data.annotation import write_json_atomic
from humodiff.data.dataset import MotionDataset
from humodiff.evaluation.analytical_predictor import PREDICTOR_NAMES, predict_all
from humodiff.evaluation.common import experiment_title, required_json, write_csv
from humodiff.evaluation.visualization import predictor_plot, timestep_plot
from humodiff.training.metrics import EpsilonMetrics
from humodiff.training.reproducibility import environment_info, make_generator
from humodiff.training.trainer import make_noisy_batch, squared_error
from humodiff.models import AnalyticalEpsilonPredictor, AnalyticalSkipMLP
from humodiff.training.config import load_training_config

SEED_SPACE = 2**64


def validation_batches(dataset, scheduler, device, batch_size, seed, timestep=None, repeats=1):
    """Yield one shared forward diffusion batch for every predictor."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Noise realizations must be a positive integer")
    if timestep is not None and (type(timestep) is not int or not 1 <= timestep <= scheduler.num_timesteps):
        raise ValueError("Fixed timestep must be inside the diffusion schedule")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        generator=make_generator(torch.device("cpu"), seed), drop_last=False)
    timestep_rng = make_generator(device, seed)
    noise_rng = make_generator(device, (seed + 1) % SEED_SPACE)
    for _ in range(repeats):
        for clean, classes in loader:
            clean, classes = clean.to(device), classes.to(device)
            if timestep is None:
                x_t, t, epsilon = make_noisy_batch(clean, scheduler, timestep_rng, noise_rng)
            else:
                t = torch.full_like(classes, timestep)
                epsilon = torch.randn(clean.shape, dtype=clean.dtype, device=device, generator=noise_rng)
                x_t = scheduler.add_noise(clean, t, epsilon)
            yield clean, classes, x_t, t, epsilon


class PredictorMetrics:
    def __init__(self, class_names, device):
        self.epsilon = EpsilonMetrics(class_names, device)
        self.clean = EpsilonMetrics(class_names, device)
        self.energy = torch.zeros(3, dtype=torch.float64, device=device)

    def update(self, prediction, target, clean_prediction, clean, classes):
        self.epsilon.update(squared_error(prediction, target).flatten(1).sum(1, dtype=torch.float64),
                            classes, target[0].numel())
        self.clean.update(squared_error(clean_prediction, clean).flatten(1).sum(1, dtype=torch.float64),
                          classes, clean[0].numel())
        a, b = prediction.double(), target.double()
        self.energy += torch.stack((a.square().sum(), b.square().sum(), (a * b).sum()))

    def result(self):
        epsilon = self.epsilon.compute(require_all_classes=True)
        generated, target, inner = self.energy.tolist()
        clean_mse = self.clean.compute(require_all_classes=True)["mse"]
        return {
            **epsilon, "epsilon_rmse": sqrt(epsilon["mse"]), "epsilon_macro_rmse": sqrt(epsilon["macro_mse"]),
            "x0_mse": clean_mse, "x0_rmse": sqrt(clean_mse),
            "predicted_epsilon_rms": sqrt(generated / epsilon["elements"]),
            "target_epsilon_rms": sqrt(target / epsilon["elements"]),
            "epsilon_cosine_similarity": inner / sqrt(generated * target) if generated and target else None,
        }


@torch.inference_mode()
def evaluate_predictors(model, scheduler, dataset, device, batch_size, seed, timestep=None, repeats=1):
    metrics = {name: PredictorMetrics(model.config.class_names, device) for name in PREDICTOR_NAMES}
    residual_energy = torch.zeros((), dtype=torch.float64, device=device)
    residual_model = isinstance(model, AnalyticalSkipMLP)
    for clean, classes, x_t, t, epsilon in validation_batches(
        dataset, scheduler, device, batch_size, seed, timestep, repeats,
    ):
        prediction = None
        if residual_model:
            analytical, residual = model.components(x_t, t, classes)
            prediction = analytical + residual
            residual_energy += residual.double().square().sum()
        predictions = predict_all(model, scheduler, x_t, t, classes, prediction=prediction)
        for name, prediction in predictions.items():
            estimated = scheduler.predict_x0(x_t, t, prediction)
            metrics[name].update(prediction, epsilon, estimated, clean, classes)
    result = {name: accumulator.result() for name, accumulator in metrics.items()}
    if residual_model or isinstance(model, AnalyticalEpsilonPredictor):
        learned, control = result["mlp"], result["gaussian"]
        learned.update(
            analytical_branch_rms=control["predicted_epsilon_rms"],
            learned_residual_rms=sqrt(residual_energy.item() / learned["elements"]),
            relative_macro_mse_improvement=(1 - learned["macro_mse"] / control["macro_mse"]
                                            if control["macro_mse"] else None),
        )
    return result


def flatten_metric(row):
    return {**{key: value for key, value in row.items() if key not in ("per_class_mse", "class_counts")},
            **{f"mse_{name}": value for name, value in row["per_class_mse"].items()},
            **{f"count_{name}": value for name, value in row["class_counts"].items()}}


def fixed_timestep_analysis(output, bundle, dataset_dir, device, batch_size, seed, timesteps, repeats):
    if not timesteps or len(set(timesteps)) != len(timesteps):
        raise ValueError("Select distinct fixed diagnostic timesteps")
    dataset = MotionDataset(dataset_dir, "validation")
    fixed = []
    for t in timesteps:
        print(f"Fixed timestep {t} · {repeats} draws/window", flush=True)
        predictors = evaluate_predictors(bundle.model, bundle.scheduler, dataset, device, batch_size, seed, t, repeats)
        fixed.append({"t": t, "predictors": predictors})
    mlp = [{"t": row["t"], **row["predictors"]["mlp"]} for row in fixed]
    protocol = {"name": "fixed_timestep", "seed": seed, "realizations_per_window": repeats, "batch_size": batch_size,
                "device": str(device), "validation_windows": len(dataset), "same_noise_bank_across_timesteps": True,
                "input_distribution": "forward-noised validation windows"}
    identity = {"architecture": bundle.architecture, "checkpoint": bundle.checkpoint}
    write_json_atomic(output / "timestep_analysis.json", {**identity, "protocol": protocol, "rows": mlp})
    write_csv(output / "timestep_analysis.csv", [flatten_metric(row) for row in mlp])
    write_json_atomic(output / "matched_predictors.json", {**identity, "protocol": protocol, "rows": fixed})
    timestep_plot(output / "timestep_analysis.png", mlp, experiment_title(
        bundle.architecture, bundle.checkpoint, asdict(bundle.model.config),
    ))


def training_validation_protocol(training_run, bundle):
    if training_run is None:
        defaults = load_training_config()
        return defaults.batch_size, defaults.validation_seed, {}, None
    resolved = required_json(training_run / "resolved_config.json")
    if resolved["dataset_fingerprint"] != bundle.dataset["sha256"]:
        raise ValueError("Training validation protocol belongs to another dataset")
    if resolved["diffusion"] != asdict(bundle.scheduler.config):
        raise ValueError("Training validation protocol belongs to another diffusion schedule")
    original_env = required_json(training_run / "environment.json")
    rows = required_json(training_run / "metrics.json")
    best = next(row for row in rows if row["epoch"] == bundle.checkpoint["epoch"])
    if abs(best["validation"]["macro_mse"] - bundle.checkpoint["best_val_macro_mse"]) > 1e-9:
        raise ValueError("Logged validation loss is inconsistent with the best checkpoint")
    return resolved["dataloader"]["batch_size"], resolved["training"]["validation_seed"], original_env, best["validation"]


def compare_predictors(output, fixed_directory, training_run, bundle, dataset_dir, device):
    fixed_document = required_json(fixed_directory / "matched_predictors.json")
    fixed = fixed_document["rows"]
    batch_size, seed, original_env, logged = training_validation_protocol(training_run, bundle)
    dataset = MotionDataset(dataset_dir, "validation")
    measured = evaluate_predictors(bundle.model, bundle.scheduler, dataset, device, batch_size, seed)
    current = environment_info(device)
    keys = ("device", "torch", "cuda_build", "gpu_name", "platform", "torch_threads",
            "deterministic_algorithms", "float32_matmul_precision")
    differences = [key for key in keys if original_env and current.get(key) != original_env.get(key)]
    replay = {
        "protocol": "training_random_timestep_replay", "seed": seed, "batch_size": batch_size,
        "window_count": len(dataset), "environment_differences": differences,
        "logged_checkpoint_validation": logged, "predictors": measured,
        "mlp_minus_logged_macro_mse": measured["mlp"]["macro_mse"] - logged["macro_mse"] if logged else None,
    }
    write_json_atomic(output / "predictor_comparison.json", {
        "architecture": bundle.architecture, "checkpoint": bundle.checkpoint,
        "fixed": fixed_document, "random_replay": replay,
    })
    flat = [
        {"protocol": "fixed", "t": row["t"], "predictor": name, **flatten_metric(data)}
        for row in fixed for name, data in row["predictors"].items()
    ]
    flat.extend({"protocol": "random_replay", "t": None, "predictor": name, **flatten_metric(data)}
                for name, data in measured.items())
    write_csv(output / "predictor_comparison.csv", flat)
    predictor_plot(output / "predictor_comparison.png", fixed, measured, experiment_title(
        bundle.architecture, bundle.checkpoint, asdict(bundle.model.config),
    ))
