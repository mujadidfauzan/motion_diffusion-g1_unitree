"""Run one manual HUMODIFF sampling diagnostic stage."""

import argparse
import re
import sys
from pathlib import Path

import mujoco
import torch
import yaml

from humodiff.data.annotation import CLASS_IDS, lock_annotation_directory, write_json_atomic
from humodiff.data.loader import ROOT
from humodiff.diffusion import DiffusionConfig
from humodiff.diffusion.sampling import SAMPLING_DIR, load_analytical_bundle, load_inference_bundle
from humodiff.evaluation.baseline_evaluation import evaluate_baseline
from humodiff.evaluation.class_sensitivity import evaluate_class_sensitivity
from humodiff.evaluation.common import DEFAULT_CONFIG, OUTPUT_ROOT, check_selection, load_config, required_json, sampling_records, stage_output
from humodiff.evaluation.denoising_trace import run_traces
from humodiff.evaluation.failure_analysis import consolidate
from humodiff.evaluation.sampling_audit import run_audit
from humodiff.evaluation.subspace_analysis import run_subspace
from humodiff.evaluation.timestep_analysis import compare_predictors, fixed_timestep_analysis, training_validation_protocol
from humodiff.models.analytical_skip import ANALYTICAL_ONLY, VANILLA_MLP
from humodiff.training.config import new_run_directory, resolve_device
from humodiff.training.reproducibility import environment_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sampling-run", help="Use the checkpoint, epoch and seeds from this sampling run")
    commands = parser.add_subparsers(dest="stage", required=True)
    for name, text in (
        ("baseline", "Aggregate archived Lesson 4.8 outputs"),
        ("audit", "Audit the checkpoint and run oracle reverse diffusion"),
        ("timesteps", "Compare predictors on matched fixed-timestep inputs"),
        ("predictors", "Summarize matched fixed inputs and replay training validation"),
        ("subspace", "Measure output rank, affine error, and reverse amplification"),
        ("classes", "Compare class labels on matched inputs and reverse trajectories"),
        ("consolidate", "Combine stage reports into failure analysis"),
    ):
        commands.add_parser(name, help=text)
    trace = commands.add_parser("trace", help="Trace the original sampler and plot its trajectories")
    trace.add_argument("--classes", nargs="+", choices=CLASS_IDS)
    trace.add_argument("--seeds", nargs="+", type=int)
    trace.add_argument("--divergence-thresholds", nargs="+", type=float, default=(10, 100, 1000))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("Use a simple run ID containing letters, digits, _, - or .")
    if args.sampling_run and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.sampling_run):
        parser.error("Use a simple sampling run ID containing letters, digits, _, - or .")

    try:
        config = load_config(args.config)
        archive_run = SAMPLING_DIR / args.sampling_run if args.sampling_run else ROOT / config["sampling_run"]
        sampling, resolved, summary = sampling_records(archive_run)
        architecture = resolved.get("architecture", VANILLA_MLP)
        if args.sampling_run:
            config.update(sampling_run=str(archive_run.relative_to(ROOT)), checkpoint=sampling.checkpoint,
                          expected_epoch=(resolved["checkpoint"] or {}).get("epoch"),
                          trace_classes=list(sampling.classes), trace_seeds=list(sampling.seeds))
        checkpoint = ROOT / config["checkpoint"] if config["checkpoint"] else None
        training_run = checkpoint.parent.parent if checkpoint is not None else None
        dataset_dir = ROOT / config["dataset"]
        if (architecture == ANALYTICAL_ONLY) != (checkpoint is None):
            raise ValueError("Sampling archive and evaluation checkpoint disagree")
        run = OUTPUT_ROOT / args.run_id
        if run.is_symlink():
            raise ValueError("An evaluation run requires a regular directory")
        if not run.exists():
            if args.stage != "baseline":
                raise ValueError("Create the evaluation run with the baseline stage")
            run = new_run_directory(OUTPUT_ROOT, args.run_id)
        device = resolve_device(config["device"])
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        expected_config = {"evaluation": config, "sampling_checkpoint": resolved["checkpoint"],
                           "sampling_dataset_fingerprint": resolved["dataset"]["sha256"]}
        success = True
        with lock_annotation_directory(run):
            record = run / "resolved_config.json"
            if not record.exists() and args.stage == "baseline":
                write_json_atomic(record, expected_config)
                write_json_atomic(run / "environment.json", environment_info(device))
            if required_json(record) != expected_config:
                raise ValueError("Run configuration changed. Choose a new run ID for the changed inputs.")
            folder = {"trace": "denoising", "timesteps": "timestep_analysis", "predictors": "predictor_comparison",
                      "subspace": "subspace_analysis", "classes": "class_sensitivity",
                      "consolidate": "failure_analysis"}.get(args.stage, args.stage)
            with stage_output(run, folder) as output:
                if args.stage == "baseline":
                    evaluate_baseline(output, archive_run, dataset_dir, sampling, resolved, summary)
                elif args.stage == "consolidate":
                    consolidate(run, output)
                else:
                    if checkpoint is None:
                        bundle = load_analytical_bundle(dataset_dir, sampling, DiffusionConfig(**resolved["diffusion"]))
                    else:
                        bundle = load_inference_bundle(checkpoint, dataset_dir, sampling, device,
                                                       expected_architecture=architecture)
                    if bundle.dataset != resolved["dataset"]:
                        raise ValueError("The diagnostic dataset differs from the archived sampling dataset")
                    if args.stage == "audit":
                        success = run_audit(output, archive_run, dataset_dir, bundle, resolved, summary,
                                            config["expected_epoch"])
                    else:
                        identity = bundle.checkpoint or {}
                        if (identity.get("epoch") != config["expected_epoch"]
                                or identity.get("sha256") != (resolved["checkpoint"] or {}).get("sha256")):
                            raise ValueError("The diagnostic checkpoint differs from the archived sampling checkpoint")
                        if args.stage == "trace":
                            classes = args.classes or config["trace_classes"]
                            seeds = args.seeds or config["trace_seeds"]
                            check_selection(classes, seeds)
                            if set(classes) - set(sampling.classes) or set(seeds) - set(sampling.seeds):
                                raise ValueError("Trace classes and seeds must exist in the sampling archive")
                            success = run_traces(output, dataset_dir, archive_run, bundle, classes, seeds,
                                                 config["trace_timesteps"], device, args.divergence_thresholds)
                        elif args.stage == "timesteps":
                            batch_size, _, _, _ = training_validation_protocol(training_run, bundle)
                            fixed_timestep_analysis(output, bundle, dataset_dir, device, batch_size,
                                                    config["diagnostic_seed"], config["fixed_timesteps"],
                                                    config["noise_realizations"])
                        elif args.stage == "predictors":
                            compare_predictors(output, run / "timestep_analysis", training_run, bundle, dataset_dir, device)
                        elif args.stage == "subspace":
                            if architecture == ANALYTICAL_ONLY:
                                raise ValueError("Analytical-only control has no learned output subspace")
                            run_subspace(output, run / "denoising", training_run, bundle, dataset_dir, device)
                        elif args.stage == "classes":
                            batch_size, _, _, _ = training_validation_protocol(training_run, bundle)
                            evaluate_class_sensitivity(output, run / "denoising", archive_run, bundle,
                                                       dataset_dir, device, config, batch_size)
        print(f"{args.stage} {'completed' if success else 'recorded issues'}: {run / folder}")
        return 0 if success else 1
    except (OSError, ValueError, AssertionError, RuntimeError, KeyError, TypeError,
            StopIteration, FloatingPointError, yaml.YAMLError, mujoco.FatalError) as error:
        print(f"Evaluation stage failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
