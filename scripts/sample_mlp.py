"""Generate seeded Walk, Jump, and Run trajectories from a trusted local MLP checkpoint."""

import argparse
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch
import yaml

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR
from humodiff.data.decoding import DecodeResult, decode_motion
from humodiff.data.loader import ROOT
from humodiff.data.motion_validity import motion_validity_report
from humodiff.diffusion.sampling import (
    DEFAULT_SAMPLING_CONFIG, SAMPLING_DIR, SamplingError, load_analytical_bundle, load_inference_bundle,
    load_sampling_config, sample_ddpm,
)
from humodiff.models.analytical_skip import ANALYTICAL_ONLY
from humodiff.simulation.joint_mapping import JointMapping
from humodiff.simulation.robot import load_robot
from humodiff.training.config import new_run_directory, resolve_device
from humodiff.training.reproducibility import environment_info


def save_sample(directory, config, bundle, mapping, device, name, seed, analytical_cache):
    class_id = CLASS_IDS[name]
    identity = f"{name}/seed_{seed:04d}"
    cached = analytical_cache.get(seed)
    reused_from = None if cached is None else cached[0]

    def progress(done, total, elapsed):
        if done % 100 == 0 or done == total:
            print(f"  {identity}  {done}/{total}  {elapsed:.1f}s", flush=True)

    if cached is None:
        print(f"Sampling {identity}: {config.num_timesteps} reverse transitions on {device}", flush=True)
        start = perf_counter()
        first_nonfinite = None
        try:
            normalized = sample_ddpm(bundle.model, bundle.scheduler, class_id, seed, device, progress)[0].cpu().numpy()
        except SamplingError as error:
            normalized = None
            first_nonfinite = error.step if error.nonfinite else None
            result = DecodeResult(None, None, (
                {"code": "reverse_transition_failed", "timestep": error.step, "message": str(error)},
            ))
        elapsed = perf_counter() - start
        if normalized is not None:
            result = decode_motion(normalized, bundle.normalization, horizon=config.horizon)
        if bundle.architecture == ANALYTICAL_ONLY:
            analytical_cache[seed] = (identity, normalized, result, first_nonfinite)
    else:
        _, normalized, result, first_nonfinite = cached
        elapsed = 0.0
    report = motion_validity_report(
        normalized, result, horizon=config.horizon, fps=config.fps, mapping=mapping, elapsed_seconds=elapsed,
    )
    report["first_nonfinite_timestep"] = first_nonfinite
    folder = directory / identity
    folder.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for filename, motion in (
        ("normalized_motion.npy", normalized),
        ("denormalized_raw.npy", result.denormalized_raw),
        ("decoded_motion.npy", result.decoded_motion),
    ):
        if motion is not None:
            np.save(folder / filename, motion, allow_pickle=False)
            artifacts[filename] = filename

    metadata = {
        "class_name": name, "class_id": class_id, "seed": seed, "checkpoint": bundle.checkpoint,
        "architecture": bundle.architecture, "reused_from": reused_from,
        "dataset_fingerprint": bundle.dataset["sha256"], "normalization_sha256": bundle.dataset["files"]["normalization.json"],
        "sampler": config.sampler, "num_timesteps": config.num_timesteps, "device": str(device),
        "fps": config.fps, "horizon": config.horizon, "features": config.features, "representation": config.representation,
        "world_placement": "Identity world placement. Use generated XY, absolute Z, and XYZW orientation as decoded.",
        "sampling_elapsed_seconds": elapsed, "artifacts": artifacts,
    }
    write_json_atomic(folder / "metadata.json", metadata)
    write_json_atomic(folder / "validity_report.json", report)
    status = report["status"]
    print(f"  {identity}: {status}, {len(report['kinematic_warnings'])} kinematic warnings", flush=True)
    return {
        "class_name": name, "class_id": class_id, "seed": seed, "path": identity,
        "status": status, "generated": normalized is not None,
        "decoding_succeeded": report["decoding_succeeded"], "playback_allowed": report["playback_allowed"],
        "failed_stage": report["failed_stage"], "sampling_elapsed_seconds": elapsed,
        "first_nonfinite_timestep": first_nonfinite, "reused_from": reused_from,
        "numeric_error_count": len(report["numerical_errors"]),
        "kinematic_warning_count": len(report["kinematic_warnings"]),
    }


def write_summary(directory, config, bundle, samples, status):
    by_class = {}
    for name in config.classes:
        rows = [sample for sample in samples if sample["class_name"] == name]
        by_class[name] = {
            "requested": len(config.seeds),
            "generated": sum(sample["generated"] for sample in rows),
            "decoded": sum(sample["decoding_succeeded"] for sample in rows),
            "playable": sum(sample["playback_allowed"] for sample in rows),
            "numerical_failures": sum(sample["status"] == "numerical_failure" for sample in rows),
            "with_kinematic_warnings": sum(sample["kinematic_warning_count"] > 0 for sample in rows),
        }
    totals = {key: sum(row[key] for row in by_class.values()) for key in next(iter(by_class.values()))}
    write_json_atomic(directory / "summary.json", {
        "status": status, "checkpoint": bundle.checkpoint, "dataset_fingerprint": bundle.dataset["sha256"],
        "architecture": bundle.architecture, "class_conditioned": bundle.architecture != ANALYTICAL_ONLY,
        "independent_draws_requested": len(config.seeds) if bundle.architecture == ANALYTICAL_ONLY else totals["requested"],
        "classes": list(config.classes), "seeds": list(config.seeds), **totals,
        "by_class": by_class, "samples": samples,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SAMPLING_CONFIG)
    predictor = parser.add_mutually_exclusive_group()
    predictor.add_argument("--checkpoint", type=Path, help="Trusted local HUMODIFF training checkpoint")
    predictor.add_argument("--analytical-only", action="store_true", help="Use the parameter-free Gaussian control")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--device", help="cpu, cuda, or cuda:N")
    parser.add_argument("--run-id", required=True, help="New output directory name")
    parser.add_argument("--class", dest="classes", nargs="+", choices=(*CLASS_IDS, "all"),
                        help="A class, several classes separated by spaces, or all")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    if args.classes and "all" in args.classes and args.classes != ["all"]:
        parser.error("--class all must be given by itself")

    try:
        config = load_sampling_config(args.config)
        classes = tuple(CLASS_IDS) if args.classes == ["all"] else tuple(args.classes or config.classes)
        pick_seeds = (args.seed,) if args.seed is not None else tuple(args.seeds or config.seeds)
        checkpoint_path = str(args.checkpoint) if args.checkpoint is not None else config.checkpoint
        config = replace(config, device=config.device if args.device is None else args.device,
                         classes=classes, seeds=pick_seeds, checkpoint=None if args.analytical_only else checkpoint_path)
        directory = SAMPLING_DIR / args.run_id
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f"Run already exists at {directory}. Choose a new --run-id")
        device = resolve_device(config.device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        if args.analytical_only:
            bundle = load_analytical_bundle(args.dataset, config)
        else:
            if config.checkpoint is None:
                raise ValueError("Supply --checkpoint or select --analytical-only")
            checkpoint = args.checkpoint if args.checkpoint is not None else ROOT / config.checkpoint
            bundle = load_inference_bundle(checkpoint, args.dataset, config, device)
        robot, _ = load_robot()
        mapping = JointMapping(robot)
        directory = new_run_directory(SAMPLING_DIR, args.run_id)
        write_json_atomic(directory / "resolved_config.json", {
            "sampling": {**asdict(config), "device": str(device)},
            "model": asdict(bundle.model.config), "diffusion": asdict(bundle.scheduler.config),
            "checkpoint": bundle.checkpoint, "dataset": bundle.dataset,
            "architecture": bundle.architecture,
            "trainable_parameters": sum(p.numel() for p in bundle.model.parameters() if p.requires_grad),
        })
        write_json_atomic(directory / "environment.json", environment_info(device))
        samples = []
        analytical_cache = {}
        write_summary(directory, config, bundle, samples, "running")
        try:
            for name in config.classes:
                for seed in config.seeds:
                    samples.append(save_sample(directory, config, bundle, mapping, device, name, seed, analytical_cache))
                    write_summary(directory, config, bundle, samples, "running")
        except (Exception, KeyboardInterrupt) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            write_summary(directory, config, bundle, samples, status)
            raise
        failed = any(sample["status"] == "numerical_failure" for sample in samples)
        write_summary(directory, config, bundle, samples,
                      "completed_with_numerical_failures" if failed else "completed")
        print(f"Summary: {directory / 'summary.json'}")
        return int(failed)
    except KeyboardInterrupt:
        print("Sampling interrupted. Completed sample reports remain in the run directory.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, yaml.YAMLError, mujoco.FatalError) as error:
        print(f"Sampling failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
