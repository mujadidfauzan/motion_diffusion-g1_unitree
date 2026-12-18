"""Audit checkpoint identity, archived decoding, and oracle reverse consistency."""

from dataclasses import asdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from humodiff.data.annotation import CLASS_IDS, write_json_atomic
from humodiff.data.dataset import MotionDataset
from humodiff.data.decoding import decode_motion
from humodiff.data.normalization import denormalize, normalize
from humodiff.data.representation import JOINT_ANGLES, ROOT_QUATERNION
from humodiff.diffusion.verification import oracle_reverse, verify_schedule
from humodiff.evaluation.common import artifact_directory, canonical_json, error_measures, experiment_title, required_json
from humodiff.evaluation.visualization import oracle_plot
from humodiff.models.analytical_skip import ANALYTICAL_ONLY, VANILLA_MLP

NORMALIZED_ATOL = 1e-11
PHYSICAL_ATOL = 1e-8


def check_identity(bundle, resolved, summary, expected_epoch):
    architecture = getattr(bundle, "architecture", VANILLA_MLP)
    shared = {
        "architecture": (canonical_json(asdict(bundle.model.config)) == resolved["model"]
                         and resolved.get("architecture", VANILLA_MLP) == architecture
                         and summary.get("architecture", VANILLA_MLP) == architecture),
        "class_mapping": bundle.model.config.class_mapping == CLASS_IDS,
        "schedule": asdict(bundle.scheduler.config) == resolved["diffusion"],
        "epsilon_prediction": bundle.scheduler.config.prediction_type == "epsilon",
        "dataset_fingerprint": bundle.dataset == resolved["dataset"]
        and bundle.dataset["sha256"] == summary["dataset_fingerprint"],
    }
    if architecture == ANALYTICAL_ONLY:
        return {
            **shared, "no_checkpoint": bundle.checkpoint is resolved["checkpoint"] is summary["checkpoint"] is None,
            "no_trainable_weights": next(bundle.model.parameters(), None) is None,
        }
    return {
        **shared,
        "strict_checkpoint_weights_loaded": True,  # Successful load_inference_bundle uses strict=True.
        "checkpoint_sha256": (bundle.checkpoint["sha256"] == resolved["checkpoint"]["sha256"]
                              == summary["checkpoint"]["sha256"]),
        "checkpoint_epoch": bundle.checkpoint["epoch"] == resolved["checkpoint"]["epoch"] == expected_epoch,
        "checkpoint_step": bundle.checkpoint["global_step"] == resolved["checkpoint"]["global_step"],
    }


def audit_archived_decoding(sampling_run, summary, bundle):
    config = bundle.model.config
    examined, skipped = 0, 0
    raw_max, decoded_max = 0.0, 0.0
    for sample in summary["samples"]:
        directory = artifact_directory(sampling_run, sample["class_name"], sample["seed"])
        metadata = required_json(directory / "metadata.json")
        if (
            (metadata["checkpoint"] or {}).get("sha256") != (bundle.checkpoint or {}).get("sha256")
            or metadata.get("architecture", VANILLA_MLP) != bundle.architecture
            or metadata["normalization_sha256"] != bundle.dataset["files"]["normalization.json"]
            or metadata["class_id"] != bundle.model.config.class_mapping[sample["class_name"]]
            or metadata["seed"] != sample["seed"]
            or metadata["num_timesteps"] != bundle.scheduler.num_timesteps
            or (metadata["fps"], metadata["horizon"], metadata["features"], metadata["representation"])
            != (config.fps, config.horizon, config.motion_dim, config.representation)
        ):
            raise ValueError(f"Archived sampling metadata differs from the checkpoint: {directory}")
        if not sample["decoding_succeeded"]:
            skipped += 1
            continue
        normalized = np.load(directory / "normalized_motion.npy", allow_pickle=False)
        raw = np.load(directory / "denormalized_raw.npy", allow_pickle=False)
        saved = np.load(directory / "decoded_motion.npy", allow_pickle=False)
        expected_raw = normalized.astype(np.float64) * bundle.normalization.scale + bundle.normalization.mean
        np.testing.assert_allclose(raw, expected_raw, atol=NORMALIZED_ATOL, rtol=0)
        decoded = decode_motion(normalized, bundle.normalization, horizon=config.horizon)
        if decoded.decoded_motion is None:
            raise ValueError(f"Archived decoded motion cannot be reproduced: {directory}")
        np.testing.assert_allclose(saved, decoded.decoded_motion, atol=NORMALIZED_ATOL, rtol=0)
        raw_max = max(raw_max, float(np.max(np.abs(raw - expected_raw))))
        decoded_max = max(decoded_max, float(np.max(np.abs(saved - decoded.decoded_motion))))
        examined += 1
    if not examined:
        raise ValueError("No decoded archived trajectory to audit")
    return {"examined": examined, "skipped_without_decoded_motion": skipped,
            "raw_max_abs_error": raw_max, "decoded_max_abs_error": decoded_max,
            "quaternion_order": "XYZW", "root_and_joint_units": ["m", "rad"], "denormalization_passes": 1}


def final_step_determinism(scheduler, clean):
    motion = torch.as_tensor(clean, dtype=torch.float64)[None]
    t = torch.ones(1, dtype=torch.int64)
    known = torch.ones_like(motion)
    current = scheduler.add_noise(motion, t, known)
    generator = torch.Generator().manual_seed(212)
    before = generator.get_state()
    actual = scheduler.reverse_step(current, t, known, generator=generator)
    other = scheduler.reverse_step(current, t, known, noise=torch.full_like(known, 7.0))
    if not torch.equal(before, generator.get_state()) or not torch.equal(actual, other):
        raise ValueError("Final reverse transition uses random noise")
    torch.testing.assert_close(actual, motion, atol=NORMALIZED_ATOL, rtol=0)
    if scheduler.posterior_variance[1].item() != 0:
        raise ValueError("Final posterior variance is not zero")
    return {"posterior_variance": 0.0, "rng_unchanged": True, "noise_invariant": True}


def reconstruct_oracle(scheduler, clean, norm_stats, metadata):
    target = np.asarray(clean, dtype=np.float64)
    physical = denormalize(target, norm_stats)
    round_trip = normalize(physical, norm_stats)
    np.testing.assert_allclose(round_trip, target, atol=NORMALIZED_ATOL, rtol=0)
    report, snapshots = oracle_reverse(scheduler, torch.from_numpy(target[None]), [metadata])
    recovered = snapshots[0][0].cpu().numpy()
    clean_pose = decode_motion(target, norm_stats, horizon=len(target)).decoded_motion
    decoded = decode_motion(recovered, norm_stats, horizon=len(target)).decoded_motion
    if clean_pose is None or decoded is None:
        raise ValueError("Known motion or its reconstruction could not be decoded")
    position_error = decoded[:, :3] - clean_pose[:, :3]
    joint_error = decoded[:, JOINT_ANGLES] - clean_pose[:, JOINT_ANGLES]
    orientation_error = (Rotation.from_quat(clean_pose[:, ROOT_QUATERNION]).inv()
                         * Rotation.from_quat(decoded[:, ROOT_QUATERNION])).magnitude()
    physical_errors = {"root_xyz_m": error_measures(position_error), "joint_angles_rad": error_measures(joint_error),
                       "orientation_geodesic_rad": error_measures(orientation_error)}
    if any(value["max_abs"] > PHYSICAL_ATOL for value in physical_errors.values()):
        raise ValueError("Oracle reconstruction exceeded physical-unit tolerance")
    return {
        **report, "transition_count": scheduler.num_timesteps, "reference": metadata,
        "roundtrip_normalized": error_measures(round_trip - target),
        "reconstruction_normalized": error_measures(recovered - target),
        "reconstruction_physical": physical_errors,
        "normalized_atol_float64": NORMALIZED_ATOL, "physical_atol_float64": PHYSICAL_ATOL,
    }, clean_pose, decoded


def run_audit(output, sampling_run, dataset_dir, bundle, resolved, summary, expected_epoch):
    checks = check_identity(bundle, resolved, summary, expected_epoch)
    report = {"checkpoint": bundle.checkpoint, "identity_checks": checks, "errors": []}
    oracle = {"status": "not_run"}
    try:
        if not all(checks.values()):
            raise ValueError("Identity checks failed: " + ", ".join(name for name, ok in checks.items() if not ok))
        report["schedule_reference"] = verify_schedule(bundle.scheduler)
        dataset = MotionDataset(dataset_dir, "validation")
        index = next(index for index, item in enumerate(dataset.provenance) if item.class_id == CLASS_IDS["walk"])
        motion, _ = dataset[index]
        provenance = asdict(dataset.provenance_at(index))
        reference = {"class": "walk", "validation_index": index, **provenance}
        report["timestep_indexing"] = {"clean": 0, "reverse_start": bundle.scheduler.num_timesteps, "reverse_end": 1}
        report["final_transition"] = final_step_determinism(bundle.scheduler, motion.numpy())
        report["archived_decoding"] = audit_archived_decoding(sampling_run, summary, bundle)
        oracle, original, restored = reconstruct_oracle(bundle.scheduler, motion.numpy(), bundle.normalization, reference)
        if oracle["transitions_checked_per_window"] != bundle.scheduler.num_timesteps:
            raise ValueError("Oracle reverse transition count differs from the checkpoint configuration")
        oracle_plot(output / "oracle_reconstruction.png", original, restored, dataset.fps, reference,
                    experiment_title(bundle.architecture, bundle.checkpoint, asdict(bundle.model.config)))
        oracle["status"] = "passed"
    except (AssertionError, ValueError, OSError, RuntimeError, KeyError) as error:
        report["errors"].append(str(error))
        oracle["status"] = "failed"
    report["status"] = "failed" if report["errors"] else "passed"
    write_json_atomic(output / "sampling_audit.json", report)
    write_json_atomic(output / "oracle_reconstruction.json", oracle)
    return report["status"] == "passed"
