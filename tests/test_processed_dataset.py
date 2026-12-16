import json
from hashlib import sha256
from shutil import copytree

import numpy as np
import pytest

from humodiff.data.dataloader import DataLoaderConfig
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset
from humodiff.data.normalization import denormalize, fit_normalization, normalize
from humodiff.data.processed_verification import verify_processed_dataset
from humodiff.data.representation import ROOT_QUATERNION
from humodiff.data.verification import DEFAULT_MANIFEST, RECONSTRUCTION_TOLERANCE, check_reconstruction, load_verified_segments
from scripts.playback_window import matching_indices, window_motion


def test_actual_dataset_end_to_end():
    before = {p: sha256(p.read_bytes()).hexdigest() for p in DEFAULT_PROCESSED_DIR.iterdir()}
    report = verify_processed_dataset(DEFAULT_PROCESSED_DIR, DEFAULT_MANIFEST, DataLoaderConfig(), epochs=4)
    assert report["status"] == "passed"
    assert report["normalization"]["train_frames"] == 27_600
    assert report["normalization"]["max_refit_mean_error"] == pytest.approx(0, abs=1e-12)
    assert report["normalization"]["max_refit_std_error"] == pytest.approx(0, abs=1e-12)
    for split, count, batches in (("train", 460, 8), ("validation", 344, 6)):
        verified = report["splits"][split]
        assert verified["windows_checked"] == count
        assert verified["batches"]["batches"] == batches
        assert max(verified["world_reconstruction_max_errors"].values()) < RECONSTRUCTION_TOLERANCE
    membership = report["split_manifest"]["splits"]
    for field in ("subjects", "source_files", "segment_ids"):
        assert not set(membership["train"][field]) & set(membership["validation"][field])
    assert {p: sha256(p.read_bytes()).hexdigest() for p in DEFAULT_PROCESSED_DIR.iterdir()} == before


@pytest.mark.parametrize("corruption", ["misaligned_array", "root_frame", "pooled_stats"])
def test_verifier_rejects_silent_corruption(tmp_path, corruption):
    path = copytree(DEFAULT_PROCESSED_DIR, tmp_path / "corrupt")
    if corruption == "misaligned_array":
        motion_file = path / "train_motion.npy"
        motion = np.load(motion_file)
        motion[[0, 1]] = motion[[1, 0]]
        np.save(motion_file, motion)
        error = "exceeded tolerance"
    elif corruption == "root_frame":
        provenance_path = path / "validation_provenance.json"
        rows = json.loads(provenance_path.read_text())
        rows[0]["root_frame"]["initial_xy"][0] += 0.1
        provenance_path.write_text(json.dumps(rows))
        error = "Provenance disagrees"
    else:
        train = MotionDataset(path)
        local = {}
        for split in ("train", "validation"):
            local[split] = denormalize(np.load(path / f"{split}_motion.npy"), train.normalization)
        pooled = fit_normalization(np.concatenate(list(local.values())))
        # Preserve the declared training frame count to test verification against the source motion.
        document = pooled.to_dict()
        document["fit_frame_count"] = train.normalization.frame_count
        (path / "normalization.json").write_text(json.dumps(document))
        for split, motion in local.items():
            np.save(path / f"{split}_motion.npy", normalize(motion, pooled).astype(np.float32))
        error = "disagree with a fit"
    with pytest.raises(ValueError, match=error):
        verify_processed_dataset(path, DEFAULT_MANIFEST, DataLoaderConfig(), epochs=4)


def test_playback_uses_source_motion_and_quaternion_equivalence():
    dataset = MotionDataset(split="validation")
    index = matching_indices(dataset, sample_index=2, class_name="jump")[0]
    assert index == 2
    with pytest.raises(ValueError, match="No window"):
        matching_indices(dataset, sample_index=2, class_name="walk")
    with pytest.raises(ValueError, match="Sample index"):
        matching_indices(dataset, sample_index=len(dataset))
    row = dataset.provenance_at(index)
    _, frozen = load_verified_segments()
    segment, csv = next((segment, csv) for segment, csv in frozen if segment.segment_id == row.segment_id)
    source = csv[row.start_frame - segment.start_frame : row.end_frame - segment.start_frame]
    world = window_motion(dataset, index, "world")
    np.testing.assert_allclose(world[:, :3], source[:, :3], atol=RECONSTRUCTION_TOLERANCE)
    local = window_motion(dataset, index, "local")
    np.testing.assert_allclose(local[0, :2], 0, atol=RECONSTRUCTION_TOLERANCE)
    local[:, ROOT_QUATERNION] *= -1
    errors = check_reconstruction(
        normalize(local, dataset.normalization)[None], [row], dataset.normalization,
        {row.segment_id: segment}, {row.segment_id: csv},
    )
    assert errors["root_orientation_rad"] < RECONSTRUCTION_TOLERANCE
