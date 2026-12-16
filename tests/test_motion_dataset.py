import json
from shutil import copytree

import numpy as np
import pytest
import torch

from humodiff.data.coordinates import RootFrame
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, MotionDataset


@pytest.fixture
def writable_dataset(tmp_path):
    return copytree(DEFAULT_PROCESSED_DIR, tmp_path / "processed")


@pytest.mark.parametrize("split,count", [("train", 460), ("validation", 344)])
def test_motion_dataset_index_and_tensor_contract(split, count):
    dataset = MotionDataset(split=split)
    assert len(dataset) == count
    assert dataset.normalization.frame_count == 460 * 60
    stored = np.load(DEFAULT_PROCESSED_DIR / f"{split}_motion.npy", mmap_mode="r")
    for index in (0, 17, count - 1, -1):
        sample, label = dataset[index]
        assert sample.shape == (60, 36) and sample.dtype == torch.float32
        assert label.shape == () and label.dtype == torch.int64
        assert np.array_equal(sample.numpy(), stored[index])
        provenance = dataset.provenance_at(index)
        assert provenance.class_id == label.item()
        assert provenance.split == split
        assert provenance.end_frame - provenance.start_frame == 60
        assert isinstance(provenance.root_frame, RootFrame)
    with pytest.raises(IndexError):
        dataset[count]
    with pytest.raises(IndexError):
        dataset[-count - 1]
    with pytest.raises(TypeError):
        dataset[1.0]


def test_mutating_return_values_preserves_dataset():
    dataset = MotionDataset()
    original, original_label = dataset[0]
    motion, label = dataset[0]
    motion[:] = -99
    label.fill_(123)
    dataset.labels.fill_(123)
    assert torch.equal(dataset[0][0], original)
    assert torch.equal(dataset[0][1], original_label)
    assert dataset.labels[0] == original_label


@pytest.mark.parametrize("defect", ["count", "shape", "dtype", "label", "nan", "inf"])
def test_rejects_invalid_numpy_arrays(writable_dataset, defect):
    file = writable_dataset / "train_labels.npy" if defect in ("count", "label") else writable_dataset / "train_motion.npy"
    array = np.load(file)
    if defect == "count":
        array = array[:-1]
    elif defect == "shape":
        array = array[..., :-1]
    elif defect == "dtype":
        array = array.astype(np.float64)
    elif defect == "label":
        array[0] = -1
    else:
        array[0, 0, 0] = float(defect)
    np.save(file, array)
    with pytest.raises(ValueError, match="label|float32 motion|non-finite"):
        MotionDataset(writable_dataset)


@pytest.mark.parametrize("field,value", [
    ("subject", 2), ("class_id", 0), ("split", "validation"), ("segment_id", "missing"),
    ("end_frame", 253), ("source_file", "run1_subject2.csv"),
    ("root_frame", {"initial_xy": [0.0, 1.0, 2.0], "initial_yaw": 0.0}),
    ("root_frame", {"initial_xy": [0.0, 1.0], "initial_yaw": float("inf")}),
])
def test_rejects_invalid_provenance(writable_dataset, field, value):
    path = writable_dataset / "train_provenance.json"
    provenance = json.loads(path.read_text())
    provenance[0][field] = value
    path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="provenance at sample 0"):
        MotionDataset(writable_dataset)


def test_rejects_nontraining_normalization_metadata(writable_dataset):
    path = writable_dataset / "normalization.json"
    document = json.loads(path.read_text())
    document["fit_split"] = "train+validation"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Normalization metadata"):
        MotionDataset(writable_dataset, "validation")


def test_rejects_unknown_split():
    with pytest.raises(ValueError, match="Unknown split"):
        MotionDataset(split="test")
