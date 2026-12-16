"""Read-only access to processed motion windows for PyTorch."""

from operator import index
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from humodiff.data.annotation import CLASS_IDS, interval_length, read_json
from humodiff.data.coordinates import RootFrame
from humodiff.data.loader import ROOT, parse_filename
from humodiff.data.normalization import NormalizationStats
from humodiff.data.representation import NUM_FEATURES, REPRESENTATION_NAME
from humodiff.data.windowing import WindowProvenance, validate_window_config

DEFAULT_PROCESSED_DIR = ROOT / "data/processed/v0.1/local_pose_36_h60_s15"
SPLITS = ("train", "validation")


def _document(directory, filename, expected_type=dict):
    value = read_json(directory / filename, None)
    if not isinstance(value, expected_type):
        raise ValueError(f"Expected {expected_type.__name__} metadata in {directory / filename}")
    return value


def _read_root_frame(record):
    xy, yaw = record["initial_xy"], record["initial_yaw"]
    if (
        not isinstance(xy, list) or len(xy) != 2
        or any(type(value) not in (int, float) or not np.isfinite(value) for value in (*xy, yaw))
        or abs(yaw) > np.pi
    ):
        raise ValueError("RootFrame requires finite initial XY and yaw in [-pi, pi]")
    return RootFrame(tuple(xy), yaw)


class MotionDataset(Dataset):
    """Yields (motion, class_id). Use provenance_at(index) for source metadata."""

    def __init__(self, directory=DEFAULT_PROCESSED_DIR, split="train"):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}, expected one of {SPLITS}")
        self.directory = Path(directory)
        self.split = split
        self.preprocessing = _document(self.directory, "preprocessing.json")
        self.split_manifest = _document(self.directory, "split_manifest.json")

        try:
            config = self.preprocessing
            if (
                config["schema_version"] != 1 or config["representation"] != REPRESENTATION_NAME
                or config["class_mapping"] != CLASS_IDS
                or any(type(value) is not int for value in config["class_mapping"].values())
                or config["motion_dtype"] != "float32" or config["label_dtype"] != "int64"
            ):
                raise ValueError("Invalid processed representation, class mapping or dtype metadata")
            self.horizon, self.stride = config["window"]["horizon"], config["window"]["stride"]
            validate_window_config(self.horizon, self.stride)
            self.fps = config["fps"]
            if type(self.fps) is not int or self.fps <= 0:
                raise ValueError("FPS must be a positive integer")
            self._motion = np.load(self.directory / f"{split}_motion.npy", mmap_mode="r", allow_pickle=False)
            self._labels = np.load(self.directory / f"{split}_labels.npy", mmap_mode="r", allow_pickle=False)
            self._validate_arrays()
            self.normalization = self._read_normalization()
            self.provenance = self._read_provenance()
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError(f"Invalid {split} processed dataset metadata: {error}") from error

    def _validate_arrays(self):
        motion, labels = self._motion, self._labels
        if (
            motion.ndim != 3 or motion.shape[1:] != (self.horizon, NUM_FEATURES)
            or not len(motion) or motion.dtype != np.float32
        ):
            raise ValueError(f"Expected non-empty float32 motion of shape (N, {self.horizon}, {NUM_FEATURES})")
        if labels.shape != (len(motion),) or labels.dtype != np.int64:
            raise ValueError("Expected one int64 class label per motion window")
        if not np.isin(labels, list(CLASS_IDS.values())).all():
            raise ValueError("Class labels contain an unknown class ID")
        if not np.isfinite(motion).all():
            raise ValueError("Motion contains non-finite values")

    def _read_normalization(self):
        document = _document(self.directory, "normalization.json")
        stats = NormalizationStats.from_dict(document)
        train_labels = self._labels if self.split == "train" else np.load(
            self.directory / "train_labels.npy", mmap_mode="r", allow_pickle=False,
        )
        if (
            document["fit_split"] != "train" or type(document["ddof"]) is not int or document["ddof"] != 0
            or stats.frame_count != len(train_labels) * self.horizon
            or stats.min_std != self.preprocessing["normalization"]["min_std"]
            or not np.array_equal(document["scale"], stats.scale)
            or document["constant_feature_indices"] != np.flatnonzero(stats.constant_mask).tolist()
        ):
            raise ValueError("Normalization metadata disagrees with the training fit or scale policy")
        return stats

    def _read_provenance(self):
        records = _document(self.directory, f"{self.split}_provenance.json", list)
        if len(records) != len(self):
            raise ValueError("Expected one provenance record per motion window")
        if (
            self.split_manifest["split_unit"] != "subject"
            or self.split_manifest["source_manifest_sha256"] != self.preprocessing["source_manifest_sha256"]
        ):
            raise ValueError("Split and preprocessing manifests disagree")
        membership = self.split_manifest["splits"][self.split]
        if membership["subjects"] != sorted(self.preprocessing["split"][f"{self.split}_subjects"]):
            raise ValueError(f"Subject assignment disagrees with the {self.split} split manifest")
        subjects, sources, segments = (set(membership[key]) for key in ("subjects", "source_files", "segment_ids"))
        source_meta = self.preprocessing["source_csvs"]
        provenance, seen_windows, segment_tags = [], set(), {}

        for sample, item in enumerate(records):
            try:
                row = WindowProvenance(**{**item, "root_frame": _read_root_frame(item["root_frame"])})
                tags = (row.source_file, row.subject, row.class_id)
                if (
                    row.split != self.split or row.segment_id not in segments or row.source_file not in sources
                    or type(row.subject) is not int or row.subject not in subjects
                    or parse_filename(row.source_file)["subject"] != row.subject
                    or type(row.class_id) is not int or row.class_id != self._labels[sample]
                    or segment_tags.setdefault(row.segment_id, tags) != tags
                ):
                    raise ValueError("Segment, source, split, subject or class metadata mismatch")
                if interval_length(row.start_frame, row.end_frame, source_meta[row.source_file]["frames"]) != self.horizon:
                    raise ValueError("Source interval length differs from the horizon")
                key = (row.source_file, row.start_frame)
                if key in seen_windows:
                    raise ValueError("Duplicate source window")
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Invalid {self.split} provenance at sample {sample}: {error}") from error
            seen_windows.add(key)
            provenance.append(row)
        return tuple(provenance)

    @property
    def labels(self):
        """Return a copy of the split labels for sampling or filtering."""
        return torch.from_numpy(self._labels.copy())

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, sample):
        sample = index(sample)
        # PyTorch tensors may be mutated by callers, so copy the read-only mmap slice.
        return torch.from_numpy(self._motion[sample].copy()), torch.tensor(int(self._labels[sample]), dtype=torch.int64)

    def provenance_at(self, sample):
        """Return the frozen source interval and RootFrame for a split index."""
        return self.provenance[index(sample)]
