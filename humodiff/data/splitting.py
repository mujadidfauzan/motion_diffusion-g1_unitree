"""Deterministic subject grouping of frozen motion segments."""

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.loader import parse_filename


def _subject_set(subjects, split):
    if not subjects or any(type(subject) is not int or subject < 1 for subject in subjects):
        raise ValueError(f"{split} requires positive integer subject IDs")
    unique = set(subjects)
    if len(unique) != len(subjects):
        raise ValueError(f"Duplicate subject IDs in {split}")
    return unique


def split_segments(segments, train_subjects, validation_subjects):
    """Assign every segment to train or validation before extracting windows."""
    assigned = {
        "train": _subject_set(train_subjects, "train"),
        "validation": _subject_set(validation_subjects, "validation"),
    }
    shared = assigned["train"] & assigned["validation"]
    if shared:
        raise ValueError(f"Subjects overlap between train and validation: {sorted(shared)}")

    ordered = sorted(segments, key=lambda s: (s.source_file, s.start_frame, s.segment_id))
    present = {s.subject for s in ordered}
    configured = assigned["train"] | assigned["validation"]
    if present != configured:
        raise ValueError(
            f"Subject assignment does not match the manifest. "
            f"Unassigned: {sorted(present - configured)}. Absent: {sorted(configured - present)}."
        )

    splits = {"train": [], "validation": []}
    seen_ids, file_splits = set(), {}
    for segment in ordered:
        split = "train" if segment.subject in assigned["train"] else "validation"
        if segment.segment_id in seen_ids:
            raise ValueError(f"Duplicate segment ID: {segment.segment_id}")
        seen_ids.add(segment.segment_id)
        if file_splits.setdefault(segment.source_file, split) != split:
            raise ValueError(f"Source CSV overlaps between splits: {segment.source_file}")
        if segment.class_name not in CLASS_IDS or CLASS_IDS[segment.class_name] != segment.class_id:
            raise ValueError(f"Invalid class mapping for {segment.segment_id}")
        source = parse_filename(segment.source_file)
        if (segment.subject, segment.motion_id) != (source["subject"], source["motion_id"]):
            raise ValueError(f"Source metadata does not match {segment.source_file}")
        splits[split].append(segment)

    for split, items in splits.items():
        missing = set(CLASS_IDS) - {s.class_name for s in items}
        if missing:
            raise ValueError(f"{split} is missing classes: {', '.join(sorted(missing))}")
    return splits


def make_split_manifest(splits, source_manifest_sha256):
    """Record membership and shared recording takes using source names."""
    members, takes = {}, {}
    for split, segments in splits.items():
        members[split] = {
            "subjects": sorted({s.subject for s in segments}),
            "source_files": sorted({s.source_file for s in segments}),
            "segment_ids": [s.segment_id for s in segments],
        }
        takes[split] = {label: set() for label in CLASS_IDS}
        for segment in segments:
            source = parse_filename(segment.source_file)
            takes[split][segment.class_name].add(f"{source['category']}{source['motion_id']}")

    return {
        "source_manifest_sha256": source_manifest_sha256,
        "split_unit": "subject",
        "splits": members,
        "shared_source_takes_by_class": {
            label: sorted(takes["train"][label] & takes["validation"][label])
            for label in CLASS_IDS
        },
    }
