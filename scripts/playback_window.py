import argparse
from pathlib import Path

import mujoco
import numpy as np

from humodiff.data.annotation import CLASS_IDS
from humodiff.data.coordinates import local_to_world
from humodiff.data.dataset import DEFAULT_PROCESSED_DIR, SPLITS, MotionDataset
from humodiff.data.loader import ROOT
from humodiff.data.normalization import denormalize
from humodiff.simulation.playback import MotionPlayer, play_sequence


def matching_indices(dataset, sample_index=None, class_name=None):
    """The sample index is zero-based within the split, even with a class filter."""
    if sample_index is not None and not 0 <= sample_index < len(dataset):
        raise ValueError(f"Sample index must be in [0, {len(dataset)})")
    indices = range(len(dataset)) if sample_index is None else (sample_index,)
    class_id = None if class_name is None else CLASS_IDS[class_name]
    selected = [index for index in indices if class_id is None or dataset.provenance_at(index).class_id == class_id]
    if not selected:
        raise ValueError("No window matches the sample and class selection")
    return selected


def window_motion(dataset, sample_index, space):
    motion, _ = dataset[sample_index]
    local = denormalize(motion.numpy(), dataset.normalization)
    if space == "local":
        return local
    if space == "world":
        return local_to_world(local, dataset.provenance_at(sample_index).root_frame)
    raise ValueError(f"Unknown playback space: {space}")


def describe_window(dataset, sample_index):
    row = dataset.provenance_at(sample_index)
    name = next(name for name, class_id in CLASS_IDS.items() if class_id == row.class_id)
    return (f"{dataset.split}[{sample_index}] | {name} ({row.class_id}) | {row.segment_id} | "
            f"{row.source_file} [{row.start_frame}, {row.end_frame}) | "
            f"{dataset.horizon / dataset.fps:.2f} s")


def save_contact_sheet(clips, spaces, caption, fps, path):
    """Render evenly spaced poses using the same MuJoCo mapping as live playback."""
    import matplotlib.pyplot as plt

    player = MotionPlayer(clips[0], fps=fps)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 2.9, 135, -12
    frame_indices = np.linspace(0, len(clips[0]) - 1, 5, dtype=int)
    figure, axes = plt.subplots(len(clips), len(frame_indices), figsize=(14, 3 * len(clips)), squeeze=False)
    try:
        with mujoco.Renderer(player.model, height=320, width=400) as renderer:
            for row, (clip, space) in enumerate(zip(clips, spaces, strict=True)):
                player.set_motion(clip)
                for axis, frame in zip(axes[row], frame_indices, strict=True):
                    player.set_frame(frame)
                    camera.lookat[:] = (*clip[frame, :2], 0.60)
                    renderer.update_scene(player.data, camera=camera)
                    axis.imshow(renderer.render())
                    axis.set_title(f"{space} · {frame / fps:.2f} s")
                    axis.axis("off")
        figure.suptitle(caption)
        figure.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=125)
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Inspect and play denormalized processed windows in MuJoCo.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--class", dest="class_name", choices=CLASS_IDS)
    parser.add_argument("--index", type=int, help="Zero-based index in the chosen split")
    parser.add_argument("--space", choices=("local", "world", "both"), default="local")
    parser.add_argument("--speed", type=float, default=1.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List matching window metadata")
    mode.add_argument("--contact-sheet", type=Path, help="Save sampled MuJoCo frames as an image")
    args = parser.parse_args()
    try:
        if not np.isfinite(args.speed) or args.speed <= 0:
            raise ValueError("Speed must be positive and finite")
        dataset = MotionDataset(args.dataset, args.split)
        indices = matching_indices(dataset, args.index, args.class_name)
        if args.list:
            for index in indices:
                print(describe_window(dataset, index))
            return
        index = indices[0]
        spaces = ("local", "world") if args.space == "both" else (args.space,)
        clips = [window_motion(dataset, index, space) for space in spaces]
        caption = describe_window(dataset, index)
        if args.contact_sheet:
            path = args.contact_sheet.resolve()
            if dataset.directory.resolve() in path.parents or (ROOT / "data").resolve() in path.parents:
                raise ValueError("Write contact sheets outside dataset and annotation directories")
            save_contact_sheet(clips, spaces, caption, dataset.fps, path)
            print(f"{caption}\nKinematic poses saved to {path}")
            return
        play_sequence(clips, [f"{caption} | {space}" for space in spaces], dataset.fps, args.speed)
    except (OSError, TypeError, ValueError, KeyError, mujoco.FatalError) as error:
        parser.exit(1, f"Window playback failed: {error}\n")


if __name__ == "__main__":
    main()
