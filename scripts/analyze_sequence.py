import argparse

import matplotlib.pyplot as plt
import numpy as np

from humodiff.data.loader import (
    ROOT,
    load_config,
    load_motion,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--file",
        default="fallAndGetUp1_subject1.csv",
    )

    args = parser.parse_args()

    config = load_config()
    fps = config["fps"]

    path = ROOT / config["path"] / args.file
    motion = load_motion(path)

    t = np.arange(len(motion)) / fps

    root = motion[:, :3]
    joints = motion[:, 7:]

    root_speed = np.linalg.norm(
        np.diff(root[:, :2], axis=0) * fps,
        axis=1,
    )

    joint_velocity = np.diff(joints, axis=0) * fps

    intensity = np.sqrt(np.mean(joint_velocity**2, axis=1))

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(16, 8),
        sharex=True,
    )

    axes[0].plot(t, root[:, 2])
    axes[0].set_ylabel("Height (m)")
    axes[0].set_title("Root Height")

    axes[1].plot(t[1:], root_speed)
    axes[1].set_ylabel("Speed (m/s)")
    axes[1].set_title("Root Horizontal Speed")

    axes[2].plot(t[1:], intensity)
    axes[2].set_ylabel("RMS (rad/s)")
    axes[2].set_title("Joint Motion Intensity")
    axes[2].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle(args.file)
    fig.tight_layout()

    output = ROOT / "results/dataset/sequences"
    output.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output / f"{path.stem}.png",
        dpi=150,
    )

    plt.show()


if __name__ == "__main__":
    main()
