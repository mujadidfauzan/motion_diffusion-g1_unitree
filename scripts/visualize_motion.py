import argparse
from pathlib import Path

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
        default="dance1_subject1.csv",
    )

    args = parser.parse_args()

    config = load_config()

    path = ROOT / config["path"] / args.file

    motion = load_motion(path)

    time = np.arange(len(motion)) / config["fps"]

    root = motion[:, :3]
    joints = np.rad2deg(motion[:, 7:])

    names = config["joint_names"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Root trajectory
    ax = axes[0, 0]

    ax.plot(root[:, 0], root[:, 1])

    ax.scatter(root[0, 0], root[0, 1], label="Start", color="green")

    ax.scatter(root[-1, 0], root[-1, 1], label="End", color="red")

    ax.set_title("Root XY Trajectory")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    ax.legend()

    # Root height
    ax = axes[0, 1]

    ax.plot(time, root[:, 2])

    ax.set_title("Root Height")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Height (m)")

    # Lower body
    ax = axes[1, 0]

    for i in [0, 3, 6, 9]:
        ax.plot(time, joints[:, i], label=names[i])

    ax.set_title("Lower Body Joint Angles")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.legend(fontsize=8)

    # Upper body
    ax = axes[1, 1]

    for i in [15, 18, 22, 25]:
        ax.plot(time, joints[:, i], label=names[i])

    ax.set_title("Upper Body Joint Angles")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(alpha=0.3)

    fig.suptitle(args.file)
    fig.tight_layout()

    output = ROOT / "results/dataset"
    output.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output / f"{Path(args.file).stem}.png",
        dpi=150,
    )

    plt.show()


if __name__ == "__main__":
    main()
