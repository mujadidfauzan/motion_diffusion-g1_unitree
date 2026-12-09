import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/dataset"


def main():

    report = json.loads((OUTPUT / "statistical_analysis.json").read_text())

    categories = report["categories"]
    joints = report["joint_statistics"]

    names = list(categories)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Category frame distribution
    axes[0, 0].bar(
        names,
        [categories[n]["frames"] for n in names],
    )

    axes[0, 0].set_title("Frames per Category")
    axes[0, 0].set_ylabel("Frames")

    # Training windows
    axes[0, 1].bar(
        names,
        [categories[n]["windows"] for n in names],
    )

    axes[0, 1].set_title("Potential Training Windows")

    # Motion duration
    axes[1, 0].hist(
        report["motion_durations"],
        bins=15,
    )

    axes[1, 0].set_title("Motion Duration Distribution")
    axes[1, 0].set_xlabel("Duration (s)")

    # Joint velocity
    joint_names = list(joints)

    axes[1, 1].barh(
        joint_names,
        [joints[n]["velocity_p95"] for n in joint_names],
    )

    axes[1, 1].set_title("Joint Velocity P95")
    axes[1, 1].set_xlabel("Velocity (rad/s)")
    axes[1, 1].tick_params(axis="y", labelsize=7)

    for ax in axes[0]:
        ax.tick_params(axis="x", labelrotation=35)

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "dataset_statistics.png",
        dpi=150,
    )

    plt.show()


if __name__ == "__main__":
    main()
