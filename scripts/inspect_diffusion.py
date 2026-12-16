import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from scipy.stats import norm

from humodiff.data.loader import ROOT
from humodiff.data.representation import JOINT_ANGLES, ROOT_XY, ROOT_Z, load_representation_config
from humodiff.diffusion import DDPMScheduler, load_diffusion_config
from humodiff.diffusion.scheduler import DEFAULT_DIFFUSION_CONFIG
from humodiff.diffusion.verification import SEED, checkpoints, monte_carlo_forward, oracle_reverse, representative_windows

OUTPUT_DIR = ROOT / "results/diffusion/v0.1"


def save(plt, fig, name):
    fig.savefig(OUTPUT_DIR / name, dpi=150)
    plt.close(fig)
    print(OUTPUT_DIR / name)


def plot_schedules(plt, scheduler):
    t = np.arange(scheduler.num_timesteps + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    ax.plot(t, scheduler.betas, color="#1D6191")
    ax.set(title="Linear DDPM noise schedule", xlabel="Diffusion timestep t", ylabel="Beta")
    ax.grid(alpha=0.2)
    save(plt, fig, "beta_schedule.png")

    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    ax.plot(t, scheduler.alpha_bars, label="Cumulative alpha")
    ax.plot(t, scheduler.sqrt_alpha_bars, "--", label="Signal coefficient")
    ax.plot(t, scheduler.sqrt_one_minus_alpha_bars, ":", linewidth=2.3, label="Noise coefficient")
    ax.set(title="Signal and noise across the forward process", xlabel="Diffusion timestep t", ylabel="Coefficient")
    ax.legend()
    ax.grid(alpha=0.2)
    save(plt, fig, "alpha_bar.png")


def feature_groups():
    names = load_representation_config()["joint_names"]
    return (
        (("Root X", ROOT_XY.start), ("Root Z", ROOT_Z.start)),
        (("Left knee", JOINT_ANGLES.start + names.index("left_knee_joint")),
         ("Right hip pitch", JOINT_ANGLES.start + names.index("right_hip_pitch_joint"))),
    )


def plot_forward(plt, scheduler, clean, metadata):
    times = [t for t in checkpoints(scheduler) if t != 1]
    generator = torch.Generator().manual_seed(SEED + 6)
    traces = []
    for t in times:
        traces.append(scheduler.add_noise(clean, torch.full((len(clean),), t), generator=generator))
    groups = feature_groups()
    colors = ("#156284", "#ae5224")
    fig, axes = plt.subplots(2 * len(metadata), len(times), figsize=(16, 10), squeeze=False,
                             sharex=True, layout="constrained")
    for clip, details in enumerate(metadata):
        for group_number, features in enumerate(groups):
            row = clip * 2 + group_number
            cols = [col for _, col in features]
            bounds = torch.stack(traces)[:, clip, :, cols]
            span = float(bounds.max() - bounds.min())
            for i, (t, state) in enumerate(zip(times, traces, strict=True)):
                ax = axes[row, i]
                for (label, col), color in zip(features, colors, strict=True):
                    ax.plot(state[clip, :, col], color=color, linewidth=1.1, label=label)
                ax.set_ylim(float(bounds.min()) - 0.04 * span, float(bounds.max()) + 0.04 * span)
                ax.set_xlim(0, clean.shape[1] - 1)
                ax.grid(alpha=0.2)
                if row == 0:
                    ax.set_title(f"Diffusion t = {t}")
                if i == 0:
                    ax.set_ylabel(f"{details['class'].title()}\n{'Root' if group_number == 0 else 'Joints'}")
                    ax.legend(loc="upper right", fontsize=7)
    fig.suptitle("Forward diffusion on three normalized pilot windows\n"
                 "Each column is an independent closed-form draw from the same clean window")
    fig.supxlabel("Motion frame index")
    save(plt, fig, "forward_diffusion.png")


def plot_distribution(plt, scheduler):
    summary, samples = monte_carlo_forward(scheduler)
    row = summary["checkpoints"][-1]
    combined = np.concatenate(samples)
    bins = np.linspace(combined.min(), combined.max(), 58)
    x = np.linspace(bins[0], bins[-1], 500)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for sample, label, color in zip(samples, ("Iterative chain", "Closed form"), ("#156284", "#ae5224"), strict=True):
        ax.hist(sample, bins=bins, histtype="step", linewidth=1.7, density=True, label=label, color=color)
    ax.plot(x, norm.pdf(x, row["theoretical_mean"], np.sqrt(row["theoretical_variance"])),
            "--", color="#23272f", label="Theoretical Gaussian")
    ax.set(title=f"Independent forward samples at diffusion t = {row['t']}\n"
                 f"Fixed clean scalar = {summary['clean_value']} · {summary['samples_per_method']:,} per method",
           xlabel="Noised scalar value", ylabel="Probability density")
    ax.legend()
    save(plt, fig, "distribution_comparison.png")


def plot_oracle(plt, scheduler, clean, metadata):
    report, snapshots = oracle_reverse(scheduler, clean, metadata)
    fig, axes = plt.subplots(2, len(metadata), figsize=(12, 7), layout="constrained")
    joint_label, joint_col = feature_groups()[1][0]
    for i, record in enumerate(metadata):
        name = record["class"]
        ax = axes[0, i]
        rows = report["checkpoint_errors"]
        display_floor = 1e-17
        ax.plot([row["t"] for row in rows], [max(row["classes"][name]["rmse"], display_floor) for row in rows],
                "-o", markersize=4, color="#156284")
        ax.set(xlabel="Diffusion timestep t (reverse direction)",
               title=f"{name.title()} · validation[{record['index']}]", yscale="log")
        ax.set_xscale("symlog", linthresh=1)
        ticks = [t for t in (0, 1, 10, 100, 1000) if t <= scheduler.num_timesteps]
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.set_xlim(scheduler.num_timesteps * 1.2, 0)
        ax.grid(alpha=0.2)

        ax = axes[1, i]
        for col, label, color in ((ROOT_Z.start, "Root Z", "#156284"), (joint_col, joint_label, "#ae5224")):
            ax.plot(clean[i, :, col], color=color, linewidth=2.6, alpha=0.52, label=f"{label} clean")
            ax.plot(snapshots[0][i, :, col], "--", color=color, linewidth=1.15, label=f"{label} recovered")
        ax.set(xlabel="Motion frame index", xlim=(0, clean.shape[1] - 1))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("RMSE to clean motion (floor 1e−17)")
    axes[1, 0].set_ylabel("Normalized feature value")
    fig.suptitle("Oracle reverse chain · epsilon recomputed from the known clean motion at each step")
    save(plt, fig, "oracle_reverse.png")


def main():
    parser = argparse.ArgumentParser(description="Save headless DDPM schedule and motion plots.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DIFFUSION_CONFIG)
    args = parser.parse_args()
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    try:
        scheduler = DDPMScheduler(load_diffusion_config(args.config))
        clean, metadata = representative_windows()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plot_schedules(plt, scheduler)
        plot_forward(plt, scheduler, clean, metadata)
        plot_distribution(plt, scheduler)
        plot_oracle(plt, scheduler, clean, metadata)
    except (AssertionError, OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Diffusion plotting failed: {error}\n")


if __name__ == "__main__":
    main()
