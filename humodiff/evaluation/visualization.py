"""Headless plotting for the Lesson 4.9 diagnostics."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from humodiff.data.normalization import denormalize
from humodiff.data.representation import load_representation_config
from humodiff.evaluation.common import experiment_title, rms
from humodiff.models.analytical_skip import VANILLA_MLP

COLORS = {"generated": "#ad4e35", "train": "#156284", "validation": "#34916d",
          "zero": "#6b7280", "identity": "#b36a17", "gaussian": "#34916d", "mlp": "#156284"}
ROOT_PLOT_STEPS = (1000, 750, 500, 250, 100, 0)
ESTIMATE_PLOT_STEPS = (1000, 750, 500, 250, 100, 1)
JOINTS = (
    ("Left hip pitch", "left_hip_pitch_joint"),
    ("Right hip pitch", "right_hip_pitch_joint"),
    ("Left knee", "left_knee_joint"),
    ("Right knee", "right_knee_joint"),
    ("Left ankle pitch", "left_ankle_pitch_joint"),
    ("Left shoulder pitch", "left_shoulder_pitch_joint"),
)


def feature_axes(representation=None):
    config = load_representation_config() if representation is None else representation
    groups = config["feature_groups"]
    joint_start = groups["joint_angles"]["columns"][0]
    order = config["joint_names"]
    return [
        ("Root X", groups["root_xy"]["columns"][0], "m"),
        ("Root Z", groups["root_z"]["columns"][0], "m"),
        *((label, joint_start + order.index(name), "rad") for label, name in JOINTS),
    ]


def save_plot(fig, path):
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def _style(axis):
    axis.grid(alpha=0.2)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def baseline_plot(path, rows, title="DDPM sampling"):
    source_order = ("train", "validation", "generated")
    metrics = (
        ("normalized_rms", "Normalized RMS"),
        ("root_xy_displacement_m", "Root XY displacement (m)"),
        ("joint_velocity_max_rad_s", "Peak joint speed (rad/s)"),
        ("joint_acceleration_max_rad_s2", "Peak joint acceleration (rad/s²)"),
        ("raw_quaternion_norm_mean", "Mean raw quaternion norm"),
        ("root_linear_speed_max_m_s", "Peak root speed (m/s)"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for axis, (field, axis_title) in zip(axes.flat, metrics, strict=True):
        inputs, labels = [], []
        for source in source_order:
            values = [row[field] for row in rows if row["source"] == source and row[field] is not None]
            if values:
                inputs.append(values)
                labels.append(source)
        if inputs:
            boxes = axis.boxplot(inputs, patch_artist=True)
            for box, source in zip(boxes["boxes"], labels, strict=True):
                box.set_facecolor(COLORS[source])
                box.set_alpha(0.45)
            axis.set_xticks(range(1, len(labels) + 1), labels=labels)
        axis.set(title=axis_title, yscale="symlog")
        _style(axis)
    fig.suptitle(f"{title} · generated and real-window distributions")
    save_plot(fig, path)


def oracle_plot(path, original, restored, fps, reference, title="DDPM scheduler"):
    features = feature_axes()
    volume = np.arange(len(original)) / fps
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
    for axis, (name, index, unit) in zip(axes.flat, features, strict=True):
        axis.plot(volume, original[:, index], label="Known clean", linewidth=2.5, alpha=0.55)
        axis.plot(volume, restored[:, index], "--", label="Oracle reconstruction", linewidth=1.1)
        axis.set(title=name, ylabel=unit)
        _style(axis)
    fig.supxlabel("Motion time (s)")
    fig.suptitle(f"{title} · Oracle reconstruction · validation window {reference['validation_index']}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    save_plot(fig, path)


def _overlay(path, snapshots, steps, prefix, title, features, fps, compare_final=False):
    final = snapshots["x_t_0"]
    time = np.arange(len(final)) / fps
    step_label = "Current x_t" if prefix == "x_t" else "Estimated x0_hat"
    entries = [(step, snapshots[f"{prefix}_{step}"]) for step in steps if f"{prefix}_{step}" in snapshots]
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.83, len(entries)))
    for axis, (label, index, _) in zip(axes.flat, features, strict=True):
        for (step, motion), color in zip(entries, colors, strict=True):
            if step != 0:
                axis.plot(time, motion[:, index], color=color, label=f"t={step}", linewidth=1.05)
        if compare_final or any(step == 0 for step, _ in entries):
            axis.plot(time, final[:, index], color="#ad4e35", linewidth=2, label="Final x_0")
        axis.set(title=label, ylabel="Normalized")
        _style(axis)
    fig.supxlabel("Motion time (s)")
    fig.suptitle(f"{step_label} evolution · {title}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=7)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    save_plot(fig, path)


def _contact_sheet(path, snapshots, title, features, fps):
    steps = [step for step in ROOT_PLOT_STEPS if f"x_t_{step}" in snapshots]
    chosen = [row for row in features if row[0] in ("Root X", "Root Z", "Left hip pitch", "Left knee")]
    time = np.arange(len(snapshots["x_t_0"])) / fps
    fig, axes = plt.subplots(4, len(steps), figsize=(14, 8), sharex=True, sharey="row",
                             squeeze=False, layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.83, len(steps)))
    for row, (label, index, _) in enumerate(chosen):
        for col, (step, color) in enumerate(zip(steps, colors, strict=True)):
            axis = axes[row, col]
            axis.plot(time, snapshots[f"x_t_{step}"][:, index],
                      color="#ad4e35" if step == 0 else color, linewidth=1.3)
            if row == 0:
                axis.set_title(f"t={step}")
            if col == 0:
                axis.set_ylabel(f"{label}\nNormalized")
            _style(axis)
    fig.supxlabel("Motion time (s)")
    fig.suptitle(f"Reverse snapshot contact sheet · {title}")
    save_plot(fig, path)


def _physical_comparison(path, title, features, fps, generated, references, zoom=False):
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
    time = np.arange(len(generated)) / fps
    overflow = False
    for axis, (label, index, units) in zip(axes.flat, features, strict=True):
        ref_values = np.concatenate([motion[:, index] for motion, _ in references.values()])
        low, high = float(ref_values.min()), float(ref_values.max())
        padding = max(0.08 * (high - low), 0.01)
        values = generated[:, index]
        overflow |= bool(values.min() < low - padding or values.max() > high + padding)
        axis.plot(time, values, label="Generated", color=COLORS["generated"])
        for split, (motion, ref) in references.items():
            axis.plot(np.arange(len(motion)) / fps, motion[:, index], color=COLORS[split],
                      label=f"{split}[{ref['index']}] {ref['segment_id']}", linewidth=1.4)
        if zoom:
            axis.set_ylim(low - padding, high + padding)
        axis.set(title=label, ylabel=units)
        _style(axis)
    caption = "Reference-scale zoom · full generated range in physical_comparison.png" if zoom else "Full physical range"
    fig.supxlabel("Motion time (s)")
    fig.suptitle(f"{caption} · {title}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    save_plot(fig, path)
    return overflow


def trace_plots(folder, rows, snapshots, metadata, references, normalized_references, normalization):
    features, fps = feature_axes(), metadata["fps"]
    experiment = metadata.get("experiment_title") or experiment_title(
        metadata.get("architecture", VANILLA_MLP), metadata["checkpoint"],
    )
    title = f"{metadata['class']} seed {metadata['seed']} · {experiment} · {metadata['representation']}"
    if "x_t_0" in snapshots:
        _overlay(folder / "denoising_evolution.png", snapshots, ROOT_PLOT_STEPS, "x_t", title, features, fps)
        _overlay(folder / "clean_estimate_evolution.png", snapshots, ESTIMATE_PLOT_STEPS, "x0_hat",
                 title, features, fps, compare_final=True)
        _contact_sheet(folder / "reverse_contact_sheet.png", snapshots, title, features, fps)
        generated = denormalize(snapshots["x_t_0"], normalization)
        overflow = _physical_comparison(folder / "physical_comparison.png", title, features, fps, generated, references)
        if overflow or metadata.get("architecture") is not None:
            _physical_comparison(folder / "physical_comparison_reference_zoom.png", title, features, fps,
                                 generated, references, zoom=True)

    fig, axes = plt.subplots(2, 4, figsize=(15, 6), layout="constrained")
    quantities = (
        ("x_t_rms", "x_t RMS"), ("x_t_max_abs", "x_t max abs"), ("epsilon_rms", "Predicted epsilon RMS"),
        ("x0_hat_rms", "Estimated x0_hat RMS"), ("update_rms", "Reverse update RMS"),
        ("analytical_rms", "Analytical branch RMS"), ("residual_rms", "Learned residual RMS"),
    )
    for axis, (key, label) in zip(axes.flat, (*quantities, ("", "")), strict=True):
        present = [row for row in rows if row.get(key) is not None]
        if not present:
            axis.axis("off")
            continue
        axis.plot([row["t"] for row in present], [row[key] for row in present], color="#156284")
        if key in ("x_t_rms", "x_t_max_abs", "x0_hat_rms"):
            for split, array in normalized_references.items():
                value = float(np.max(np.abs(array))) if key == "x_t_max_abs" else rms(array)
                axis.axhline(value, linestyle="--", color=COLORS[split], label=f"{split} reference")
            axis.legend(fontsize=7)
        axis.set(title=label, xlabel="Reverse timestep t", xlim=(rows[0]["t"], 0), yscale="symlog")
        _style(axis)
    fig.suptitle(f"Reverse statistics · {title}")
    save_plot(fig, folder / "global_denoising_statistics.png")


def timestep_plot(path, rows, title="MLP"):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    t = [row["t"] for row in rows]
    axes[0, 0].plot(t, [row["mse"] for row in rows], "-o", label="Overall")
    axes[0, 0].plot(t, [row["macro_mse"] for row in rows], "--", label="Macro")
    axes[0, 0].legend()
    axes[0, 0].set_title("Epsilon MSE")
    for name in rows[0]["per_class_mse"]:
        axes[0, 1].plot(t, [row["per_class_mse"][name] for row in rows], label=name)
    axes[0, 1].legend()
    axes[0, 1].set_title("Per-class epsilon MSE")
    axes[1, 0].plot(t, [row["x0_mse"] for row in rows], "-o")
    axes[1, 0].set(title="Estimated x0 MSE", yscale="symlog")
    for key, label in (("predicted_epsilon_rms", "Predicted"), ("target_epsilon_rms", "Target")):
        axes[1, 1].plot(t, [row[key] for row in rows], label=label)
    axes[1, 1].legend()
    axes[1, 1].set_title("Epsilon RMS")
    for axis in axes.flat:
        axis.set_xlabel("Fixed diffusion timestep t")
        _style(axis)
    fig.suptitle(f"{title} · fixed-timestep validation diagnostics")
    save_plot(fig, path)


def predictor_plot(path, fixed, random_report, title="MLP"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for name in fixed[0]["predictors"]:
        axes[0].plot([row["t"] for row in fixed], [row["predictors"][name]["macro_mse"] for row in fixed],
                     label=name, color=COLORS[name])
    names = list(random_report)
    labels = [name if name != "mlp" else "experiment" for name in names]
    axes[1].bar(labels, [random_report[name]["macro_mse"] for name in names], color=[COLORS[name] for name in names])
    axes[0].set(title="Fixed-timestep validation", xlabel="Diffusion timestep t", ylabel="Macro epsilon MSE")
    axes[1].set(title="Random-timestep validation replay", ylabel="Macro epsilon MSE")
    axes[0].legend()
    for axis in axes:
        _style(axis)
    fig.suptitle(f"{title} · matched forward-noised validation inputs")
    save_plot(fig, path)


def subspace_plots(output, report):
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    rank = report["rank"]
    axis.plot(np.arange(1, len(rank["singular_values"]) + 1), rank["singular_values"])
    axis.axhline(rank["tolerance"], linestyle="--", label="Rank tolerance")
    axis.legend()
    axis.set(title=f"Final linear weight spectrum · numerical rank {rank['rank']}", xlabel="Singular value index",
             ylabel="Singular value", yscale="symlog")
    fig.suptitle(report.get("experiment_title", "MLP"))
    _style(axis)
    save_plot(fig, output / "singular_values.png")

    noise = report["noise_projection"]
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    names = ["Empirical affine floor", "Additional in-span", "Observed MLP MSE", "Population affine floor"]
    values = [noise["empirical_affine_floor"], noise["additional_in_span_mse"], noise["observed_mse"],
              rank["population_affine_mse_floor"]]
    if values[-1] is None:
        names.pop()
        values.pop()
    axis.bar(names, values, color=["#ad4e35", "#34916d", "#156284", "#8b7280"])
    axis.tick_params(axis="x", rotation=15)
    axis.set(ylabel="Epsilon MSE", title=f"Affine error decomposition · {noise.get('fit_target', 'epsilon')}")
    fig.suptitle(report.get("experiment_title", "MLP"))
    _style(axis)
    save_plot(fig, output / "noise_projection_analysis.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for trace in report["reverse_traces"]:
        rows = trace["timesteps"]
        steps = [row["t"] for row in rows]
        label = f"{trace['class']} / {trace['seed']}"
        line, = axes[0].plot(steps, [row["outside_rms"] for row in rows], label=label)
        axes[0].plot(steps, [row["inside_rms"] for row in rows], "--", color=line.get_color())
        axes[1].plot(steps, [row["outside_energy_ratio"] for row in rows], label=label)
    for axis in axes:
        axis.invert_xaxis()
        axis.set_xlabel("Reverse timestep t")
        axis.legend(fontsize=7)
        _style(axis)
    axes[0].set(title="Outside RMS (solid) and inside RMS (dashed)", yscale="symlog", ylabel="Normalized RMS")
    axes[1].set(title="Outside output-span energy", ylabel="Fraction of total energy", ylim=(0, 1.05))
    fig.suptitle(report.get("experiment_title", "MLP"))
    save_plot(fig, output / "reverse_subspace_energy.png")


def class_difference_plot(path, matched, reverse, title):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    pairs = sorted({row["pair"] for row in matched})
    for pair in pairs:
        rows = sorted((row for row in matched if row["pair"] == pair), key=lambda row: row["t"])
        line, = axes[0].plot([row["t"] for row in rows], [row["epsilon_difference_rms"] for row in rows],
                             label=f"{pair} total")
        if rows and rows[0]["residual_difference_rms"] is not None:
            axes[0].plot([row["t"] for row in rows], [row["residual_difference_rms"] for row in rows],
                         "--", color=line.get_color(), label=f"{pair} residual")
    for seed, pair in sorted({(row["seed"], row["pair"]) for row in reverse}):
        rows = sorted((row for row in reverse if (row["seed"], row["pair"]) == (seed, pair)),
                      key=lambda row: row["t"], reverse=True)
        axes[1].plot([row["t"] for row in rows], [row["distance_rms"] for row in rows], label=f"{pair} · {seed}")
    axes[0].set(title="Same forward-noised input", xlabel="Timestep", ylabel="Prediction difference RMS")
    axes[1].set(title="Free-running reverse snapshots", xlabel="Reverse timestep", ylabel="State difference RMS")
    axes[1].invert_xaxis()
    for axis in axes:
        axis.set_yscale("symlog", linthresh=1e-3)
        if axis.lines:
            axis.legend(fontsize=6)
        _style(axis)
    fig.suptitle(title)
    save_plot(fig, path)
