"""Generate publication figures from saved arrays and diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator

from .parameter_sets import CLASSES

PARAM_LABELS = (r"$\kappa$", r"$\beta$", r"$\gamma$", r"$\alpha$", r"$\sigma_N$", r"$\sigma_V$")
OBS_LABELS = ("Mispricing", "Returns", "Log-price", "Log-value")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#A24688", "#846100", "#46536C", "#BC5571")
MARKERS = ("o", "s", "^", "D", "P", "X", "v")
RANK = np.arange(1, 7)


def save(fig, destination, name):
    fig.savefig(destination / f"{name}.pdf")
    fig.savefig(destination / f"{name}.png", dpi=260)
    plt.close(fig)


def log_axis(axis, normalized, label=True):
    axis.set_yscale("log")
    axis.set_xticks(RANK)
    axis.grid(axis="y", alpha=0.25, which="major")
    axis.yaxis.set_major_locator(LogLocator(numticks=6))
    if normalized:
        axis.set_ylim(top=1.6)
    if label:
        axis.set_xlabel("Eigenvalue rank")


def positive(values):
    return np.where(values > 0, values, np.nan)


def grid(count, height=3.0):
    cols = min(count, 4)
    fig, axes = plt.subplots(1, cols, figsize=(3.42 * cols, height),
                             layout="constrained", squeeze=False)
    return fig, axes.ravel()


def representatives(entries):
    return [next(entry for entry in entries if entry["asset_class"] == name)
            for name in CLASSES if any(entry["asset_class"] == name for entry in entries)]


def spectrum_figure(data, entries, destination):
    groups = [name for name in CLASSES if any(e["asset_class"] == name for e in entries)]
    fig, axes = grid(len(groups), 3.8)
    for axis, group in zip(axes, groups):
        members = [entry for entry in entries if entry["asset_class"] == group]
        for i, entry in enumerate(members):
            with np.load(data / entry["file"]) as result:
                values = result["mean_normalized_eigenvalues"][0, 0]
            axis.plot(RANK, positive(values), marker=MARKERS[i], color=COLORS[i], lw=1.15,
                      label=entry["asset"], markersize=4.2)
        axis.set_title(group, loc="left")
        log_axis(axis, True)
        axis.legend(frameon=False, loc="lower left", fontsize=7, ncols=2)
    axes[0].set_ylabel(r"$\lambda_i / \lambda_1$")
    save(fig, destination, "figure_1_paper_spectra")


def heatmap(axis, values, rank_labels=RANK):
    img = axis.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                      interpolation="nearest")
    axis.set_xticks(np.arange(len(rank_labels)), rank_labels)
    axis.set_yticks(np.arange(len(PARAM_LABELS)), PARAM_LABELS)
    return img


def composition_figures(data, entries, destination):
    preferred = next((e for e in entries if e["asset_class"] == "Stock indices"), entries[0])
    with np.load(data / preferred["file"]) as result:
        vectors, values = result["eigenvectors"][:, ::-1], result["eigenvalues"][::-1]
    fig, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    width = 0.125
    for param, label in enumerate(PARAM_LABELS):
        axis.bar(RANK + (param - 2.5) * width, vectors[param], width, color=COLORS[param],
                 label=label, linewidth=0.35, edgecolor="#2A2A2A")
    axis.axhline(0, color="0.35", lw=0.7)
    axis.set_xticks(RANK, [f"{value:.2e}" for value in values])
    axis.set(xlabel="Eigenvalue (increasing order)", ylabel="Signed coefficient", ylim=(-1.05, 1.05))
    axis.set_title(preferred["asset_class"], loc="left")
    axis.legend(frameon=False, ncols=6, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, destination, "figure_2a_paper_index_composition")

    fig, axes = grid(len(entries), 3.4)
    for axis, entry in zip(axes, entries):
        with np.load(data / entry["file"]) as result:
            img = heatmap(axis, result["eigenvectors"])
        axis.set_title(entry["asset_class"], loc="left")
        axis.set_xlabel("Eigenvalue rank")
    fig.colorbar(img, ax=list(axes), label="Signed coefficient", shrink=0.8)
    save(fig, destination, "figure_2b_paper_class_heatmaps")


def step_id(result, step):
    return np.where((result["methods"] == "centered") & (result["steps"] == step))[0].item()


def seed_figure(data, entries, step, destination):
    fig, axes = grid(len(entries), 3.4)
    for axis, entry in zip(axes, entries):
        with np.load(data / entry["file"]) as result:
            index = step_id(result, step)
            seed_values = result["seed_normalized_eigenvalues"][:, index, 0]
            average = result["mean_normalized_eigenvalues"][index, 0]
        for values in seed_values:
            axis.plot(RANK, positive(values), color="#8EA3B5", alpha=0.45, lw=0.85)
        axis.plot(RANK, positive(average), color=COLORS[0], marker="o", markersize=4, lw=1.8)
        axis.set_title(entry["asset"], loc="left")
        log_axis(axis, True)
    axes[0].set_ylabel(r"$\lambda_i / \lambda_1$")
    handles = [
        Line2D([], [], color=COLORS[0], marker="o", label="Mean Hessian"),
        Line2D([], [], color="#8EA3B5", label="Individual seeds"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)
    save(fig, destination, "figure_3_seed_robustness")


def step_figure(data, entries, destination):
    with (data / "differentiation_diagnostics.csv").open(newline="", encoding="utf-8") as file:
        diagnostics = [row for row in csv.DictReader(file) if row["comparison"] == "tangent"
                       and row["observable"] == "mispricing"]
    total = len(entries)
    fig, axes = plt.subplots(2, total, figsize=(3.42 * total, 5.3), layout="constrained",
                             squeeze=False, gridspec_kw={"height_ratios": [1.35, 1]})
    for column, entry in enumerate(entries):
        axis, angles = axes[:, column]
        symbol = entry["asset"]
        with np.load(data / entry["file"]) as result:
            steps = result["steps"]
            values = result["mean_normalized_eigenvalues"][:, 0]
            methods = result["methods"]
        for index, (method, step) in enumerate(zip(methods, steps)):
            color = COLORS[index % len(COLORS)]
            label = f"h = {step:g}" if method == "centered" else "Tangent"
            style = "--" if method == "tangent" else "-"
            axis.plot(RANK, positive(values[index]), marker=MARKERS[index % len(MARKERS)],
                      markersize=3.5, color=color, linestyle=style, label=label)
            rows = [r for r in diagnostics if r["asset"] == symbol and float(r["step"]) == step]
            for row in rows:
                lo, hi = int(row["first_rank"]), int(row["last_rank"])
                angles.plot([lo, hi], [float(row["max_angle_deg"])] * 2, color=color,
                            marker=MARKERS[index % len(MARKERS)], markersize=3.5)
        axis.set_title(symbol, loc="left")
        log_axis(axis, True, label=False)
        angles.set(xlabel="Eigenvalue rank", xticks=RANK, xlim=(0.75, 6.25))
        angles.set_ylim(bottom=-0.08 * max(angles.get_ylim()[1], 1e-8))
        angles.yaxis.set_major_locator(MaxNLocator(4))
        angles.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel(r"$\lambda_i / \lambda_1$")
    axes[1, 0].set_ylabel("Angle to tangent (°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(5, len(labels)), frameon=False)
    save(fig, destination, "figure_4_step_convergence")


def observable_figures(data, entries, step, destination):
    fig, axes = plt.subplots(2, len(entries), figsize=(3.42 * len(entries), 5.5),
                             layout="constrained", squeeze=False)
    for column, entry in enumerate(entries):
        with np.load(data / entry["file"]) as result:
            mi = step_id(result, step)
            arrays = (result["mean_normalized_eigenvalues"][mi], result["mean_eigenvalues"][mi])
            resolved = result["mean_numerical_rank"][mi]
        for row, spectra in enumerate(arrays):
            axis = axes[row, column]
            for oi, values in enumerate(spectra):
                active = RANK <= resolved[oi]
                axis.plot(RANK, positive(np.where(active, values, np.nan)),
                          marker=MARKERS[oi], color=COLORS[oi], markersize=3.8,
                          label=OBS_LABELS[oi])
                if np.any(~active):
                    axis.scatter(RANK[~active], np.full(np.count_nonzero(~active), 0.045 + oi * 0.025),
                                 marker="v", facecolors="none", edgecolors=COLORS[oi], s=18,
                                 linewidths=0.8, transform=axis.get_xaxis_transform())
            log_axis(axis, row == 0, label=row == 1)
            axis.margins(y=0.14)
        axes[0, column].set_title(entry["asset"], loc="left")
    axes[0, 0].set_ylabel(r"$\lambda_i / \lambda_1$")
    axes[1, 0].set_ylabel(r"$\lambda_i$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="0.35", marker="v", markerfacecolor="none", linestyle=""))
    fig.legend(handles, [*labels, "Zero or unresolved"], loc="outside upper center",
               ncols=5, frameon=False)
    save(fig, destination, "figure_5a_observable_spectra")

    fig, axes = plt.subplots(len(entries), len(OBS_LABELS), figsize=(9.4, 1.6 * len(entries) + 0.6),
                             layout="constrained", squeeze=False)
    for row, entry in enumerate(entries):
        with np.load(data / entry["file"]) as result:
            mi = step_id(result, step)
            directions = result["mean_eigenvectors"][mi]
            resolved = result["mean_numerical_rank"][mi]
        for col, axis in enumerate(axes[row]):
            vectors = directions[col].copy()
            vectors[:, resolved[col]:] = np.nan
            img = heatmap(axis, vectors)
            if row == 0:
                axis.set_title(OBS_LABELS[col])
            if col == 0:
                axis.set_ylabel(entry["asset"])
            if row == len(entries) - 1:
                axis.set_xlabel("Eigenvalue rank")
    fig.colorbar(img, ax=list(axes.flat), label="Signed coefficient", shrink=0.85)
    save(fig, destination, "figure_5b_observable_compositions")


def profile_figures(data, entries, destination):
    for entry in entries:
        with np.load(data / entry["file"]) as result:
            offsets, losses, quadratic = result["offsets"], result["mean_loss"], result["quadratic"]
            names = result["names"]
        fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.8), layout="constrained", sharex=True)
        nonzero = offsets[offsets > 0]
        for index, (axis, name) in enumerate(zip(axes.flat, names)):
            axis.plot(offsets, positive(losses[index]), color=COLORS[0], marker="o", markersize=3.3,
                      label="Trajectory loss")
            axis.plot(offsets, positive(quadratic[index]), color=COLORS[1], linestyle="--",
                      label="Local quadratic")
            axis.set_xscale("symlog", linthresh=nonzero.min())
            axis.set_yscale("log")
            axis.axvline(0, color="0.6", lw=0.7)
            axis.set_title(name, loc="left")
            axis.grid(axis="y", alpha=0.25)
            axis.set_xticks([-nonzero[-1], -nonzero[len(nonzero) // 2], 0,
                             nonzero[len(nonzero) // 2], nonzero[-1]])
            axis.xaxis.set_major_formatter(FormatStrFormatter("%.3g"))
        for axis in axes[:, 0]:
            axis.set_ylabel("Mispricing objective")
        for axis in axes[-1, :]:
            axis.set_xlabel("Signed log-parameter displacement")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, title=entry["asset"], loc="outside upper center",
                   ncols=2, frameon=False)
        save(fig, destination, f"figure_6_profiles_{entry['asset']}")


def plot_results(data, destination):
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "savefig.facecolor": "white", "axes.axisbelow": True,
    })
    entries = {kind: [entry for entry in metadata["files"] if entry["kind"] == kind]
               for kind in ("paper", "class", "baseline", "profiles")}
    step = metadata["config"]["analysis"]["comparison_step"]
    if entries["paper"]:
        spectrum_figure(data, entries["paper"], destination)
        composition_figures(data, entries["class"], destination)
    if "robustness" in metadata["experiments"]:
        sample = representatives(entries["baseline"])
        seed_figure(data, sample, step, destination)
        step_figure(data, sample, destination)
    if "observables" in metadata["experiments"]:
        observable_figures(data, representatives(entries["baseline"]), step, destination)
    if entries["profiles"]:
        profile_figures(data, entries["profiles"], destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to a figures subdirectory of results")
    args = parser.parse_args()
    plot_results(args.results, args.output or args.results / "figures")


if __name__ == "__main__":
    main()
