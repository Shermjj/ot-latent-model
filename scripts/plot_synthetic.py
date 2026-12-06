import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

REPO = Path(__file__).resolve().parents[1]
METHODS = {
    "local_pca": ("Local PCA", "#666666", "s"),
    "pullback_pca": ("Pullback PCA", "#d18a00", "D"),
    "jacobian_svd": ("Jacobian-SVD", "#aa4499", "^"),
    "mmls": ("MMLS", "#228833", "v"),
    "fsm": ("Ours", "#0072b2", "o"),
}
CURVES = {
    "circle_r3": "Circle in R³",
    "wavy_ring_r2": "Wavy ring",
    "sphere_great_circle": "Circle on S²",
    "torus_coordinate": "Torus coord.",
    "torus_mixed_12": "Torus mixed",
}
PDF_METADATA = {"CreationDate": None, "ModDate": None}


def load_summary(results, study):
    return pd.read_csv(Path(results) / study / "summary.csv", dtype={"condition": str})


def y_limits(frame):
    """Include all saved intervals, including negative Student-t endpoints."""
    low = min(0.0, frame["low"].min())
    high = frame["high"].max()
    margin = 0.065 * (high - low)
    return low - margin, high + margin


def draw_panel(ax, frame, x, limits, title, *, compact=False):
    """Plot the saved means and intervals with filled method markers."""
    assert not frame.duplicated([x, "method"]).any()
    for method, (_, color, marker) in METHODS.items():
        points = frame[frame.method == method].sort_values(x)
        if points.empty:
            continue
        errors = np.array([points["mean"] - points.low, points.high - points["mean"]])
        assert np.isfinite(errors).all() and (errors >= -1e-12).all()
        ax.errorbar(
            points[x],
            points["mean"],
            yerr=np.maximum(errors, 0),
            color=color,
            marker=marker,
            markerfacecolor=color,
            markersize=2.8 if compact else 3.6,
            markeredgewidth=0.5,
            linewidth=1.2 if method == "fsm" else 0.9,
            elinewidth=0.5,
            capsize=1.6,
            capthick=0.5,
            zorder=4 if method == "fsm" else 3,
        )
    ax.set_ylim(*limits)
    ax.set_title(title, loc="left", fontsize=7.2 if compact else 8.5, pad=6)
    ax.grid(False, which="both", axis="both")
    ax.spines[:].set_visible(True)
    ax.spines[:].set_color("#555555")
    ax.spines[:].set_linewidth(0.6)
    ax.tick_params(labelsize=6.7 if compact else 8, length=2.5, width=0.6, pad=2.5)
    if frame.metric.eq("normalized_set_rms").all():
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10], min_n_ticks=5))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    if x == "count":
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
    elif x == "dimension":
        ax.set_xticks([1, 2, 3, 4, 5])
    else:
        ax.set_xticks([0.2, 0.4, 0.6, 0.8] if compact else [0.2, 0.4, 0.6, 0.8, 1.0])
    ax.margins(x=0.07)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO / "experiments", help="Folder holding the study tables")
    parser.add_argument("--output", type=Path, default=REPO / "figures/synthetic")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ["circle2d", "curves", "spheres"]:
        frame = load_summary(args.results, "synthetic/" + name)
        assert frame.interval.eq("student_t").all()
        assert set(frame.method) <= METHODS.keys()
        assert np.isfinite(frame[["mean", "low", "high"]].to_numpy()).all()
        tables[name] = frame

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.labelpad": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.formatter.useoffset": False,
        }
    )
    written = []

    def save(fig, stem, methods, *, ncol=None):
        handles = [
            Line2D(
                [],
                [],
                color=METHODS[m][1],
                marker=METHODS[m][2],
                markersize=3,
                linewidth=1,
                markeredgewidth=0.5,
                label=METHODS[m][0],
            )
            for m in METHODS
            if m in methods
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.99),
            ncol=ncol or len(handles),
            frameon=False,
            fontsize=7.2,
            handlelength=1.5,
            handletextpad=0.45,
            columnspacing=1.15,
            borderaxespad=0,
        )
        fig.savefig(output / f"{stem}.pdf", metadata={**PDF_METADATA, "Title": stem})
        fig.savefig(output / f"{stem}.png")
        written.append(stem)
        plt.close(fig)

    count_label, radius_label = "Observation count, $N$", "Neighborhood radius, $r$"

    circle = tables["circle2d"]
    circle_limits = y_limits(circle[circle.metric == "normalized_set_rms"])
    for view in ["fixed", "matched"]:
        selected = circle[(circle.metric == "normalized_set_rms") & (circle.view == view)]
        fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
        fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.78, wspace=0.22)
        for ax, x, title in zip(axes, ["count", "radius"], ["(a) Observation count", "(b) Neighborhood radius"]):
            part = selected[selected.radius.eq(0.4)] if x == "count" else selected[selected["count"].eq(32)]
            assert len(part) == 15
            draw_panel(ax, part, x, circle_limits, title)
            ax.set_xlabel(count_label if x == "count" else radius_label)
        axes[0].set_ylabel("Set RMS")
        save(fig, f"circle_{view}", selected.method.unique())

    curves = tables["curves"]
    curve_limits = y_limits(curves[curves.metric == "normalized_set_rms"])
    for view in ["fixed", "matched"]:
        for x in ["count", "radius"]:
            selected = curves[(curves.metric == "normalized_set_rms") & (curves.view == view)]
            selected = selected[selected.radius.eq(0.4)] if x == "count" else selected[selected["count"].eq(32)]
            fig, axes = plt.subplots(1, 5, figsize=(5.5, 2.15), sharey=True)
            fig.subplots_adjust(left=0.10, right=0.99, bottom=0.25, top=0.77, wspace=0.27)
            for i, (task, label) in enumerate(CURVES.items()):
                part = selected[selected.task == task]
                assert len(part) == 25
                draw_panel(axes[i], part, x, curve_limits, f"({chr(97 + i)}) {label}", compact=True)
            axes[0].set_ylabel("Set RMS")
            fig.supxlabel(count_label if x == "count" else radius_label, y=0.055, fontsize=8.5)
            save(fig, f"curves_{x}_{view}", selected.method.unique())

    sphere = tables["spheres"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.22, top=0.78, wspace=0.37)
    for ax, metric, title, ylabel in zip(
        axes, ["normalized_set_rms", "tangent_projector"], ["a)", "b)"], ["Set RMS", "Tangent-projector error"]
    ):
        part = sphere[sphere.metric == metric]
        assert len(part) == 25
        draw_panel(ax, part, "dimension", y_limits(part), title)
        ax.set(xlabel="Dimension, $m$", ylabel=ylabel)
    save(fig, "sphere_dimension", sphere.method.unique())

    part = sphere[sphere.metric == "normalized_set_rms"]
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.84)
    draw_panel(ax, part, "dimension", y_limits(part), "")
    ax.set(xlabel="Dimension, $m$", ylabel="Set RMS")
    save(fig, "sphere_dimension_set_rms", sphere.method.unique(), ncol=3)

    selected = circle[circle.metric == "tangent_angle"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.78, wspace=0.22)
    for ax, x, title in zip(axes, ["count", "radius"], ["(a) Observation count", "(b) Neighborhood radius"]):
        part = selected[selected.radius.eq(0.4)] if x == "count" else selected[selected["count"].eq(32)]
        draw_panel(ax, part, x, y_limits(selected), title)
        ax.set_xlabel(count_label if x == "count" else radius_label)
    axes[0].set_ylabel("Tangent angle (°)")
    save(fig, "circle_tangent", selected.method.unique())

    selected = curves[curves.metric == "tangent_angle"]
    for x in ["count", "radius"]:
        subset = selected[selected.radius.eq(0.4)] if x == "count" else selected[selected["count"].eq(32)]
        fig, axes = plt.subplots(1, 5, figsize=(5.5, 2.15), sharey=True)
        fig.subplots_adjust(left=0.10, right=0.99, bottom=0.25, top=0.77, wspace=0.27)
        for i, (task, label) in enumerate(CURVES.items()):
            part = subset[subset.task == task]
            draw_panel(axes[i], part, x, y_limits(selected), f"({chr(97 + i)}) {label}", compact=True)
        axes[0].set_ylabel("Tangent angle (°)")
        fig.supxlabel(count_label if x == "count" else radius_label, y=0.055, fontsize=8.5)
        save(fig, f"curves_{x}_tangent", selected.method.unique())
    print(f"Wrote {len(written)} figures to {output}")


if __name__ == "__main__":
    main()
