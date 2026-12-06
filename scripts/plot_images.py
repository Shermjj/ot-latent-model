import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, ScalarFormatter
from plot_synthetic import METHODS, PDF_METADATA, REPO, load_summary

STUDIES = ["mnist_rotation", "frey_faces", "coil20", "head_turning", "mnist_variants", "mnist_noise"]
SETUPS = ["rotation", "rotation_width", "identities10_rotation"]
FLOW_TITLES = ["a) Rotation", "b) Rotation + scale", "c) Ten identities"]


def plot_limits(frame):
    values = frame[["mean", "low", "high"]].to_numpy(float)
    low, high = np.nanmin(values), np.nanmax(values)
    margin = 0.08 * (high - low) if high > low else max(abs(high) * 0.08, 1e-6)
    return low - margin, high + margin


def draw_panel(ax, frame, x, limits, title, *, compact=False):
    assert not frame.duplicated([x, "method"]).any()
    metric = frame.metric.iloc[0]
    x_scale = 1000 if x == "noise_sd" else 1
    for method, (_, color, marker) in METHODS.items():
        points = frame[frame.method == method].sort_values(x)
        assert len(points), method
        ax.plot(
            points[x] * x_scale,
            points["mean"],
            color=color,
            marker=marker,
            markerfacecolor=color,
            markersize=3.2 if compact else 3.6,
            markeredgewidth=0.5,
            linewidth=1.2 if method == "fsm" else 0.9,
            zorder=4 if method == "fsm" else 3,
        )
        qualified = points[(points.n >= 2) & points.low.notna() & points.high.notna()]
        errors = np.array([qualified["mean"] - qualified.low, qualified.high - qualified["mean"]])
        assert np.isfinite(errors).all() and (errors >= -1e-12).all()
        ax.errorbar(
            qualified[x] * x_scale,
            qualified["mean"],
            yerr=np.maximum(errors, 0),
            fmt="none",
            color=color,
            elinewidth=0.5,
            capsize=1.6,
            capthick=0.5,
            zorder=4 if method == "fsm" else 3,
        )
    ax.set_ylim(*limits)
    ax.set_xticks(sorted(frame[x].unique() * x_scale))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10], min_n_ticks=5))
    ax.margins(x=0.08)
    ax.set_title(title, loc="left", fontsize=7.8 if compact else 8.5, pad=6)
    ax.tick_params(labelsize=6.8 if compact else 8, length=2.5, width=0.6, pad=2.5)
    ax.grid(False, which="both", axis="both")
    ax.spines[:].set_visible(True)
    ax.spines[:].set_color("#555555")
    ax.spines[:].set_linewidth(0.6)
    ax.set_ylabel({"normalized_set_rms": "Set RMS", "mse": "MSE", "tangent_angle": "Tangent angle (°)"}[metric])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO / "experiments", help="Folder holding the study tables")
    parser.add_argument("--output", type=Path, default=REPO / "figures/images")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in STUDIES:
        frame = load_summary(args.results, "images/" + name)
        assert frame.interval.eq("student_t").all()
        assert set(frame.method) == METHODS.keys()
        assert frame.loc[frame.n > 0, "mean"].notna().all()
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

    def select(study, metric, **conditions):
        frame = tables[study]
        keep = frame.metric.eq(metric)
        for column, value in conditions.items():
            keep &= frame[column].eq(value)
        return frame[keep]

    def make_figure(stem, frames, titles, *, x, xlabel, sharey=False):
        count = len(frames)
        figsize = (3.4, 3.6) if count == 1 else (5.5, 2.6)
        columns = [x] * count if isinstance(x, str) else x
        labels = [xlabel] * count if isinstance(xlabel, str) else xlabel
        assert len(columns) == len(labels) == len(titles) == count
        narrow = figsize[0] < 5
        has_mse = any(frame.metric.eq("mse").all() for frame in frames)
        left = (0.25 if has_mse else 0.18) if narrow else (0.16 if has_mse else 0.10)
        fig, axes = plt.subplots(1, count, figsize=figsize, sharey=sharey, squeeze=False)
        fig.subplots_adjust(
            left=left,
            right=0.985,
            bottom=0.18 if narrow else 0.25,
            top=0.84 if narrow else 0.78,
            wspace=0.55 if count == 3 else 0.38,
        )
        common_limits = plot_limits(pd.concat(frames)) if sharey else None
        for i, (ax, frame, title, column, label) in enumerate(zip(axes[0], frames, titles, columns, labels)):
            assert len(frame) == (30 if column == "noise_sd" else 25)
            limits = common_limits if sharey else plot_limits(frame)
            draw_panel(ax, frame, column, limits, title, compact=count == 3)
            if sharey and i:
                ax.set_ylabel("")
            if len(set(labels)) > 1:
                ax.set_xlabel(label)
        if len(set(labels)) == 1:
            fig.supxlabel(labels[0], y=0.055, fontsize=8.5)
        handles = [
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                markerfacecolor=color,
                markersize=3,
                linewidth=1,
                markeredgewidth=0.5,
                label=label,
            )
            for label, color, marker in METHODS.values()
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.99),
            ncol=3 if narrow else 5,
            frameon=False,
            fontsize=7.2,
            handlelength=1.3 if narrow else 1.5,
            handletextpad=0.45,
            columnspacing=0.9 if narrow else 1.15,
            borderaxespad=0,
        )
        fig.savefig(output / f"{stem}.pdf", metadata={**PDF_METADATA, "Title": stem})
        fig.savefig(output / f"{stem}.png")
        written.append(stem)
        plt.close(fig)

    rms, mse, tangent = "normalized_set_rms", "mse", "tangent_angle"
    counts = "Observation count, $N$"
    angles = "Neighborhood radius (degrees)"
    dimensions = "Dimension, $m$"
    noise = "Pixel-noise SD ($10^{-3}$)"

    make_figure(
        "mnist_rotation",
        [select("mnist_rotation", rms, radius=20), select("mnist_rotation", rms, count=10)],
        ["a)", "b)"],
        x=["count", "radius"],
        xlabel=[counts, angles],
        sharey=True,
    )
    make_figure(
        "frey_faces",
        [
            select("frey_faces", mse, family="count_dimension", dimension=2),
            select("frey_faces", mse, family="count_dimension", count=20),
        ],
        ["a)", "b)"],
        x=["count", "dimension"],
        xlabel=[counts, dimensions],
    )
    make_figure(
        "head_turning",
        [select("head_turning", mse, dimension=2), select("head_turning", mse, count=20)],
        ["a)", "b)"],
        x=["count", "dimension"],
        xlabel=[counts, dimensions],
    )
    make_figure("coil20_radius", [select("coil20", mse)], [""], x="radius", xlabel=angles)
    make_figure(
        "frey_radius",
        [
            select("frey_faces", mse, family="radius", dimension=2),
            select("frey_faces", mse, family="radius", dimension=5),
        ],
        ["a) $m=2$", "b) $m=5$"],
        x="radius",
        sharey=True,
        xlabel="Neighborhood radius multiplier, $\\alpha$",
    )
    sweeps = [("count", dict(radius=20), counts), ("radius", dict(count=10), angles)]
    for x, condition, xlabel in sweeps:
        make_figure(
            f"mnist_flow_{x}",
            [select("mnist_variants", rms, setup=setup, **condition) for setup in SETUPS],
            FLOW_TITLES,
            x=x,
            xlabel=xlabel,
            sharey=True,
        )
    make_figure("mnist_noise", [select("mnist_noise", rms)], [""], x="noise_sd", xlabel=noise)

    # MNIST query-tangent diagnostics.
    for x, condition, xlabel in sweeps:
        make_figure(f"mnist_{x}_tangent", [select("mnist_rotation", tangent, **condition)], [""], x=x, xlabel=xlabel)
        make_figure(
            f"mnist_flow_{x}_tangent",
            [select("mnist_variants", tangent, setup=setup, **condition) for setup in SETUPS],
            FLOW_TITLES,
            x=x,
            xlabel=xlabel,
            sharey=True,
        )
    make_figure("mnist_noise_tangent", [select("mnist_noise", tangent)], [""], x="noise_sd", xlabel=noise)
    print(f"Wrote {len(written)} figures to {output}")


if __name__ == "__main__":
    main()
