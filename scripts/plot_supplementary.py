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

OURS, OURS_MARKER = METHODS["fsm"][1], METHODS["fsm"][2]
LOCAL_PCA = METHODS["local_pca"][1]
VERMILLION, SKY_BLUE, REDDISH_PURPLE, YELLOW = "#d55e00", "#56b4e9", "#cc79a7", "#f0e442"


def style_axis(ax, title=""):
    ax.grid(False, which="both")
    ax.spines[:].set_visible(True)
    ax.spines[:].set_color("#555555")
    ax.spines[:].set_linewidth(0.6)
    ax.tick_params(labelsize=7.5, length=2.5, width=0.6, pad=2.5)
    for axis in [ax.xaxis, ax.yaxis]:
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        axis.set_major_formatter(formatter)
        axis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=5))
    if title:
        ax.set_title(title, loc="left", fontsize=8.5, pad=7)


def value_limits(frame):
    values = frame[["mean", "low", "high"]].to_numpy(float)
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    pad = 0.08 * (high - low) if high > low else max(0.08 * abs(high), 1e-6)
    return (max(0, low - pad) if low >= 0 else low - pad), high + pad


def numerical_panel(ax, frame, x, ylabel, title="", *, series=None, limits=None):
    style_axis(ax, title)
    xscale = 0.001 if x == "checkpoint" else 1.0
    definitions = series or [(None, OURS, OURS_MARKER, "-", None)]
    for metric, color, marker, linestyle, label in definitions:
        points = (frame if metric is None else frame[frame.metric.eq(metric)]).sort_values(x)
        assert len(points) and not points.duplicated(x).any()
        assert np.isfinite(points[["mean", "low", "high"]].to_numpy(float)).all()
        errors = np.array([points["mean"] - points.low, points.high - points["mean"]])
        assert (errors >= -1e-12).all()
        ax.errorbar(
            points[x] * xscale,
            points["mean"],
            yerr=np.maximum(errors, 0),
            color=color,
            marker=marker,
            markerfacecolor=color,
            markeredgewidth=0.5,
            markersize=3.3,
            linewidth=1.05,
            linestyle=linestyle,
            label=label,
            elinewidth=0.6,
            capsize=1.8,
            capthick=0.6,
        )
    ax.set_xticks(sorted(frame[x].unique() * xscale))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_ylim(*(limits or value_limits(frame)))
    ax.margins(x=0.08)
    ax.set_ylabel(ylabel)


def draw_points(ax, points, kind="line", **style):
    points = np.asarray(points)
    assert points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all()
    if kind == "scatter":
        ax.scatter(points[:, 0], points[:, 1], **style)
    elif kind == "star":
        ax.scatter(points[:, 0], points[:, 1], marker="*", **style)
    else:
        ax.plot(points[:, 0], points[:, 1], **style)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO / "experiments", help="Folder holding the study tables")
    parser.add_argument("--output", type=Path, default=REPO / "figures/supplementary")
    args = parser.parse_args()
    results, output = args.results.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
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
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    written = []

    def save(fig, stem):
        fig.savefig(output / (stem + ".pdf"), metadata={**PDF_METADATA, "Title": stem})
        fig.savefig(output / (stem + ".png"))
        written.append(stem)
        plt.close(fig)

    # Working-noise multipliers share a range; actual observation noise has its own figure.
    noise = load_summary(results, "ablations/noise_sensitivity")
    rms = noise[noise.metric.eq("normalized_set_rms")]
    multipliers = rms[rms.sweep.isin(["normal", "tangent"])]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.24, top=0.86, wspace=0.25)
    for ax, sweep, label, panel in zip(
        axes, ["normal", "tangent"], ["Normal multiplier", "Tangent multiplier"], ["a", "b"]
    ):
        frame = multipliers[multipliers.sweep.eq(sweep)]
        assert len(frame) == 5
        numerical_panel(
            ax, frame, "x", "Set RMS" if panel == "a" else "", panel + ")", limits=value_limits(multipliers)
        )
        ax.set_xlabel(label)
    save(fig, "noise_multipliers")

    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.20, top=0.95)
    frame = rms[rms.sweep.eq("noise")]
    assert len(frame) == 5
    numerical_panel(ax, frame, "noise_sd", "Set RMS")
    ax.set_xlabel("Observation-noise SD")
    save(fig, "observation_noise")

    # Smoothed training NLL at initialization and every 20 FSM updates.
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.20, top=0.95)
    frame = load_summary(results, "ablations/likelihood")
    assert len(frame) == 11 and frame["update"].tolist() == list(range(0, 201, 20))
    numerical_panel(ax, frame, "update", "Smoothed training NLL")
    ax.set_xticks([0, 40, 80, 120, 160, 200])
    ax.set_xlabel("Optimization update")
    save(fig, "likelihood")

    quality = load_summary(results, "ablations/flow_quality")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.24, top=0.86, wspace=0.43)
    for ax, metric, label, panel in zip(
        axes, ["normalized_set_rms", "tangent_angle"], ["Set RMS", "Tangent angle (°)"], ["a", "b"]
    ):
        frame = quality[quality.metric.eq(metric)]
        assert len(frame) == 5
        numerical_panel(ax, frame, "checkpoint", label, panel + ")")
    fig.supxlabel("Pretraining updates (thousands)", y=0.035, fontsize=8.5)
    save(fig, "flow_quality")

    spectrum = load_summary(results, "ablations/spectrum")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.24, top=0.78, wspace=0.43)
    frame = spectrum[spectrum.metric.isin(["singular_min", "singular_max"])]
    series = [
        ("singular_max", VERMILLION, "o", "-", r"$s_{\max}$"),
        ("singular_min", SKY_BLUE, "s", "--", r"$s_{\min}$"),
    ]
    numerical_panel(axes[0], frame, "checkpoint", "Singular value", "a)", series=series)
    frame = spectrum[spectrum.metric.eq("singular_ratio")]
    numerical_panel(
        axes[1], frame, "checkpoint", r"$s_{\min}/s_{\max}$", "b)", series=[(None, REDDISH_PURPLE, "o", "-", None)]
    )
    handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker,
            markerfacecolor=color,
            linestyle=linestyle,
            linewidth=1,
            markersize=3,
            label=label,
        )
        for _, color, marker, linestyle, label in series
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=2, frameon=False, fontsize=8)
    fig.supxlabel("Pretraining updates (thousands)", y=0.035, fontsize=8.5)
    save(fig, "jacobian_spectrum")

    study = results / "illustrations/circle_neighborhood"
    metrics = pd.read_csv(study / "metrics.csv", dtype={"case_id": str})
    radii = metrics.drop_duplicates("case_id").set_index("case_id").radius
    entries = []
    for case_id, radius in radii.items():
        folder = study / "cases" / case_id
        with np.load(folder / "observations.npz") as data:
            observations, query = data["observations"], data["query"]
        displays = {}
        for method in ["fsm", "local_pca"]:
            with np.load(folder / (method + "_display.npz")) as data:
                assert np.array_equal(data["observations"], observations)
                assert np.array_equal(data["query"], query)
                displays[method] = dict(truth=data["truth"], estimate=data["estimate"])
        assert np.array_equal(displays["fsm"]["truth"], displays["local_pca"]["truth"])
        entries.append((radius, observations, query, displays))
    entries.sort(key=lambda item: item[0])
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.6))
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.105, top=0.85, wspace=0.30, hspace=0.47)
    for i, (ax, (radius, observations, query, displays)) in enumerate(zip(axes.flat, entries)):
        style_axis(ax, f"{chr(97 + i)}) $r={radius:g}$")
        angle = np.linspace(0, 2 * np.pi, 161)
        ball = radius * np.c_[np.cos(angle), np.sin(angle)]
        draw_points(ax, ball, color=REDDISH_PURPLE, linestyle=":", linewidth=0.9, zorder=1)
        draw_points(ax, observations - query, "scatter", s=7, color=VERMILLION, alpha=0.6, linewidths=0, zorder=3)
        truth = displays["fsm"]["truth"] - query
        draw_points(ax, truth, color=VERMILLION, alpha=0.35, linewidth=2.2, zorder=2)
        for method, color, linestyle in [("local_pca", LOCAL_PCA, "--"), ("fsm", OURS, "-")]:
            draw_points(
                ax, displays[method]["estimate"] - query, color=color, linestyle=linestyle, linewidth=1, zorder=4
            )
        draw_points(ax, np.zeros((1, 2)), "star", color=YELLOW, edgecolors="#222222", s=40, linewidths=0.5, zorder=5)
        shown = [observations, truth + query, displays["fsm"]["estimate"], displays["local_pca"]["estimate"]]
        extent = max(radius, *(np.max(abs(points - query)) for points in shown))
        extent *= 1.10
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=4))
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=VERMILLION, alpha=0.6, markersize=3, label="Observations"),
        Line2D([], [], color=VERMILLION, alpha=0.35, linewidth=2.2, label="True curve"),
        Line2D([], [], color=OURS, linewidth=1, label=METHODS["fsm"][0]),
        Line2D([], [], color=LOCAL_PCA, linestyle="--", linewidth=1, label=METHODS["local_pca"][0]),
        Line2D(
            [], [], marker="*", linestyle="none", color=YELLOW, markeredgecolor="#222222", markeredgewidth=0.5,
            markersize=6, label="Query",
        ),
        Line2D([], [], color=REDDISH_PURPLE, linestyle=":", linewidth=0.9, label="Neighborhood"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=3,
        frameon=False,
        fontsize=7.4,
        handlelength=1.6,
        columnspacing=1.6,
    )
    fig.supxlabel("Centered coordinate 1", y=0.025, fontsize=8.5)
    fig.supylabel("Centered coordinate 2", x=0.025, fontsize=8.5)
    save(fig, "circle_neighborhood")

    (folder,) = (results / "illustrations/double_ring/cases").iterdir()
    with np.load(folder / "observations.npz") as data:
        observations = data["observations"]
    with np.load(folder / "illustration.npz") as data:
        truth, pulled = data["truth"], data["pulled"]
        assert np.array_equal(data["observations"], observations)
    assert len(observations) == 5000 and truth.shape == pulled.shape == (512, 2)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.9))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.77, wspace=0.45)
    for ax, panel, points, title in zip(axes, ["a", "b"], [truth, pulled], ["a) Data space", "b) Inverse-flow space"]):
        style_axis(ax, title)
        if panel == "a":
            draw_points(
                ax, observations, "scatter", s=1.1, color=REDDISH_PURPLE, alpha=0.35, linewidths=0, rasterized=True
            )
        for start, color, linestyle in [(0, VERMILLION, "-"), (256, SKY_BLUE, "--")]:
            loop = np.vstack([points[start : start + 256], points[start : start + 1]])
            draw_points(ax, loop, color=color, linestyle=linestyle, linewidth=1)
        extent = 1.1 * max(float(np.max(abs(points))), float(np.max(abs(observations))) if panel == "a" else 0)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$" if panel == "a" else "$z_1$")
        ax.set_ylabel("$x_2$" if panel == "a" else "$z_2$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=4))
    handles = [
        Line2D([], [], color=VERMILLION, linewidth=1, label="Inner ring"),
        Line2D([], [], color=SKY_BLUE, linestyle="--", linewidth=1, label="Outer ring"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=2, frameon=False, fontsize=7.5)
    save(fig, "double_ring")
    print(f"Wrote {len(written)} figures to {output}")


if __name__ == "__main__":
    main()
