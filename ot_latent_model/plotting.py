import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from .io import read_json

LABELS = {
    "fsm": "Ours",
    "local_pca": "Local PCA",
    "pullback_pca": "Pullback PCA",
    "jacobian_svd": "Jacobian-SVD",
    "mmls": "MMLS",
    "flow": "Flow",
}
COLORS = {
    "fsm": "#1764ab",
    "local_pca": "#d95f02",
    "pullback_pca": "#7570b3",
    "jacobian_svd": "#239b56",
    "mmls": "#c0392b",
    "flow": "#1764ab",
}
METRICS = {
    "normalized_set_rms": "Normalized Set RMS",
    "mse": "Reconstruction MSE",
    "tangent_angle": "Tangent angle (degrees)",
    "tangent_projector": "Tangent projector error",
    "nll": "NLL per observation",
    "singular_ratio": "Smallest / largest singular value",
    "singular_min": "Smallest singular value",
    "singular_max": "Largest singular value",
    "inverse_residual": "Inverse round-trip error",
}
AXES = {
    "count": "Number of observations",
    "radius": "Neighborhood radius",
    "dimension": "Dimension, m",
    "noise_sd": "Observation-noise SD",
    "x": "Noise multiplier",
    "checkpoint": "Pretraining updates",
    "update": "Optimization update",
}


def plot_results(folder, *, title="", settings=None, metric=None, examples=False, panel=None):
    folder = Path(folder)
    summary = pd.read_csv(folder / "summary.csv", dtype={"condition": str})
    if summary.empty:
        return []
    output = folder / "figures"
    output.mkdir(exist_ok=True)
    metrics_path = folder / "metrics.csv"
    sampling = (
        pd.read_csv(metrics_path, dtype={"case_id": str, "query_id": str, "condition": str})
        if metrics_path.exists()
        else None
    )
    written = []
    seen = set()
    title = title.rsplit("/", 1)[-1].replace("_", " ")
    title = (
        title.replace("mnist", "MNIST").replace("coil20", "COIL-20 object 1").replace("circle2d", "Noisy unit circle")
    )
    definitions = (settings or {}).get("panels", {"condition": dict(x="x", where={})})
    if panel is not None:
        if panel not in definitions:
            raise ValueError("Unknown plot panel: " + panel)
        definitions = {panel: definitions[panel]}
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 180}):
        for panel, definition in definitions.items():
            selected = summary.copy()
            x = definition["x"]
            for column, value in definition.get("where", {}).items():
                if column not in selected:
                    selected = selected.iloc[:0]
                    break
                selected = selected[selected[column].isin(value if isinstance(value, list) else [value])]
            if metric is not None:
                selected = selected[selected.metric == metric]
            elif "metric" not in definition.get("where", {}):
                for preferred in ["normalized_set_rms", "mse"]:
                    if preferred in set(selected.metric):
                        selected = selected[selected.metric == preferred]
                        break
            keys = [k for k in ["task", "setup", "metric", "view"] if k in selected and (not selected[k].isna().all())]
            if not keys or selected.empty or x not in selected:
                continue
            for values, group in selected.groupby(keys, dropna=False):
                values = values if isinstance(values, tuple) else (values,)
                meta = dict(zip(keys, values))
                name = (panel + "_" + "_".join(str(v) for v in values)).replace("/", "_").replace(" ", "_")
                signature = tuple(sorted(group.index))
                if signature in seen:
                    # A central-only pilot can select the same rows for several axes.
                    for extension in ["pdf", "png"]:
                        (output / (name + "." + extension)).unlink(missing_ok=True)
                    continue
                seen.add(signature)
                fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
                for method, points in group.groupby("method"):
                    points = points.sort_values(x)
                    if not points["mean"].notna().any():
                        ax.plot(
                            [],
                            [],
                            color=COLORS.get(method),
                            linestyle=":",
                            label=LABELS.get(method, method) + " (unavailable)",
                        )
                        continue
                    lower = np.maximum(points["mean"] - points.low, 0)
                    upper = np.maximum(points.high - points["mean"], 0)
                    label = LABELS.get(method, method)
                    ax.plot(points[x], points["mean"], "o", color=COLORS.get(method), linestyle="-", label=label)
                    valid = lower.notna() & upper.notna() & (points["n"] > 1)
                    if valid.any():
                        ax.errorbar(
                            points.loc[valid, x],
                            points.loc[valid, "mean"],
                            yerr=np.array([lower[valid], upper[valid]]),
                            fmt="none",
                            color=COLORS.get(method),
                            capsize=3,
                        )
                xlabel = AXES.get(x, x)
                study = (settings or {}).get("study", "")
                if x == "radius" and ("mnist" in study or "coil20" in study):
                    xlabel = "Neighborhood radius (degrees)"
                elif x == "radius" and "frey_faces" in study:
                    xlabel = "Neighborhood radius multiplier"
                ax.set(xlabel=xlabel, ylabel=METRICS.get(meta.get("metric"), meta.get("metric")))
                ax.set_title(
                    title
                    + (
                        "\n" + ", ".join(str(meta[k]).replace("_", " ") for k in ["task", "setup", "view"] if k in meta)
                    ),
                    pad=22,
                )
                if x in {"count", "dimension", "checkpoint", "update"} or group[x].nunique() == 1:
                    ticks = sorted(group[x].dropna().unique())
                    if len(ticks) <= 12:
                        ax.set_xticks(ticks)
                spread = "Median; bars: 25–75% IQR" if (group.interval == "iqr").all() else "Mean; bars: 95% interval"
                unit = (settings or {}).get("statistics", {}).get("unit")
                if unit == "template_repeat":
                    spread = "Query average; bars: 95% interval"
                if group["n"].max() == 0:
                    spread = "No qualified outcomes"
                elif group["n"].max() <= 1:
                    spread = (
                        "Single training seed; no interval" if unit == "training_seed" else "Single draw; no interval"
                    )
                elif not (group.low.notna() & group.high.notna()).any():
                    spread = "Mean; interval unavailable"
                ax.text(1, 1.02, spread, ha="right", transform=ax.transAxes, fontsize=7, color="0.35")
                notes = []
                sampled = None
                if (
                    sampling is not None
                    and "condition" in group
                    and {"case_id", "condition", "query_id", "repeat"} <= set(sampling.columns)
                ):
                    sampled = sampling[sampling.condition.isin(group.condition)]
                    for column in ["task", "setup", "metric", "view"]:
                        if column in meta and column in sampled:
                            sampled = sampled[sampled[column] == meta[column]]
                    cases = sampled.drop_duplicates("case_id")
                    if unit == "template_repeat" and len(cases) and cases.query_id.notna().all():
                        ranges = []
                        for counts in [
                            cases.groupby("condition").query_id.nunique(),
                            cases.groupby(["condition", "query_id"]).repeat.nunique(),
                        ]:
                            low, high = int(counts.min()), int(counts.max())
                            ranges.append(str(low) if low == high else f"{low}–{high}")
                        notes.append(f"Fixed queries: {ranges[0]}; repeats attempted: {ranges[1]}")
                if "n_attempted" in group and (group["n"] < group.n_attempted).any():
                    for method, points in group.groupby("method"):
                        used = sorted(set(points["n"].astype(int)))
                        total = sorted(set(points.n_attempted.astype(int)))
                        shown = lambda values: str(values[0]) if len(values) == 1 else f"{values[0]}–{values[-1]}"
                        notes.append(f"{LABELS.get(method, method)}: {shown(used)}/{shown(total)} repeats available")
                if {"attempted", "available"} <= set(group.columns):
                    attempted = int(group.attempted.sum())
                    missing = attempted - int(group.available.sum())
                    if missing:
                        notes.append(f"{missing} of {attempted} evaluations unavailable; see metrics.csv")
                if sampled is not None and "diagnostics" in sampled:
                    flagged = 0
                    for value in sampled.diagnostics:
                        try:
                            diagnostic = json.loads(value) if isinstance(value, str) else {}
                        except (TypeError, json.JSONDecodeError):
                            diagnostic = {}
                        if not isinstance(diagnostic, dict):
                            diagnostic = {}
                        flagged += any(
                            diagnostic.get(key, 1.0) < 1.0
                            for key in ["converged_fraction", "refined_converged_fraction"]
                        )
                    if flagged:
                        notes.append(
                            f"{flagged} case/method evaluations retain projection stopping flags; see metrics.csv"
                        )
                if notes:
                    ax.text(0, -0.26, "\n".join(notes), transform=ax.transAxes, fontsize=7, color="0.35")
                if ax.lines:
                    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
                for extension in ["pdf", "png"]:
                    path = output / (name + "." + extension)
                    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None} if extension == "pdf" else None)
                    written.append(str(path))
                plt.close(fig)
    if examples or (settings or {}).get("illustration"):
        written.extend(plot_examples(folder, settings))
    return written


def plot_examples(folder, settings):
    folder = Path(folder)
    output = folder / "figures"
    output.mkdir(exist_ok=True)
    written = []
    for case in sorted((folder / "cases").glob("*")):
        observations_file = case / "observations.npz"
        if not observations_file.exists():
            continue
        with np.load(observations_file) as saved:
            observations = saved["observations"]
            query = saved["query"]
            targets = saved["targets"]
            target_ids = saved["target_ids"]
        metadata = read_json(case / "complete.json")["rows"][0] if (case / "complete.json").exists() else {}
        description = f"N={metadata.get('count', len(observations))}, m={metadata.get('dimension', '?')}"
        if settings["dataset"] in {"mnist", "coil20"}:
            description += f", neighborhood radius={metadata.get('radius', '?')}°"
        elif len(query) <= 6:
            description += f", r={metadata.get('radius', '?')}"
        displays = {}
        for path in sorted(case.glob("*_display.npz")):
            with np.load(path) as data:
                displays[path.stem.removesuffix("_display")] = {k: data[k].copy() for k in data.files}
        image = len(query) > 64
        if image:
            if displays:
                targets = next(iter(displays.values()))["truth"]
                predictions = {name: data["estimate"] for name, data in displays.items()}
            else:
                predictions = {}
                for path in sorted(case.glob("*_evaluation.npz")):
                    with np.load(path) as data:
                        if "predictions" in data:
                            predictions[path.stem.removesuffix("_evaluation")] = data["predictions"].copy()
            if not predictions or not len(targets):
                continue
            shape = {"mnist": (28, 28), "frey_faces": (28, 20), "head_turning": (32, 32), "coil20": (128, 128)}[
                settings["dataset"]
            ]
            selected = np.linspace(0, len(targets) - 1, min(8, len(targets)), dtype=int)
            rows = [("Truth", targets)] + [(LABELS.get(name, name), data) for name, data in predictions.items()]
            fig, axes = plt.subplots(
                len(rows),
                len(selected),
                figsize=(1.2 * len(selected), 1.4 * len(rows)),
                squeeze=False,
                layout="constrained",
            )
            for i, (name, data) in enumerate(rows):
                for j, index in enumerate(selected):
                    pixels = data[index] if settings["dataset"] == "coil20" else (data[index] + 1) / 2
                    axes[i, j].imshow(np.clip(pixels.reshape(shape), 0, 1), cmap="gray", vmin=0, vmax=1)
                    axes[i, j].set(xticks=[], yticks=[])
                    if j == 0:
                        axes[i, j].set_ylabel(name)
                    if i == 0:
                        if settings["dataset"] == "mnist" and displays:
                            angle = np.linspace(-metadata["radius"], metadata["radius"], len(targets))[index]
                            axes[i, j].set_title(f"Δθ={angle:.0f}°", fontsize=8)
                        elif len(target_ids) == len(targets):
                            axes[i, j].set_title(f"Frame {target_ids[index]}", fontsize=8)
            fig.suptitle(description)
        elif displays:
            truth = next(iter(displays.values()))["truth"]
            values = np.vstack([truth, observations]) - query
            frame = (
                np.eye(len(query))[:, :2] if len(query) == 2 else np.linalg.svd(values, full_matrices=False)[2][:2].T
            )
            fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
            xy = (observations - query) @ frame
            ax.scatter(*xy.T, s=12, color="0.55", label="Observations")
            xy = (truth - query) @ frame
            ax.plot(*xy.T, color="black", linewidth=2, label="Truth")
            for name, data in displays.items():
                xy = (data["estimate"] - query) @ frame
                ax.plot(*xy.T, color=COLORS.get(name), label=LABELS.get(name, name))
            ax.scatter([0], [0], marker="*", color="black", s=90, zorder=5, label="Query")
            if "radius" in metadata:
                ax.add_patch(
                    Circle((0, 0), metadata["radius"], fill=False, color="0.6", linestyle=":", label="Neighborhood")
                )
                ax.set_xlim(-1.25 * metadata["radius"], 1.25 * metadata["radius"])
                ax.set_ylim(-1.25 * metadata["radius"], 1.25 * metadata["radius"])
            ax.set(aspect="equal", xlabel="Local coordinate 1", ylabel="Local coordinate 2", title=description)
            ax.legend(frameon=False, fontsize=8)
        elif (case / "illustration.npz").exists():
            with np.load(case / "illustration.npz") as data:
                truth, pulled = data["truth"], data["pulled"]
            fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
            axes[0].scatter(*observations.T, s=2, color="0.6", alpha=0.5)
            for start in [0, len(truth) // 2]:
                end = start + len(truth) // 2
                axes[0].plot(*np.vstack([truth[start:end], truth[start : start + 1]]).T)
                axes[1].plot(*np.vstack([pulled[start:end], pulled[start : start + 1]]).T)
            axes[0].set_title("Noisy observations and true rings")
            axes[1].set_title("True rings through the inverse flow")
            for ax in axes:
                ax.set_aspect("equal")
        else:
            continue
        for extension in ["pdf", "png"]:
            path = output / ("example_" + case.name + "." + extension)
            fig.savefig(path, dpi=180, metadata={"CreationDate": None, "ModDate": None} if extension == "pdf" else None)
            written.append(str(path))
        plt.close(fig)
    return written
