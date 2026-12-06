import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .io import file_hash, read_json

KEYS = ["case_id", "method", "metric", "view", "update"]


def interval(values, kind="student_t"):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    n = len(values)
    if not n:
        return dict(mean=np.nan, se=np.nan, low=np.nan, high=np.nan, n=0)
    if kind == "iqr":
        return dict(
            mean=float(np.median(values)),
            se=np.nan,
            low=float(np.quantile(values, 0.25)),
            high=float(np.quantile(values, 0.75)),
            n=n,
        )
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    multiplier = float(t.ppf(0.975, n - 1)) if n > 1 else np.nan
    return dict(mean=mean, se=se, low=mean - multiplier * se, high=mean + multiplier * se, n=n)


def aggregate(frame, statistics):
    kind = statistics.get("interval", "student_t")
    valid = frame[frame.available.astype(bool) & frame.value.notna()]
    if statistics.get("unit", "repeat") == "template_repeat":
        # Average the fixed queries within a repeat; a repeat missing any query is omitted.
        queries = set(frame.query_id)
        values = []
        for _, group in valid.groupby("repeat"):
            if set(group.query_id) == queries and (not group.query_id.duplicated().any()):
                values.append(float(group.value.mean()))
        return interval(values, kind)
    return interval(valid.value.to_numpy(float), kind)


def summarize(frame, statistics):
    if frame.empty:
        return pd.DataFrame()
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate method/metric sampling unit")
    keys = [
        key
        for key in ["condition", "task", "setup", "method", "metric", "view", "update"]
        if key in frame and (not frame[key].isna().all())
    ]
    unit = "training_seed" if statistics.get("unit") == "training_seed" else "repeat"
    rows = []
    for values, group in frame.groupby(keys, dropna=False, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        row = dict(zip(keys, values))
        row.update(aggregate(group, statistics))
        row.update(
            n_attempted=group[unit].nunique(),
            attempted=len(group),
            available=int((group.available.astype(bool) & group.value.notna()).sum()),
            interval=statistics.get("interval", "student_t"),
        )
        for key in ["sweep", "family", "x", "count", "dimension", "radius", "noise_sd", "checkpoint"]:
            if key in group:
                row[key] = group.iloc[0][key]
        rows.append(row)
    return pd.DataFrame(rows)


def read_metrics(path):
    return pd.read_csv(path, dtype={"case_id": str, "query_id": str, "condition": str})


def write_tables(folder, rows=None, statistics=None):
    folder = Path(folder)
    if rows is None:
        completed = sorted((folder / "cases").glob("*/complete.json"))
        if not completed:
            raise ValueError("No completed cases")
        rows = [row for path in completed for row in read_json(path)["rows"]]
    if statistics is None:
        statistics = read_json(folder / "manifest.json")["settings"]["statistics"]
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        if "update" not in frame:
            frame["update"] = -1
        if "available" not in frame:
            frame["available"] = frame.value.notna()
        summary = summarize(frame, statistics)
        if "diagnostics" in frame:
            frame["diagnostics"] = frame["diagnostics"].map(
                lambda value: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
            )
        frame = frame.reindex(sorted(frame.columns), axis=1).sort_values(KEYS).reset_index(drop=True)
    else:
        summary = pd.DataFrame()
    for name, data in [("metrics", frame), ("summary", summary)]:
        temporary = folder / (name + ".tmp.csv")
        data.to_csv(temporary, index=False)
        temporary.replace(folder / (name + ".csv"))
    return (frame, summary)


def check_results(folder):
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    frame = read_metrics(folder / "metrics.csv")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate scientific outcome")
    if not np.isfinite(frame.loc[frame.available.astype(bool), "value"]).all():
        raise ValueError("Invalid available score")
    if set(frame.case_id) != set(manifest["case_ids"]):
        raise ValueError("Missing or unknown case in metrics")
    status = read_json(folder / "status.json")
    if not status.get("complete") or status["selected_cases"] != len(manifest["case_ids"]):
        raise ValueError("Run is incomplete")
    checked = 0
    from_rows = []
    for case_id in manifest["case_ids"]:
        case_folder = folder / "cases" / case_id
        complete = read_json(case_folder / "complete.json")
        if complete["case_id"] != case_id:
            raise ValueError("Wrong case completion record")
        for name, expected_hash in complete["files"].items():
            if Path(name).name != name or file_hash(case_folder / name) != expected_hash:
                raise ValueError("Case artifact checksum changed")
            checked += 1
        mse_rows = [row for row in complete["rows"] if row["metric"] == "mse"]
        if mse_rows:
            # Recompute every reconstruction error from the saved predictions and targets.
            with np.load(case_folder / "observations.npz") as observed:
                targets = observed["targets"].copy()
                scale = float(observed["pixel_scale"])
                support_ids, target_ids = observed["support_ids"], observed["target_ids"]
                if set(support_ids) & set(target_ids):
                    raise ValueError("Support and target identities overlap")
            for row in mse_rows:
                arrays = case_folder / (row["method"] + "_evaluation.npz")
                if not arrays.exists():
                    if row["available"]:
                        raise ValueError("Missing reconstruction predictions")
                    continue
                with np.load(arrays) as saved:
                    errors = np.mean((saved["predictions"] - targets) ** 2, axis=1) / scale**2
                    np.testing.assert_array_equal(saved["target_ids"], target_ids)
                    np.testing.assert_array_equal(saved["support_ids"], support_ids)
                    np.testing.assert_allclose(errors, saved["target_mse"], atol=1e-14, rtol=1e-12)
                    if row["available"]:
                        np.testing.assert_allclose(errors.mean(), row["value"], atol=1e-14, rtol=1e-12)
        from_rows.extend(complete["rows"])
    restored = pd.DataFrame(from_rows).sort_values(KEYS).reset_index(drop=True)
    exported = frame.sort_values(KEYS).reset_index(drop=True)
    if len(restored) != len(exported) or not restored[KEYS].equals(exported[KEYS]):
        raise ValueError("Case completion and metric records disagree")
    np.testing.assert_allclose(pd.to_numeric(restored.value), exported.value, equal_nan=True)
    if not np.array_equal(restored.available, exported.available):
        raise ValueError("Saved availability changed")
    for metadata_path in (folder / "fits").glob("*/fit.json"):
        if file_hash(metadata_path.with_name("state.npz")) != read_json(metadata_path)["state_sha256"]:
            raise ValueError("Fit checksum changed")
        checked += 1
    pd.testing.assert_frame_equal(
        summarize(frame, manifest["settings"]["statistics"]).reset_index(drop=True),
        pd.read_csv(folder / "summary.csv").reset_index(drop=True),
        check_dtype=False,
        atol=1e-12,
        rtol=1e-9,
    )
    flagged = {}
    if "diagnostics" in frame:
        for row in frame.itertuples():
            diagnostics = json.loads(row.diagnostics) if isinstance(row.diagnostics, str) else {}
            if not isinstance(diagnostics, dict):
                diagnostics = {}
            if any(diagnostics.get(key, 1.0) < 1.0 for key in ["converged_fraction", "refined_converged_fraction"]):
                flagged[row.method] = flagged.get(row.method, 0) + 1
    return dict(
        projection_flagged_cases=flagged,
        checked_artifacts=checked,
        cases=len(set(frame.case_id)),
        rows=len(frame),
        available=int(frame.available.astype(bool).sum()),
        summary_verified=True,
        scope=manifest["scope"],
    )
