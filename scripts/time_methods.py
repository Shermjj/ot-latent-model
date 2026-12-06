import os

for _name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_name, "1")

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]

COLUMNS = [
    dict(
        name="mnist",
        study="images/mnist_rotation",
        where=dict(query_id="45293:rotation", repeat=0, count=10, dimension=1, radius=20),
    ),
    dict(
        name="frey_faces",
        study="images/frey_faces",
        where=dict(query_id="177", repeat=0, count=20, dimension=2, radius=1.0, family="count_dimension"),
    ),
    dict(
        name="coil20",
        study="images/coil20",
        where=dict(query_id="0", repeat=0, count=4, dimension=1, radius=40),
    ),
    dict(
        name="head_turning",
        study="images/head_turning",
        where=dict(query_id="590", repeat=0, count=20, dimension=2, radius=1.0, family="count_dimension"),
    ),
    dict(
        name="wavy_ring",
        study="synthetic/curves",
        where=dict(query_id="wavy_ring_r2", repeat=0, count=32, dimension=1, radius=0.4),
    ),
]
PRETRAINING_ONLY = [
    dict(
        name="noisy_circle",
        study="synthetic/circle2d",
        where=dict(query_id="circle", repeat=0, count=32, dimension=1, radius=0.4),
    ),
]
DENSE_LIMIT = 1024  
PROBE_UPDATES = (100, 200, 600)


def now(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def measure(function, device, *, repeats=3, repeat_below=10.0):
    start = now(device)
    result = function()
    times = [now(device) - start]
    if times[0] < repeat_below:
        for _ in range(repeats - 1):
            start = now(device)
            result = function()
            times.append(now(device) - start)
    return float(np.median(times)), result


class StageTimer:

    def __init__(self, flow, device):
        import ot_latent_model.fsm as fsm

        self.device = device
        self.seconds = dict(flow_evaluations=0.0, noise_projection=0.0, summaries=0.0, ridge=0.0)
        self.targets = [
            (flow, "push", "flow_evaluations"),
            (fsm, "projected_noise", "noise_projection"),
            (fsm, "summary", "summaries"),
            (fsm, "fixed_ridge", "ridge"),
        ]
        self.saved = []

    def wrap(self, function, stage):
        def timed(*args, **kwargs):
            start = now(self.device)
            result = function(*args, **kwargs)
            self.seconds[stage] += now(self.device) - start
            return result

        return timed

    def __enter__(self):
        for owner, name, stage in self.targets:
            self.saved.append((owner, name, getattr(owner, name), name in vars(owner)))
            setattr(owner, name, self.wrap(getattr(owner, name), stage))
        return self

    def __exit__(self, *error):
        for owner, name, original, own in reversed(self.saved):
            if own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)  # flow.push shadowed the class method


def find_case(settings, where):
    from ot_latent_model.datasets import cases

    selected = [case for case in cases(settings) if all(case.get(key) == value for key, value in where.items())]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one case for {where}, found {len(selected)}")
    return selected[0]


def recorder(column, case, rows):
    def record(quantity, value, unit="s", note=""):
        rows.append(
            dict(
                column=column["name"],
                study=column["study"],
                case_id=case["case_id"],
                quantity=quantity,
                value=value,
                unit=unit,
                note=note,
            )
        )
        shown = f"{value:.4g}" if isinstance(value, float) else str(value)
        print(f"  {column['name']:13s} {quantity:44s} {shown:>12s} {unit} {note}", flush=True)

    return record


def time_column(column, device, smoke, check):
    from ot_latent_model.baselines import fit_baseline
    from ot_latent_model.datasets import model_path, prepare_case
    from ot_latent_model.evaluation import evaluate
    from ot_latent_model.flows import load_flow
    from ot_latent_model.fsm import fit_fsm
    from ot_latent_model.io import seed
    from ot_latent_model.results import read_metrics
    from ot_latent_model.workflow import effective_settings, load_settings, method_settings_for

    settings = effective_settings(load_settings(column["study"]), smoke=smoke)
    case = find_case(settings, column["where"])
    observations, query, evaluation = prepare_case(settings, case)
    d, n, m = len(query), len(observations), case["dimension"]
    dtype = settings["model"]["dtype"]
    if dtype == "auto":
        dtype = "float64" if d <= 8 else "float32"
    flow = load_flow(model_path(settings, case), device=device, dtype=dtype, steps=int(settings["model"]["steps"]))
    rank = min(settings["model"]["rank"], d)
    geometry_seed = seed(settings["seed"], "geometry", case["query_id"])
    method_settings = {
        method: method_settings_for(settings, case, method)
        for method in ["fsm", "local_pca", "pullback_pca", "jacobian_svd", "mmls"]
    }
    rows = []
    record = recorder(column, case, rows)

    def stage(quantity, function):
        try:
            seconds, result = measure(function, device)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            record(quantity, float("nan"), note=f"failed: {error}")
            return float("nan"), None
        record(quantity, seconds)
        return seconds, result

    fsm = method_settings["fsm"]
    for quantity, value in [
        ("ambient_dimension", d),
        ("observations", n),
        ("chart_dimension", m),
        ("loading_rank", rank),
        ("rk4_steps", flow.steps),
        ("fsm_updates", int(fsm["updates"])),
        ("fsm_datasets", int(fsm["datasets"])),
        ("fsm_simulated_observations", int(fsm["updates"]) * int(fsm["datasets"]) * n),
    ]:
        record(quantity, value, unit="count")

    flow.inverse(query)  
    inversion, center = stage("query_inversion", lambda: flow.inverse(query))
    if center is None:
        return rows
    frame_k, geometry = stage("frame_rank_k", lambda: flow.frame(query, rank, seed=geometry_seed))
    if d <= DENSE_LIMIT:
        frame_m, narrow = frame_k, geometry
        record("frame_rank_m", frame_m, note="the same dense computation as frame_rank_k")
    else:
        frame_m, narrow = stage("frame_rank_m", lambda: flow.frame(query, m, seed=geometry_seed))

    stage(
        "local_pca_total",
        lambda: fit_baseline("local_pca", observations, query, None, None, m, method_settings["local_pca"]),
    )
    stage("mmls_total", lambda: fit_baseline("mmls", observations, query, None, None, m, method_settings["mmls"]))
    pullback, _ = stage(
        "pullback_pca_fit",
        lambda: fit_baseline(
            "pullback_pca", observations, query, flow, dict(center=center), m, method_settings["pullback_pca"]
        ),
    )
    record("pullback_pca_total", inversion + pullback)
    if narrow is None:
        record("jacobian_svd_total", float("nan"), note="failed: no rank-m frame")
    else:
        chart_time, _ = stage(
            "jacobian_svd_fit",
            lambda: fit_baseline(
                "jacobian_svd", observations, query, flow, narrow, m, method_settings["jacobian_svd"]
            ),
        )
        record("jacobian_svd_total", frame_m + chart_time)

    if geometry is None:
        record("ours_total", float("nan"), note="failed: no rank-k frame")
        return rows
    try:
        with StageTimer(flow, device) as stages:
            start = now(device)
            chart, info = fit_fsm(observations, query, flow, geometry, m, fsm)
            loop = now(device) - start
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        record("ours_total", float("nan"), note=f"failed: {error}")
        return rows
    parts = stages.seconds
    record("fsm_loop", loop)
    for stage, seconds in parts.items():
        record("fsm_" + stage, seconds)
    record("fsm_other", loop - sum(parts.values()))
    record("fsm_simulation", parts["flow_evaluations"] + parts["noise_projection"])
    record("fsm_score_estimation", parts["summaries"] + parts["ridge"])
    record("fsm_per_update_median", float(np.median([step["seconds"] for step in info["trace"]])))
    record("ours_total", frame_k + loop)

    if check:
        start = now(device)
        scores, _ = evaluate(chart, evaluation, query, case, settings)
        record("scoring_fsm", now(device) - start, note="not part of any fit time")
        published = read_metrics(REPO / "experiments" / column["study"] / "metrics.csv")
        published = published[(published.case_id == case["case_id"]) & (published.method == "fsm")]
        for score in scores:
            label = f"{score['metric']}:{score['view']}"
            saved = published[(published.metric == score["metric"]) & (published["view"] == score["view"])]
            reference = float(saved.value.iloc[0]) if len(saved) == 1 and bool(saved.available.iloc[0]) else None
            value = float(score["value"]) if score["available"] else None
            if smoke:
                note = "smoke budget: not comparable with the published value"
            elif reference is None or value is None:
                note = "unavailable: " + (score["reason"] or "no published score")
            else:
                agrees = abs(value - reference) <= 1e-5 + 0.01 * abs(reference)
                note = "reproduces the published value" if agrees else "DIFFERS from the published value"
            record("published:" + label, float("nan") if reference is None else reference, unit="score")
            record("reproduced:" + label, float("nan") if value is None else value, unit="score", note=note)
    return rows


def time_pretraining(column, device, smoke, output, limit_minutes):
    from ot_latent_model.training import train
    from ot_latent_model.workflow import effective_settings, load_settings

    settings = effective_settings(load_settings(column["study"]), smoke=smoke, train=True)
    case = find_case(settings, column["where"])
    updates = int(settings["training"]["updates"])
    rows = []
    record = recorder(column, case, rows)

    def run(folder, stop_after=None):
        start = now(device)
        train(settings, dict(case), folder, device=device, stop_after=stop_after)
        return now(device) - start

    record("pretraining_updates", updates, unit="count")
    projected = None
    warm, middle, last = PROBE_UPDATES
    if updates > 2 * last:
        probe = output / "pretraining" / (column["name"] + "_probe")
        run(probe, warm)
        first = run(probe, middle)
        second = run(probe, last)
        per_update = max(second - first, 0.0) / (last - 2 * middle + warm)
        projected = max(first - (middle - warm) * per_update, 0.0) + updates * per_update
        record("pretraining_projected", projected, note=f"low estimate, from the rate of updates {warm}-{last}")
    if projected is not None and projected > 60 * limit_minutes:
        record("pretraining", float("nan"), note=f"skipped: projected above the {limit_minutes:g}-minute limit")
    else:
        record("pretraining", run(output / "pretraining" / column["name"]), note="one uninterrupted training run")
    return rows


def write(output, rows, environment):
    with (output / "timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["column", "study", "case_id", "quantity", "value", "unit", "note"])
        writer.writeheader()
        writer.writerows(rows)
    (output / "environment.json").write_text(json.dumps(environment, indent=2, sort_keys=True) + "\n")


def print_table(rows):
    seconds = {(row["column"], row["quantity"]): row["value"] for row in rows if row["unit"] == "s"}
    names = list(dict.fromkeys(row["column"] for row in rows))
    order = [
        "query_inversion",
        "frame_rank_k",
        "fsm_loop",
        "fsm_flow_evaluations",
        "fsm_noise_projection",
        "fsm_summaries",
        "fsm_ridge",
        "fsm_other",
        "fsm_simulation",
        "fsm_score_estimation",
        "ours_total",
        "local_pca_total",
        "pullback_pca_total",
        "jacobian_svd_total",
        "mmls_total",
        "pretraining",
    ]
    print("\nSeconds" + " " * 19 + "".join(f"{name:>14s}" for name in names))
    for quantity in order:
        values = [seconds.get((name, quantity)) for name in names]
        if all(value is None for value in values):
            continue
        print(f"{quantity:26s}" + "".join(f"{'-' if value is None else format(value, '.4g'):>14s}" for value in values))
    flagged = [row for row in rows if "DIFFERS" in row["note"] or row["note"].startswith(("failed", "skipped"))]
    for row in flagged:
        print(f"NOTE {row['column']} {row['quantity']}: {row['note']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [column["name"] for column in COLUMNS + PRETRAINING_ONLY]
    parser.add_argument("--output", type=Path, required=True, help="New or empty folder for the timing tables")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--columns", nargs="+", choices=names, help="Restrict to these columns (default: all)")
    parser.add_argument("--pretraining", action="store_true", help="Also retrain each flow once and time it")
    parser.add_argument("--skip-fits", action="store_true", help="Time pretraining only")
    parser.add_argument(
        "--pretraining-limit",
        type=float,
        default=20.0,
        metavar="MINUTES",
        help="Skip a full pretraining run projected to take longer than this (default: 20)",
    )
    parser.add_argument("--skip-check", action="store_true", help="Do not score the FSM fit against the saved table")
    parser.add_argument("--smoke", action="store_true", help="Two FSM updates and four training updates: plumbing only")
    args = parser.parse_args()
    if args.skip_fits and not args.pretraining:
        parser.error("--skip-fits leaves nothing to do without --pretraining")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; choose --device cpu")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("--output must be a new or empty folder")
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    # The same arithmetic and threading as `python -m ot_latent_model run`.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cuda = args.device == "cuda"
    environment = dict(
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        device=args.device,
        cuda=torch.version.cuda if cuda else None,
        gpu=torch.cuda.get_device_name(0) if cuda else None,
        machine=platform.machine(),
        processor=platform.processor(),
        cpu_count=os.cpu_count(),
        threads=torch.get_num_threads(),
        smoke=args.smoke,
        columns=args.columns,
        pretraining=args.pretraining,
    )

    def selected(columns):
        return [column for column in columns if not args.columns or column["name"] in args.columns]

    rows = []
    if not args.skip_fits:
        for column in selected(COLUMNS):
            print(f"Timing {column['name']} ({column['study']})", flush=True)
            rows.extend(time_column(column, args.device, args.smoke, not args.skip_check))
            write(output, rows, environment)
    if args.pretraining:
        for column in selected(COLUMNS + PRETRAINING_ONLY):
            print(f"Pretraining {column['name']} ({column['study']})", flush=True)
            rows.extend(time_pretraining(column, args.device, args.smoke, output, args.pretraining_limit))
            write(output, rows, environment)
    if not rows:
        parser.error("No column selected")
    print_table(rows)
    print(f"\nWrote {output / 'timing.csv'}" + (" (smoke budget: plumbing check only)" if args.smoke else ""))


if __name__ == "__main__":
    main()
