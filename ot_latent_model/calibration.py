import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from math import comb
from pathlib import Path

import numpy as np

from .datasets import cases
from .io import ROOT, digest, read_json, relative, resolve, write_json
from .workflow import load_settings, plan, validate_settings

SPECS = Path(__file__).with_name("calibration_specs.json")


def calibration_family(settings):
    if settings.get("mode") in {"spectrum", "illustration"}:
        return None
    return settings["dataset"]


def feasible_degree(maximum, count, dimension):
    while maximum > 0 and comb(dimension + maximum, maximum) > count:
        maximum -= 1
    if maximum < 1:
        raise ValueError("No feasible MMLS degree for the supplied count and dimension")
    return maximum


def calibration_plan(study):
    settings = load_settings(study)
    family = calibration_family(settings)
    if family is None:
        return dict(study=settings["study"], family=None, required=False, trials=[])
    specification = read_json(SPECS)
    definition = specification["families"][family]
    reference = load_settings(definition["study"])
    candidates = dict(
        fsm=[
            dict(ridge=definition["ridge_reference"] * multiplier) for multiplier in specification["ridge_multipliers"]
        ]
    )
    if "mmls" in reference["methods"]:
        candidates["mmls"] = [
            dict(degree_cap=degree, bandwidth=bandwidth)
            for degree in definition["degrees"]
            for bandwidth in definition["bandwidths"]
        ]
    trials = []
    for method, choices in candidates.items():
        for candidate, controls in enumerate(choices):
            for index, context in enumerate(definition["cases"]):
                trial_settings = deepcopy(reference)
                condition = {key: value for key, value in context.items() if key != "query_id"}
                trial_settings.update(
                    seed=specification["seed"],
                    repeats=max(specification["repeats"]) + 1,
                    methods=[method],
                    queries=[context["query_id"]],
                    conditions=[condition],
                    grid={},
                    panels={},
                    illustration=False,
                    data_role="development",
                )
                trial_settings["evaluation"].update(definition.get("evaluation", {}))
                if method == "fsm":
                    trial_settings["fsm"]["ridge"] = controls["ridge"]
                else:
                    trial_settings["baselines"].update(
                        mmls_degree=feasible_degree(controls["degree_cap"], context["count"], context["dimension"]),
                        mmls_bandwidth=controls["bandwidth"],
                    )
                validate_settings(trial_settings)
                plan(trial_settings)  # Checks that the frozen maps and inputs exist.
                for case in cases(trial_settings):
                    if case["repeat"] not in specification["repeats"]:
                        continue
                    trials.append(
                        dict(
                            id=f"{method}_{candidate:02d}_case{index}_repeat{case['repeat']}",
                            method=method,
                            candidate=candidate,
                            controls=controls,
                            case=case,
                            settings=trial_settings,
                            # Identical fits (same feasible degree) are executed once.
                            execution=digest([trial_settings, case["case_id"]])[:24],
                        )
                    )
    return dict(
        study=settings["study"],
        family=family,
        required=True,
        reference_study=definition["study"],
        dataset=reference["dataset"],
        seed=specification["seed"],
        repeats=specification["repeats"],
        cases=definition["cases"],
        cohort_size=len(definition["cases"]) * len(specification["repeats"]),
        candidates=candidates,
        trial_count=len(trials),
        unique_trial_count=len({trial["execution"] for trial in trials}),
        timeout_seconds=specification["timeout_seconds"],
        trials=trials,
    )


def primary_score(rows, dataset):
    if dataset in {"frey_faces", "head_turning", "coil20"}:
        wanted = {("mse", "targets")}
    elif dataset == "mnist":
        wanted = {("normalized_set_rms", "local")}
    elif dataset == "spheres":
        wanted = {("normalized_set_rms", "fixed")}
    else:
        wanted = {("normalized_set_rms", "fixed"), ("normalized_set_rms", "matched")}
    scores = [row for row in rows if (row["metric"], row["view"]) in wanted]
    complete = len(scores) == len(wanted) and {(row["metric"], row["view"]) for row in scores} == wanted
    if not complete or any(
        not row["available"] or row["value"] is None or not np.isfinite(row["value"]) for row in scores
    ):
        return None
    return float(np.mean([row["value"] for row in scores]))


def select_candidates(definition, results):
    summaries, selected = {}, {}
    for method, choices in definition["candidates"].items():
        summaries[method] = []
        for index, controls in enumerate(choices):
            trials = [t for t in definition["trials"] if t["method"] == method and t["candidate"] == index]
            values = [
                results.get(t["execution"], {}).get("score")
                if results.get(t["execution"], {}).get("status") == "scored"
                else None
                for t in trials
            ]
            available = sum(value is not None and bool(np.isfinite(value)) for value in values)
            complete = len(values) == definition["cohort_size"] and available == len(values)
            summaries[method].append(
                dict(
                    controls=controls,
                    attempted=len(values),
                    available=available,
                    mean=float(np.mean(values)) if complete else None,
                )
            )
        qualified = [index for index, candidate in enumerate(summaries[method]) if candidate["mean"] is not None]
        if len(qualified) >= 2:
            winner = min(qualified, key=lambda index: (summaries[method][index]["mean"], index))
            selected[method] = choices[winner]
    return dict(ready=len(selected) == len(definition["candidates"]), selected=selected, candidates=summaries)


def _run_trial(trial, dataset, output, device, timeout):
    folder = output / "trials" / trial["execution"]
    record = folder / "trial.json"
    if record.exists():
        return read_json(record)
    write_json(folder / "settings.json", trial["settings"])
    case_id = trial["case"]["case_id"]
    command = [sys.executable, "-u", "-m", "ot_latent_model", "run", "--study", str(folder / "settings.json")]
    command += ["--case-id", case_id, "--device", device, "--workers", "1", "--output", str(folder / "run")]
    result = dict(execution=trial["execution"], command=command, status="scored", score=None)
    try:
        with (folder / "log.txt").open("ab") as log:
            completed = subprocess.run(
                command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
    except subprocess.TimeoutExpired:
        # A timed-out trial is a recorded outcome and is not retried.
        result["status"] = "timeout"
    else:
        if completed.returncode:
            raise RuntimeError("Calibration trial failed; inspect " + str(folder / "log.txt"))
        rows = read_json(folder / "run/cases" / case_id / "complete.json")["rows"]
        result["score"] = primary_score(rows, dataset)
        if result["score"] is None:
            result["status"] = "unavailable"
            result["reasons"] = [row["reason"] for row in rows if not row["available"]]
    write_json(record, result)
    return result


def calibrate(study, output, *, device=None, workers=1, cpu_workers=1):
    definition = calibration_plan(study)
    if not definition["required"]:
        raise ValueError("This study has no local hyperparameters to calibrate")
    if workers < 1 or cpu_workers < 1:
        raise ValueError("Calibration worker counts must be positive")
    device = device or ("cpu" if definition["family"] == "circle2d" else "cuda")
    output = resolve(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    unique = {trial["execution"]: trial for trial in definition["trials"]}
    pools = dict(fsm=ThreadPoolExecutor(max_workers=workers), mmls=ThreadPoolExecutor(max_workers=cpu_workers))
    try:
        futures = {
            execution: pools[trial["method"]].submit(
                _run_trial,
                trial,
                definition["dataset"],
                output,
                device if trial["method"] == "fsm" else "cpu",
                definition["timeout_seconds"],
            )
            for execution, trial in unique.items()
        }
        results = {}
        for execution, future in futures.items():
            results[execution] = future.result()
            print(dict(completed_trials=len(results), unique_trials=len(unique)), flush=True)
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
    outcome = select_candidates(definition, results)
    record = dict(
        family=definition["family"],
        reference_study=definition["reference_study"],
        seed=definition["seed"],
        repeats=definition["repeats"],
        cases=definition["cases"],
        trials={trial["id"]: results[trial["execution"]] for trial in definition["trials"]},
        **outcome,
    )
    write_json(output / "calibration.json", record)
    return dict(path=relative(output), state="complete" if outcome["ready"] else "incomplete", **outcome)
