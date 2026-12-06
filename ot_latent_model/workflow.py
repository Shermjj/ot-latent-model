import fcntl
import json
import platform
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from math import comb
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

from .baselines import fit_baseline
from .datasets import cases, fixed_geometry, input_paths, model_path, prepare_case, select_cases
from .evaluation import evaluate, likelihood
from .flows import load_flow
from .fsm import fit_fsm
from .geometry import Chart
from .io import ROOT, digest, file_hash, read_json, relative, resolve, save_arrays, seed, write_json
from .mmls import MMLSConfig, MMLSProjector
from .results import write_tables

FLOW_METHODS = {"fsm", "pullback_pca", "jacobian_svd"}
AMBIENT = {
    "circle2d": 2,
    "spheres": 6,
    "mnist": 784,
    "frey_faces": 560,
    "head_turning": 1024,
    "coil20": 16384,
    "double_ring": 2,
}


@contextmanager
def locked(folder, *, wait=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _load_json(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate settings key: {key}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(), object_pairs_hook=unique_keys)


def load_settings(study):
    path = Path(study)
    if path.suffix != ".json":
        path = ROOT / "experiments" / study / "settings.json"
    overrides = _load_json(path)
    settings = _load_json(Path(__file__).with_name("defaults.json"))
    if not isinstance(overrides, dict):
        raise ValueError("Study settings must be a JSON object")
    for key, value in overrides.items():
        both = isinstance(value, dict) and isinstance(settings.get(key), dict)
        settings[key] = dict(settings[key], **value) if both else value
    validate_settings(settings)
    return settings


def validate_settings(settings):
    try:
        json.dumps(settings, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Settings must contain finite JSON values") from error
    defaults = read_json(Path(__file__).with_name("defaults.json"))
    allowed = set(defaults) | {
        "study",
        "dataset",
        "conditions",
        "queries",
        "grid",
        "panels",
        "noise_sd",
        "pool_size",
        "mode",
        "illustration",
        "data_role",
    }
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError("Unknown settings: " + ", ".join(sorted(map(str, unknown))))
    for section in ["model", "fsm", "baselines", "evaluation", "statistics", "training"]:
        values = settings.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be an object")
        extra = {"path"} if section == "model" else {"seed"} if section == "training" else set()
        unknown = set(values) - set(defaults[section]) - extra
        if unknown:
            raise ValueError(f"Unknown {section} settings: " + ", ".join(sorted(map(str, unknown))))

    def number(value, name, *, minimum=0, integer=False, positive=False):
        valid_type = type(value) is int if integer else type(value) in {int, float}
        if not valid_type or not np.isfinite(value) or value < minimum or (positive and value == 0):
            requirement = "positive" if positive else f"at least {minimum}"
            kind = "integer" if integer else "number"
            raise ValueError(f"{name} must be a finite {kind} {requirement}")

    study = settings.get("study")
    if not isinstance(study, str) or not study or Path(study).is_absolute() or ".." in Path(study).parts:
        raise ValueError("study must be a nonempty relative path without ..")
    if settings.get("dataset") not in set(AMBIENT) | {"curves"}:
        raise ValueError("Unknown dataset: " + str(settings.get("dataset")))
    if settings.get("data_role", "main") not in {"main", "development"}:
        raise ValueError("data_role must be main or development")
    mode = settings.get("mode", "benchmark")
    if mode not in {"benchmark", "likelihood", "spectrum", "illustration"}:
        raise ValueError("Unknown mode: " + str(mode))
    methods = settings.get("methods")
    supported = FLOW_METHODS | {"local_pca", "mmls"}
    if not isinstance(methods, list) or any(type(method) is not str or method not in supported for method in methods):
        raise ValueError("methods must list supported method names")
    if len(set(methods)) != len(methods):
        raise ValueError("Duplicate method")
    if (not methods and mode not in {"spectrum", "illustration"}) or (mode == "likelihood" and methods != ["fsm"]):
        raise ValueError("methods do not match the study mode")
    for name in ["seed", "repeats", "pool_size"]:
        if name in settings:
            number(settings[name], name, integer=True, minimum=0 if name == "seed" else 1)
    queries = settings.get("queries")
    if not isinstance(queries, list) or not queries or any(type(query) not in {str, int} for query in queries):
        raise ValueError("queries must be a nonempty list of string or integer IDs")
    if len({str(query) for query in queries}) != len(queries):
        raise ValueError("Duplicate query ID")
    if settings["dataset"] == "curves" and any(query not in fixed_geometry()["curves"] for query in queries):
        raise ValueError("Unknown curve query")
    if settings["dataset"] == "mnist":
        for query in queries:
            parts = str(query).split(":")
            setups = {"rotation", "rotation_width", "identities10_rotation"}
            if len(parts) != 2 or not parts[0].isdigit() or parts[1] not in setups:
                raise ValueError("MNIST queries must be template_id:setup")
    if "noise_sd" in settings:
        number(settings["noise_sd"], "noise_sd")
    for section, names in {
        "model": ["rank", "steps"],
        "fsm": ["updates", "datasets", "checkpoint_every"],
        "baselines": ["mmls_degree", "mmls_updates"],
        "evaluation": ["projection_starts", "projection_updates", "surface_max_nodes", "likelihood_max_nodes"],
        "training": [
            "count",
            "validation_count",
            "updates",
            "batch_size",
            "hidden_dim",
            "validation_batches",
            "save_every",
        ],
    }.items():
        for name in names:
            number(settings[section][name], f"{section}.{name}", integer=True, minimum=1)
    mmls_starts = settings["evaluation"].get("mmls_projection_starts")
    if mmls_starts is not None:
        number(mmls_starts, "evaluation.mmls_projection_starts", integer=True, minimum=1)
    for name in ["width", "ridge", "feature_floor", "initial_spread_multiplier"]:
        number(settings["fsm"][name], "fsm." + name, positive=True)
    for name in ["learning_rate", "final_learning_rate", "normal_multiplier", "tangent_multiplier"]:
        number(settings["fsm"][name], "fsm." + name)
    for name in ["known_noise_sd", "initial_cap"]:
        if settings["fsm"][name] is not None:
            number(settings["fsm"][name], "fsm." + name, positive=name == "initial_cap")
    if settings["fsm"]["datasets"] < 4 or settings["fsm"]["datasets"] % 2:
        raise ValueError("fsm.datasets must be even and at least 4")
    if settings["fsm"]["summary"] not in {"full", "diagonal", "projected"}:
        raise ValueError("Unknown fsm.summary")
    initializations = {"random", "pullback", "local_pca"}
    if settings["fsm"]["initialization"] not in initializations:
        raise ValueError("Unknown fsm.initialization")
    if settings["model"]["dtype"] not in {"auto", "float32", "float64"} or settings["model"]["grid"] not in {
        "linear",
        "cosine",
    }:
        raise ValueError("Unsupported model.dtype or model.grid")
    if "path" in settings["model"] and (
        not isinstance(settings["model"]["path"], str) or not settings["model"]["path"]
    ):
        raise ValueError("model.path must be a nonempty string")
    pullback_rank = settings["baselines"]["pullback_rank"]
    if pullback_rank != "full":
        number(pullback_rank, "baselines.pullback_rank", integer=True, minimum=1)
    number(settings["baselines"]["mmls_bandwidth"], "baselines.mmls_bandwidth", positive=True)
    if settings["statistics"]["unit"] not in {"repeat", "template_repeat", "training_seed"}:
        raise ValueError("Unknown statistics.unit")
    if settings["statistics"]["interval"] not in {"student_t", "iqr"}:
        raise ValueError("Unknown statistics.interval")
    for name in ["curve_resolutions", "surface_levels", "likelihood_partitions"]:
        values = settings["evaluation"][name]
        if not isinstance(values, list) or len(values) < 2 or any(type(value) is not int for value in values):
            raise ValueError(f"evaluation.{name} must list at least two integers")
        for value in values:
            number(value, f"evaluation.{name}", integer=True, minimum=2)
        if name == "likelihood_partitions":
            if len(values) != 2 or values[0] == values[1]:
                raise ValueError("evaluation.likelihood_partitions must contain two distinct integers")
        elif values != sorted(set(values)):
            raise ValueError(f"evaluation.{name} must be increasing without duplicates")
    for name in [
        "relative_tolerance",
        "absolute_tolerance",
        "radius",
        "smoothing",
        "likelihood_tolerance",
        "likelihood_extent",
    ]:
        number(settings["evaluation"][name], "evaluation." + name, positive=name != "absolute_tolerance")
    if type(settings["evaluation"]["refine_flow"]) is not bool:
        raise ValueError("evaluation.refine_flow must be a boolean")
    views = settings["evaluation"]["views"]
    if not isinstance(views, dict) or not views:
        raise ValueError("evaluation.views must be a nonempty object")
    for value in views.values():
        if isinstance(value, str) and value not in {"0.8r", "acquisition"}:
            raise ValueError("Unknown evaluation view radius")
        if not isinstance(value, str):
            number(value, "evaluation.views radius", positive=True)
        if value == "acquisition" and settings["dataset"] != "mnist":
            raise ValueError("evaluation view acquisition requires the MNIST scoring radius")

    conditions = settings.get("conditions")
    grid = settings.get("grid", {})
    if not isinstance(conditions, list) or not conditions or not all(isinstance(item, dict) for item in conditions):
        raise ValueError("conditions must be a nonempty list of objects")
    if not isinstance(grid, dict) or any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("grid must map condition names to nonempty lists")
    condition_keys = (
        set(defaults["fsm"])
        | set(defaults["baselines"])
        | {
            "count",
            "dimension",
            "radius",
            "noise_sd",
            "training_seed",
            "checkpoint",
            "observation_repeat",
            "family",
            "sweep",
            "x",
            "label",
            "query_angle",
        }
    )
    for condition in [*conditions, grid]:
        unknown = set(condition) - condition_keys
        if unknown:
            raise ValueError("Unknown condition settings: " + ", ".join(sorted(unknown)))
    declared = cases(settings)
    if len({case["case_id"] for case in declared}) != len(declared):
        raise ValueError("Duplicate declared case")
    for case in declared:
        if "query_angle" in case and (settings["dataset"] != "mnist" or type(case["query_angle"]) not in {int, float}):
            raise ValueError("condition.query_angle requires a numeric MNIST angle")
        if case.get("initialization", settings["fsm"]["initialization"]) not in initializations:
            raise ValueError("Unknown condition.initialization")
        for name in ["count", "dimension"]:
            number(case[name], "condition." + name, integer=True, minimum=1)
        number(case["radius"], "condition.radius", positive=True)
        if case["count"] <= case["dimension"]:
            raise ValueError("condition.count must exceed condition.dimension")
        for name in ["noise_sd", "known_noise_sd", "normal_multiplier", "tangent_multiplier"]:
            if case.get(name) is not None:
                number(case[name], "condition." + name)
        for name in ["training_seed", "observation_repeat", "checkpoint"]:
            if name in case:
                number(case[name], "condition." + name, integer=True)
        for name in ["updates", "datasets", "checkpoint_every", "mmls_updates"]:
            if name in case:
                number(case[name], "condition." + name, integer=True, minimum=1)
        for name in ["width", "ridge", "feature_floor", "initial_spread_multiplier", "mmls_bandwidth"]:
            if name in case:
                number(case[name], "condition." + name, positive=True)
        if "datasets" in case and (case["datasets"] < 4 or case["datasets"] % 2):
            raise ValueError("condition.datasets must be even and at least 4")
        if settings["dataset"] == "curves":
            ambient = fixed_geometry()["curves"][case["query_id"]]["dimension"]
        else:
            ambient = AMBIENT[settings["dataset"]]
        if "fsm" in methods and case["dimension"] > min(settings["model"]["rank"], ambient - 1):
            raise ValueError("condition.dimension exceeds the FSM loading rank or ambient dimension")
        if settings["dataset"] in {"circle2d", "curves", "mnist"} and case["dimension"] != 1:
            raise ValueError("Curve studies require condition.dimension=1")
        if "mmls" in methods:
            degree = case.get("mmls_degree", settings["baselines"]["mmls_degree"])
            number(degree, "condition.mmls_degree", integer=True, minimum=1)
            if case["count"] < comb(case["dimension"] + degree, degree):
                raise ValueError("condition.count is too small for the MMLS degree and dimension")


def effective_settings(settings, *, smoke=False, train=False):
    settings = json.loads(json.dumps(settings))
    if smoke:
        settings["fsm"].update(updates=2, datasets=8, save_updates=[0, 1, 2])
        settings["evaluation"].update(
            curve_resolutions=[16, 32, 64], projection_updates=20, mmls_projection_starts=None, refine_flow=False
        )
        if train:
            settings["training"].update(
                count=64,
                validation_count=32,
                updates=4,
                batch_size=16,
                checkpoints=[],
                validation_batches=2,
                save_every=1,
            )
    validate_settings(settings)
    return settings


def _model_file(settings, case):
    return resolve(case.get("model_path", str(model_path(settings, case))))


def _check_assets(settings, selected, *, train=False):
    paths = set(input_paths(settings))
    if not train:
        paths.update(_model_file(settings, case) for case in selected)
    missing = sorted(relative(path) for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError("Missing data files: " + ", ".join(missing) + "; or pass --train to train new maps")


def plan(settings, *, panel=None, pilot=False, smoke=False, case_ids=None):
    settings = effective_settings(settings, smoke=smoke)
    declared, selected = select_cases(settings, panel=panel, pilot=pilot, case_ids=case_ids)
    if smoke:
        selected = selected[:1]
    _check_assets(settings, selected)
    return dict(
        study=settings["study"],
        dataset=settings["dataset"],
        cases=len(selected),
        declared_cases=len(declared),
        panel=panel,
        scope="smoke" if smoke else "pilot" if pilot or case_ids else "full",
        fitting_budget={key: settings["fsm"][key] for key in ["updates", "datasets"]}
        if "fsm" in settings["methods"]
        else None,
        evaluation_budget=settings["evaluation"],
        panels=list(settings.get("panels", {})),
        methods=settings["methods"],
        declared_repeats=settings["repeats"],
        selected_repeats=sorted({case["repeat"] for case in selected}),
        selected_queries=sorted({case["query_id"] for case in selected}),
        mode=settings.get("mode", "benchmark"),
        example_case=selected[0],
    )


@lru_cache(16)
def frozen_flow(path, device, dtype, steps, fingerprint):
    return load_flow(path, device=device, dtype=dtype, steps=steps)


def _query_geometry(flow, query, rank, geometry_seed, path):
    with locked(path.with_suffix("")):
        if path.exists():
            with np.load(path) as data:
                return {name: data[name].copy() for name in data.files}
        geometry = flow.frame(query, rank, seed=geometry_seed)
        save_arrays(path, **geometry)
        return geometry


def _record(case, method, metric, view, value=None, available=False, reason="", **extra):
    return dict(
        case,
        method=method,
        metric=metric,
        view=view,
        value=value,
        available=bool(available),
        reason=reason,
        update=-1,
        **extra,
    )


def _mmls_config(settings):
    return MMLSConfig(
        degree=int(settings["mmls_degree"]),
        bandwidth_scale=float(settings["mmls_bandwidth"]),
        ridge=1e-08,
        tolerance=1e-07,
        max_iterations=int(settings["mmls_updates"]),
        coordinate_relaxation=0.5,
    )


def load_fit(method, flow, folder, method_settings=None):
    folder = Path(folder)
    state_path = folder / "state.npz"
    metadata = read_json(folder / "fit.json")
    if metadata["method"] != method or metadata["identity"] != folder.name:
        raise ValueError("Fit metadata does not match the requested method/identity")
    if method_settings is not None and metadata["settings"] != method_settings:
        raise ValueError("Fit settings differ from the requested identity")
    if metadata["state_sha256"] != file_hash(state_path):
        raise ValueError("Fit artifact changed")
    info = {}
    with np.load(state_path) as state:
        chart = Chart(state["center"], state["loading"], flow=flow if method in FLOW_METHODS else None)
        if method == "mmls" and "support" in state:
            chart.span, chart.offset = state["span"], state["offset"]
            chart.projector = MMLSProjector(
                state["support"],
                chart.dimension,
                _mmls_config(metadata["settings"]),
                anchor=np.zeros(chart.span.shape[1]),
            )
        if method == "fsm":
            info = dict(
                sigma=float(state["sigma"]),
                tau=float(state["tau"]),
                trajectory={
                    int(step): loading for step, loading in zip(state["trajectory_steps"], state["trajectory_loadings"])
                },
            )
    return chart, info


def _fit_method(method, observations, query, flow, geometry, dimension, method_settings, folder):
    with locked(folder):
        state_path = folder / "state.npz"
        metadata_path = folder / "fit.json"
        if state_path.exists() and metadata_path.exists():
            return load_fit(method, flow, folder, method_settings)
        started = time.monotonic()
        info = {}
        if method == "fsm":
            chart, info = fit_fsm(
                observations, query, flow, geometry, dimension, method_settings, checkpoint=folder / "optimizer.npz"
            )
            steps = sorted(info["trajectory"])
            save_arrays(
                state_path,
                center=chart.center,
                loading=chart.loading,
                initial_loading=info["initial_loading"],
                sigma=np.array(info["sigma"]),
                tau=np.array(info["tau"]),
                trajectory_steps=np.array(steps),
                trajectory_loadings=np.stack([info["trajectory"][s] for s in steps]),
            )
            write_json(folder / "trace.json", info["trace"])
        else:
            chart = fit_baseline(method, observations, query, flow, geometry, dimension, method_settings)
            chart.save(state_path)
        write_json(
            metadata_path,
            dict(
                method=method,
                identity=folder.name,
                seconds=time.monotonic() - started,
                state_sha256=file_hash(state_path),
                settings=method_settings,
            ),
        )
    return chart, info


def _save_example(chart, evaluation, observations, query, case, method, folder, settings):
    interval = evaluation.get("interval", [-case["radius"], case["radius"]])
    truth = evaluation["truth"].points(np.linspace(*interval, 128))
    if len(query) == 784:
        from .evaluation import project

        targets = evaluation["truth"].points(np.linspace(*interval, 7))
        prediction, converged = project(chart, targets, iterations=settings["evaluation"]["projection_updates"])
        save_arrays(folder / (method + "_display.npz"), truth=targets, estimate=prediction, converged=converged)
    else:
        speed = np.linalg.norm(chart.jacobians(np.zeros((1, chart.dimension)))[0])
        extent = np.linalg.norm(observations - query, axis=1).max() / max(speed, 1e-12)
        estimate = chart.points(np.linspace(-extent, extent, 128)[:, None])
        save_arrays(
            folder / (method + "_display.npz"), truth=truth, estimate=estimate, observations=observations, query=query
        )


def method_settings_for(settings, case, method):
    method_settings = dict(settings["fsm"] if method == "fsm" else settings["baselines"])
    method_settings.update({k: case[k] for k in method_settings if k in case})
    if method == "fsm":
        for name in ["known_noise_sd", "normal_multiplier", "tangent_multiplier"]:
            if name in case:
                method_settings[name] = case[name]
            if method_settings.get(name) is not None:
                method_settings[name] = float(method_settings[name])
        # MNIST flow variants pair local draws by physical template, not by flow setup.
        query = case["query_id"].split(":")[0] if settings["dataset"] == "mnist" else case["query_id"]
        method_settings["seed"] = seed(settings["seed"], "fsm", query, case.get("observation_repeat", case["repeat"]))
    return method_settings


def _run_case(arguments):
    output, settings, case, device = arguments
    torch.set_num_threads(1)
    output = Path(output)
    folder = output / "cases" / case["case_id"]
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        saved = read_json(complete)
        for name, expected in saved["files"].items():
            if file_hash(folder / name) != expected:
                raise ValueError("Completed case artifact changed")
        return saved
    run_manifest = read_json(output / "manifest.json")
    observations, query, evaluation = prepare_case(settings, case)
    save_arrays(
        folder / "observations.npz",
        observations=observations,
        query=query,
        support_ids=evaluation.get("support_ids", np.array([], int)),
        target_ids=evaluation.get("target_ids", np.array([], int)),
        targets=evaluation.get("targets", np.empty((0, len(query)))),
        pixel_scale=np.asarray(evaluation.get("pixel_scale", 1.0)),
    )
    path = _model_file(settings, case)
    if not path.is_file():
        raise FileNotFoundError(f"Missing model {path}; restore the data files or pass --train")
    dtype = settings["model"]["dtype"]
    if dtype == "auto":
        dtype = "float64" if len(query) <= 8 else "float32"
    fingerprint = file_hash(path)
    if run_manifest["models"].get(relative(path)) != fingerprint:
        raise ValueError("Model file changed during the run")
    flow = frozen_flow(str(path), device, dtype, int(settings["model"]["steps"]), fingerprint)
    rank = min(settings["model"]["rank"], len(query))
    geometry_seed = seed(settings["seed"], "geometry", case["query_id"])
    key = digest([fingerprint, flow.steps, str(flow.dtype), query, rank, geometry_seed, device])[:24]
    geometry_path = output / "geometry" / (key + ".npz")
    geometry_error = None
    geometry = None
    rows = []
    fits = {}
    fit_errors = []
    illustration_errors = []
    evaluation_cache = []
    progress_path = folder / "progress.json"
    completed_methods = read_json(progress_path) if progress_path.exists() else {}
    if settings.get("mode") == "spectrum":
        if len(query) > 64:
            raise ValueError("Full spectrum is restricted to low-dimensional maps")
        names = ["singular_min", "singular_max", "singular_ratio"]
        try:
            geometry = _query_geometry(flow, query, rank, geometry_seed, geometry_path)
            singular = np.linalg.svd(flow.jvp(geometry["center"], np.eye(len(query))), compute_uv=False)
            values = [singular[-1], singular[0], singular[-1] / singular[0]]
            if settings["evaluation"]["refine_flow"]:
                fine = flow.refined()
                center = fine.inverse(query)
                refined = np.linalg.svd(fine.jvp(center, np.eye(len(query))), compute_uv=False)
                comparison = np.array([refined[-1], refined[0], refined[-1] / refined[0]])
                tolerance = settings["evaluation"]["absolute_tolerance"] + settings["evaluation"][
                    "relative_tolerance"
                ] * abs(comparison)
                if np.any(abs(np.array(values) - comparison) > tolerance):
                    raise ValueError("Spectrum integration refinement unresolved")
            for metric, value in zip(names, values):
                rows.append(_record(case, "flow", metric, "query", float(value), True))
        except (ValueError, np.linalg.LinAlgError) as error:
            rows.extend(_record(case, "flow", metric, "query", reason=str(error)) for metric in names)
    elif settings.get("mode") == "illustration" and (not settings["methods"]):
        angle = np.linspace(0, 2 * np.pi, 256, endpoint=False)
        rings = np.concatenate([r * np.c_[np.cos(angle), np.sin(angle)] for r in [0.6, 1.2]])
        pulled = flow.inverse(rings)
        save_arrays(folder / "illustration.npz", observations=observations, truth=rings, pulled=pulled)
        residual = float(np.max(abs(flow.forward(pulled) - rings)))
        rows.append(_record(case, "flow", "inverse_residual", "query", residual, True))
    for method in settings["methods"]:
        method_settings = method_settings_for(settings, case, method)
        # Identical fitting problems share one fit.
        fit_id = digest(
            dict(
                observations=observations,
                query=query,
                model=fingerprint,
                steps=flow.steps,
                dtype=str(flow.dtype),
                method=method,
                dimension=case["dimension"],
                settings=method_settings,
                geometry_id=key,
                backend=device,
            )
        )[:24]
        fit_folder = output / "fits" / fit_id
        if method in completed_methods:
            saved = completed_methods[method]
            if saved["fit_id"] != fit_id:
                raise ValueError("Completed method has a different fit identity")
            for name, expected in saved["files"].items():
                if file_hash(folder / name) != expected:
                    raise ValueError("Completed method artifact changed")
            if saved["fit_sha256"] is not None and file_hash(fit_folder / "state.npz") != saved["fit_sha256"]:
                raise ValueError("Completed method fit changed")
            rows.extend(saved["rows"])
            fit_errors.extend(saved["fit_errors"])
            illustration_errors.extend(saved["illustration_errors"])
            evaluation_cache.extend(saved["evaluation_cache"])
            fits[method] = fit_id if saved["fit_sha256"] is not None else None
            continue
        row_start, error_start, cache_start = len(rows), len(fit_errors), len(evaluation_cache)
        illustration_start = len(illustration_errors)
        saved_fit = (fit_folder / "state.npz").exists() and (fit_folder / "fit.json").exists()
        if saved_fit:
            chart, info = load_fit(method, flow, fit_folder, method_settings)
        try:
            if not saved_fit:
                if method in FLOW_METHODS:
                    if geometry_error:
                        raise ValueError(geometry_error)
                    if geometry is None:
                        geometry = _query_geometry(flow, query, rank, geometry_seed, geometry_path)
                chart, info = _fit_method(
                    method, observations, query, flow, geometry, case["dimension"], method_settings, fit_folder
                )
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            if method in FLOW_METHODS and geometry is None:
                geometry_error = str(error)
            fit_errors.append(dict(method=method, reason=str(error)))
            if settings.get("mode") == "likelihood":
                saved_steps = {
                    step for step in method_settings["save_updates"] if 0 <= step <= method_settings["updates"]
                }
                for step in sorted({0, method_settings["updates"]} | saved_steps):
                    row = _record(case, method, "nll", "trajectory", reason=str(error))
                    row["update"] = step
                    rows.append(row)
            else:
                scores, _ = evaluate(None, evaluation, query, case, settings, failure_reason=str(error))
                rows.extend(dict(case, method=method, update=-1, **score) for score in scores)
        else:
            if settings.get("mode") == "likelihood":
                if method != "fsm":
                    raise ValueError("Likelihood trajectory uses the FSM fitter")
                for step, loading in sorted(info["trajectory"].items()):
                    try:
                        value, diagnostics = likelihood(
                            replace(chart, loading=loading),
                            observations,
                            info["sigma"],
                            info["tau"],
                            settings["evaluation"],
                        )
                        row = _record(case, method, "nll", "trajectory", value, True, diagnostics=diagnostics)
                    except ValueError as error:
                        row = _record(case, method, "nll", "trajectory", reason=str(error))
                    row["update"] = step
                    rows.append(row)
            else:
                # Scores are cached by chart and scoring problem; Jacobian-SVD's chart depends only on the query.
                scoring = {k: v for k, v in evaluation.items() if k not in {"truth", "support_ids"}}
                if "truth" in evaluation:
                    truth = evaluation["truth"]
                    scoring["truth"] = dict(
                        type=type(truth).__name__,
                        parameters=truth.provenance() if hasattr(truth, "provenance") else vars(truth),
                    )
                identity_parts = [
                    fingerprint,
                    flow.steps,
                    str(flow.dtype),
                    query,
                    chart.center,
                    chart.loading,
                    scoring,
                    case["radius"] if evaluation["kind"] == "curve" else None,
                    settings["evaluation"],
                ]
                if method != "jacobian_svd":
                    identity_parts.append(fit_id)
                identity = digest(identity_parts)
                cached = output / "evaluations" / identity[:24]
                with locked(cached):
                    record = cached / "result.json"
                    if record.exists():
                        saved = read_json(record)
                        if saved["identity"] != identity or file_hash(cached / "arrays.npz") != saved["arrays_sha256"]:
                            raise ValueError("Evaluation cache identity or checksum changed")
                        scores = saved["scores"]
                        with np.load(cached / "arrays.npz") as stored:
                            arrays = {k: stored[k].copy() for k in stored.files}
                        hit = True
                    else:
                        scores, arrays = evaluate(chart, evaluation, query, case, settings)
                        hit = False
                        if all(score["available"] for score in scores):
                            save_arrays(
                                cached / "arrays.npz", **{k: v for k, v in arrays.items() if k != "support_ids"}
                            )
                            write_json(
                                record,
                                dict(identity=identity, scores=scores, arrays_sha256=file_hash(cached / "arrays.npz")),
                            )
                    if record.exists():
                        evaluation_cache.append(
                            dict(method=method, hit=hit, path=relative(record), sha256=file_hash(record))
                        )
                if evaluation["kind"] == "image" and arrays:
                    arrays["support_ids"] = evaluation["support_ids"]
                for score in scores:
                    rows.append(dict(case, method=method, update=-1, **score))
                if arrays:
                    save_arrays(folder / (method + "_evaluation.npz"), **arrays)
            if settings.get("illustration") and evaluation["kind"] == "curve":
                try:
                    _save_example(chart, evaluation, observations, query, case, method, folder, settings)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                    illustration_errors.append(dict(method=method, reason=str(error)))
        fitted = (fit_folder / "state.npz").exists()
        fits[method] = fit_id if fitted else None
        completed_methods[method] = dict(
            fit_id=fit_id,
            fit_sha256=file_hash(fit_folder / "state.npz") if fitted else None,
            rows=rows[row_start:],
            fit_errors=fit_errors[error_start:],
            illustration_errors=illustration_errors[illustration_start:],
            evaluation_cache=evaluation_cache[cache_start:],
            files={p.name: file_hash(p) for p in folder.glob(method + "_*.npz")},
        )
        write_json(progress_path, completed_methods)
    result = dict(
        case_id=case["case_id"],
        rows=rows,
        fits=fits,
        fit_errors=fit_errors,
        illustration_errors=illustration_errors,
        evaluation_cache=evaluation_cache,
        files={
            p.name: file_hash(p)
            for p in folder.iterdir()
            if p.is_file() and p.name not in {"complete.json", "progress.json"}
        },
    )
    write_json(complete, result)
    progress_path.unlink(missing_ok=True)
    return result


def run(
    settings, *, output=None, device="cuda", workers=1, pilot=False, smoke=False, train=False, panel=None, case_ids=None
):
    if workers < 1:
        raise ValueError("At least one worker is required")
    settings = effective_settings(settings, smoke=smoke, train=train)
    declared, selected = select_cases(settings, panel=panel, pilot=pilot, case_ids=case_ids)
    if smoke:
        selected = selected[:1]
    if not selected:
        raise ValueError("No selected cases")
    if len({c["case_id"] for c in selected}) != len(selected):
        raise ValueError("Duplicate selected case")
    partial = pilot or case_ids is not None or len(selected) < len(declared)
    scope = "smoke" if smoke else "pilot" if partial else "full"
    if smoke and train and any(("checkpoint" in case for case in selected)):
        raise ValueError("Use an explicit tiny training/checkpoint settings file for a checkpoint-sweep training smoke")
    _check_assets(settings, selected, train=train)
    if device == "cuda" and (not torch.cuda.is_available()):
        raise ValueError("CUDA requested but unavailable; choose --device cpu")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = {_model_file(settings, case) for case in selected}
    models = {} if train else {relative(path): file_hash(path) for path in paths if path.is_file()}
    inputs = {relative(path): file_hash(path) for path in input_paths(settings)}
    environment = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        torch=str(torch.__version__),
        device=device,
        cuda=torch.version.cuda if device == "cuda" else None,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
    )
    request = dict(
        settings=settings,
        case_ids=[c["case_id"] for c in selected],
        declared_cases=len(declared),
        selected_cases=len(selected),
        scope=scope,
        panel=panel,
        models=models,
        inputs=inputs,
        environment=environment,
        training_requested=train,
    )
    output = Path(output) if output else ROOT / "runs" / settings["study"] / digest(request)[:16]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with locked(output, wait=False):
        if not (output / "request.json").exists() and any(path.name != ".lock" for path in output.iterdir()):
            raise ValueError("Output directory is nonempty and has no run request; choose a fresh directory")
        if (output / "request.json").exists() and read_json(output / "request.json") != json.loads(json.dumps(request)):
            raise ValueError("Run settings, inputs, or environment changed; choose a new output directory")
        write_json(output / "request.json", request)
        if train:
            from .training import train as train_model

            trained = {}
            for case in selected:
                key = str(model_path(settings, case))
                training_key = str(Path(key).parent) if "checkpoint" in case else key
                if training_key not in trained:
                    trained[training_key] = train_model(
                        settings, case, output / "models" / digest(training_key)[:16], device=device
                    )
                name = f"step_{case['checkpoint']:05d}.pt" if "checkpoint" in case else "flow.pt"
                case["model_path"] = relative(trained[training_key] / name)
        manifest = dict(request)
        manifest["models"] = {
            relative(path): file_hash(path) for path in {_model_file(settings, case) for case in selected}
        }
        manifest["case_models"] = {case["case_id"]: relative(_model_file(settings, case)) for case in selected}
        write_json(output / "manifest.json", manifest)
        # Spread each repeat across queries before reusing a query's locked cache.
        arguments = [
            (str(output), settings, case, device) for case in sorted(selected, key=lambda case: case["repeat"])
        ]
        rows = []
        errors = []
        illustration_errors = []
        started = time.monotonic()
        context = get_context("spawn").Pool(workers) if workers > 1 else nullcontext()
        try:
            with context as pool:
                iterator = pool.imap_unordered(_run_case, arguments) if pool is not None else map(_run_case, arguments)
                for count, result in enumerate(iterator, 1):
                    rows.extend(result["rows"])
                    errors.extend(result["fit_errors"])
                    illustration_errors.extend(result["illustration_errors"])
                    progress = dict(
                        completed_cases=count,
                        selected_cases=len(selected),
                        seconds=time.monotonic() - started,
                        last_case=result["case_id"],
                        fit_errors=len(errors),
                    )
                    write_json(output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
        except (Exception, KeyboardInterrupt) as error:
            write_json(
                output / "status.json",
                dict(
                    complete=False,
                    scope=scope,
                    selected_cases=len(selected),
                    completed_cases=len({r["case_id"] for r in rows}),
                    reason=str(error),
                    error=type(error).__name__,
                ),
            )
            raise
        write_tables(output, rows, settings["statistics"])
        status = dict(
            complete=True,
            scope=scope,
            selected_cases=len(selected),
            declared_cases=len(declared),
            metric_rows=len(rows),
            available_scores=sum((r["available"] for r in rows)),
            fit_errors=errors,
            illustration_errors=illustration_errors,
            seconds=time.monotonic() - started,
        )
        write_json(output / "status.json", status)
    result = dict(path=relative(output), **status)
    try:
        from .plotting import plot_results

        plot_results(output, title=settings["study"] + " (" + scope + ")", settings=settings, panel=panel)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        result["plot_error"] = f"{type(error).__name__}: {error}"
        write_json(output / "plot_error.json", dict(reason=result["plot_error"]))
    return result
