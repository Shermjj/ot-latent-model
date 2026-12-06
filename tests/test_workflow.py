import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_numerics import identity_flow

from ot_latent_model.datasets import cases, prepare_case
from ot_latent_model.io import ROOT, read_json, write_json
from ot_latent_model.results import aggregate, check_results, summarize
from ot_latent_model.workflow import load_settings, run


@pytest.mark.parametrize(
    "study,count",
    [
        ("synthetic/circle2d", 180),
        ("synthetic/curves", 450),
        ("synthetic/spheres", 50),
        ("images/mnist_rotation", 225),
        ("images/frey_faces", 1140),
        ("images/coil20", 300),
        ("images/mnist_variants", 675),
        ("images/mnist_noise", 150),
        ("images/head_turning", 540),
        ("ablations/noise_sensitivity", 75),
        ("ablations/likelihood", 5),
        ("ablations/flow_quality", 50),
        ("ablations/spectrum", 50),
        ("illustrations/circle_neighborhood", 4),
        ("illustrations/double_ring", 1),
    ],
)
def test_declared_grids_are_complete_and_have_unique_case_ids(study, count):
    config = load_settings(study)
    grid = cases(config)
    assert len(grid) == count
    assert len({c["case_id"] for c in grid}) == count


def test_circle_counts_are_nested_and_worker_order_does_not_choose_data():
    config = load_settings("synthetic/circle2d")
    grid = cases(config)
    a = prepare_case(config, grid[0])
    b = prepare_case(config, grid[20])
    np.testing.assert_array_equal(a[0], b[0][: len(a[0])])
    np.testing.assert_array_equal(prepare_case(config, grid[0])[0], a[0])
    assert a[0].shape == (8, 2)


def test_known_noise_sweeps_are_explicit_model_inputs():
    config = load_settings("ablations/noise_sensitivity")
    grid = cases(config)
    first = grid[0]
    assert first["normal_multiplier"] == 0 and first["known_noise_sd"] == 0.075
    zero = next(c for c in grid if c["sweep"] == "noise" and c["noise_sd"] == 0)
    observed, query, evaluation = prepare_case(config, zero)
    assert zero["known_noise_sd"] == 0
    assert np.isfinite(observed).all()


def test_only_dimension_five_sphere_uses_local_pca_initialization():
    selected = []
    for path in (ROOT / "experiments").rglob("settings.json"):
        config = load_settings(path)
        for case in cases(config):
            initializer = case.get("initialization", config["fsm"]["initialization"])
            expected = "local_pca" if config["dataset"] == "spheres" and case["dimension"] == 5 else "random"
            assert initializer == expected
            if initializer == "local_pca":
                selected.append(case)
    assert len(selected) == 10


def test_condition_initializer_rejects_unknown_name():
    from ot_latent_model.workflow import validate_settings

    config = load_settings("synthetic/spheres")
    config["conditions"][0]["initialization"] = "typo"
    with pytest.raises(ValueError, match="condition.initialization"):
        validate_settings(config)


def test_mnist_studies_share_evaluation_settings():
    primary = load_settings("images/mnist_rotation")["evaluation"]
    for study in ["images/mnist_variants", "images/mnist_noise"]:
        assert load_settings(study)["evaluation"] == primary


def test_training_seed_ablation_keeps_observations_fixed():
    config = load_settings("ablations/flow_quality")
    grid = cases(config)
    np.testing.assert_array_equal(prepare_case(config, grid[0])[0], prepare_case(config, grid[5])[0])
    assert grid[0]["condition"] == grid[5]["condition"]


def test_complete_template_means_keep_failed_replicates_unavailable():
    frame = pd.DataFrame(
        [
            dict(query_id=q, repeat=b, value=b + 1.0, available=not (q == "b" and b == 1))
            for q in ["a", "b"]
            for b in [0, 1]
        ]
    )
    result = aggregate(frame, dict(unit="template_repeat"))
    assert result["mean"] == 1 and result["n"] == 1 and np.isnan(result["se"])


def test_method_means_and_intervals_use_own_completed_repeats():
    from scipy.stats import t

    rows = []
    for repeat in range(3):
        for query, base in [("a", 0), ("b", 100)]:
            for method, offset in [("fsm", 0), ("local_pca", 0.5)]:
                rows.append(
                    dict(
                        case_id=f"{query}{repeat}",
                        query_id=query,
                        repeat=repeat,
                        condition="c",
                        method=method,
                        metric="mse",
                        view="targets",
                        update=-1,
                        value=base + repeat + offset,
                        available=not (method == "local_pca" and query == "b" and repeat == 1),
                        count=8,
                        radius=0.4,
                        dimension=1,
                    )
                )
    summary = summarize(pd.DataFrame(rows), dict(unit="template_repeat", interval="student_t")).set_index("method")
    assert summary.loc["fsm", "mean"] == pytest.approx(51.0)
    assert summary.loc["fsm", "se"] == pytest.approx(1 / np.sqrt(3))
    assert summary.loc["fsm", "high"] == pytest.approx(51 + t.ppf(0.975, 2) / np.sqrt(3))
    assert summary.loc["fsm", "n"] == 3
    assert summary.loc["local_pca", "mean"] == pytest.approx(51.5)
    assert summary.loc["local_pca", "se"] == pytest.approx(1.0)
    assert summary.loc["local_pca", "n"] == 2
    assert (summary.n_attempted == 3).all()
    assert summary.loc["local_pca", "available"] == 5
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(pd.DataFrame(rows + rows[:1]), {})


def test_common_workflow_runs_checks_and_resumes(tmp_path):
    flow = identity_flow()
    path = tmp_path / "flow.pt"
    flow.save(path)
    config = load_settings("synthetic/circle2d")
    config.update(study="test_workflow", repeats=2)
    config["model"]["path"] = str(path)
    config["model"]["steps"] = 2
    config["conditions"] = config["conditions"][:1]
    config["methods"] = ["fsm", "local_pca", "pullback_pca"]
    folder = tmp_path / "run"
    result = run(config, output=folder, device="cpu", smoke=True)
    assert result["complete"] and result["fit_errors"] == []
    assert check_results(folder)["summary_verified"]
    states = {str(p): p.stat().st_mtime_ns for p in folder.glob("fits/*/state.npz")}
    first = pd.read_csv(folder / "metrics.csv")
    from ot_latent_model.results import write_tables

    (folder / "summary.csv").unlink()
    write_tables(folder)
    pd.testing.assert_frame_equal(first, pd.read_csv(folder / "metrics.csv"))
    assert check_results(folder)["summary_verified"]
    run(config, output=folder, device="cpu", smoke=True)
    assert {str(p): Path(p).stat().st_mtime_ns for p in states} == states
    pd.testing.assert_frame_equal(first, pd.read_csv(folder / "metrics.csv"))
    observed = next((folder / "cases").glob("*/observations.npz"))
    original = observed.read_bytes()
    observed.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        check_results(folder)
    observed.write_bytes(original)
    fitted = next((folder / "fits").glob("*/state.npz"))
    fitted.write_bytes(fitted.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        check_results(folder)


def test_plot_only_import_does_not_import_torch():
    subprocess.run(
        [sys.executable, "-c", "import sys;import ot_latent_model.plotting;assert 'torch' not in sys.modules"],
        check=True,
        cwd=ROOT,
    )


def test_run_rejects_nonempty_output_without_a_request(tmp_path):
    model = tmp_path / "identity.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config["model"].update(path=str(model), steps=2)
    folder = tmp_path / "existing"
    folder.mkdir()
    saved = folder / "metrics.csv"
    saved.write_text("preserve these measurements\n")
    with pytest.raises(ValueError, match="nonempty and has no run request"):
        run(config, output=folder, device="cpu", smoke=True)
    assert saved.read_text() == "preserve these measurements\n"
    assert not (folder / "request.json").exists()


def test_image_roles_protect_fit_and_training_inputs(monkeypatch):
    from ot_latent_model import datasets

    random = np.random.default_rng(20)
    values = random.normal(size=(160, 5))
    coordinates = values.copy()
    roles = np.array(
        ["global_train"] * 20 + ["support"] * 100 + ["confirmation_targets"] * 20 + ["global_validation"] * 20
    )
    bank = dict(values=values, coordinates=coordinates, roles=roles)
    monkeypatch.setattr(datasets, "arrays", lambda path: bank)
    config = load_settings("images/frey_faces")
    case = cases(config)[0]
    case["query_id"] = "0"
    observed, query, evaluation = datasets.prepare_case(config, case)
    training = datasets.training_samples(config, case).copy()
    assert not set(evaluation["support_ids"]) & set(evaluation["target_ids"])
    values[roles == "confirmation_targets"] += 1000
    changed = datasets.prepare_case(config, case)
    np.testing.assert_array_equal(observed, changed[0])
    np.testing.assert_array_equal(query, changed[1])
    np.testing.assert_array_equal(training, datasets.training_samples(config, case))
    assert not np.array_equal(evaluation["targets"], changed[2]["targets"])


def test_coil_support_and_targets_are_disjoint_declared_views(monkeypatch):
    from ot_latent_model import datasets

    angle = np.arange(72) * 2 * np.pi / 72
    monkeypatch.setattr(datasets, "arrays", lambda path: dict(values=np.c_[np.cos(angle), np.sin(angle)]))
    config = load_settings("images/coil20")
    case = cases(config)[0]
    observed, query, evaluation = datasets.prepare_case(config, case)
    assert observed.shape == (4, 2)
    assert np.all(evaluation["support_ids"] % 2 == 0)
    assert np.all(evaluation["target_ids"] % 4 == 1)
    assert not set(evaluation["support_ids"]) & set(evaluation["target_ids"])


def test_global_training_interruption_and_completed_resume(tmp_path):
    import torch

    from ot_latent_model.training import train

    config = load_settings("synthetic/circle2d")
    config["training"].update(
        count=32,
        validation_count=16,
        updates=4,
        batch_size=8,
        hidden_dim=4,
        coupling="global",
        save_every=1,
        checkpoints=[2, 4],
    )
    config["model"]["steps"] = 2
    case = cases(config)[0]
    full = train(config, case, tmp_path / "full", device="cpu")
    train(config, case, tmp_path / "resumed", device="cpu", stop_after=2)
    resumed = train(config, case, tmp_path / "resumed", device="cpu")
    a = torch.load(full / "flow.pt", weights_only=False)
    b = torch.load(resumed / "flow.pt", weights_only=False)
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    mtime = (resumed / "flow.pt").stat().st_mtime_ns
    train(config, case, resumed, device="cpu")
    assert (resumed / "flow.pt").stat().st_mtime_ns == mtime


def test_parallel_cases_share_one_fit_safely(tmp_path):
    model = tmp_path / "identity.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config.update(study="parallel_unit_fixture", repeats=2)
    config["conditions"] = [
        dict(count=8, dimension=1, radius=0.4, label="a"),
        dict(count=8, dimension=1, radius=0.4, label="b"),
    ]
    config["model"].update(path=str(model), steps=2)
    config["fsm"].update(updates=2, datasets=8)
    config["methods"] = ["fsm", "local_pca"]
    config["evaluation"].update(refine_flow=False, curve_resolutions=[16, 32, 64])
    folder = tmp_path / "parallel"
    result = run(config, output=folder, device="cpu", workers=2)
    assert result["complete"] and not result["fit_errors"]
    assert len(list((folder / "fits").glob("*/state.npz"))) == 4
    assert check_results(folder)["cases"] == 4
    serial = tmp_path / "serial"
    run(config, output=serial, device="cpu", workers=1)
    pd.testing.assert_frame_equal(pd.read_csv(folder / "metrics.csv"), pd.read_csv(serial / "metrics.csv"))


def test_coil_training_and_validation_exclude_comparison_targets(monkeypatch):
    from ot_latent_model import datasets

    bank = dict(values=np.c_[np.arange(72), np.zeros(72)])
    monkeypatch.setattr(datasets, "arrays", lambda path: bank)
    config = load_settings("images/coil20")
    case = cases(config)[0]
    training = datasets.training_samples(config, case)
    validation = datasets.training_samples(config, case, validation=True)
    assert np.array_equal(training[:, 0], np.arange(0, 72, 2))
    assert np.array_equal(validation[:, 0], np.arange(3, 72, 4))
    assert not set(np.arange(1, 72, 4)) & set(np.r_[training[:, 0], validation[:, 0]])


def test_training_is_explicit_and_uses_a_new_model(tmp_path):
    from ot_latent_model.io import file_hash

    path = tmp_path / "frozen.pt"
    identity_flow().save(path)
    before = file_hash(path)
    config = load_settings("synthetic/circle2d")
    config.update(study="training_unit_fixture", repeats=1)
    config["model"].update(path=str(path), steps=2)
    config["training"].update(hidden_dim=4, count=32, validation_count=16, updates=4, batch_size=8, coupling="global")
    config["methods"] = ["fsm", "local_pca"]
    config["conditions"] = config["conditions"][:1]
    folder = tmp_path / "trained_run"
    result = run(config, output=folder, device="cpu", smoke=True, train=True)
    assert result["complete"] and result["scope"] == "smoke"
    assert file_hash(path) == before
    manifest = read_json(folder / "manifest.json")
    assert manifest["training_requested"]
    assert str(path) not in manifest["models"]
    assert check_results(folder)["summary_verified"]


def test_global_seed_ablation_keeps_training_and_validation_data_fixed():
    from ot_latent_model.datasets import training_samples

    config = load_settings("ablations/flow_quality")
    config["training"].update(count=32, validation_count=16)
    grid = cases(config)
    for validation in [False, True]:
        first = training_samples(config, grid[0], validation=validation)
        for case in [grid[1], grid[5]]:
            np.testing.assert_array_equal(first, training_samples(config, case, validation=validation))
    assert not np.array_equal(
        training_samples(config, grid[0])[:16], training_samples(config, grid[0], validation=True)
    )


def test_all_image_inputs_have_explicit_paths_without_loading_assets():
    from ot_latent_model.datasets import input_paths

    for study in ["images/mnist_rotation", "images/frey_faces", "images/coil20", "images/head_turning"]:
        paths = input_paths(load_settings(study))
        assert len(paths) >= 2 and all(isinstance(path, Path) for path in paths)


def test_geometry_failure_keeps_observation_only_baselines(tmp_path, monkeypatch):
    from ot_latent_model.flows import Flow

    path = tmp_path / "flow.pt"
    identity_flow().save(path)
    config = load_settings("synthetic/circle2d")
    config.update(study="geometry_failure_unit_fixture")
    config["model"].update(path=str(path), steps=2)
    config["methods"] = ["fsm", "local_pca"]
    monkeypatch.setattr(Flow, "frame", lambda *a, **kw: (_ for _ in ()).throw(ValueError("unresolved geometry")))
    folder = tmp_path / "result"
    result = run(config, output=folder, device="cpu", smoke=True)
    assert result["complete"] and len(result["fit_errors"]) == 1
    scores = pd.read_csv(folder / "metrics.csv")
    assert not scores.loc[scores.method == "fsm", "available"].any()
    assert scores.loc[scores.method == "local_pca", "available"].all()
    assert set(scores.loc[scores.method == "fsm", "metric"]) == {"normalized_set_rms", "tangent_angle"}
    assert check_results(folder)["summary_verified"]


@pytest.mark.parametrize(
    "study",
    [
        "images/frey_faces",
        "images/coil20",
        "images/head_turning",
    ],
)
def test_empirical_acquisitions_keep_roles_and_targets_fixed(study):
    """Check every declared empirical acquisition, without fitting any model."""
    from math import comb

    from ot_latent_model.datasets import input_paths

    config = load_settings(study)
    assert all(path.is_file() for path in input_paths(config))
    target_panels = {}
    for case in cases(config):
        observations, query, evaluation = prepare_case(config, case)
        assert observations.shape == (case["count"], len(query))
        assert np.isfinite(observations).all() and np.isfinite(evaluation["targets"]).all()
        support, targets = evaluation["support_ids"], evaluation["target_ids"]
        assert len(set(support)) == case["count"] and not set(support) & set(targets)
        assert len(targets) > 0
        degree = case.get("mmls_degree", config["baselines"]["mmls_degree"])
        assert case["count"] + 1 >= comb(case["dimension"] + degree, degree) + 1
        key = (case["query_id"], case["radius"]) if config["dataset"] == "coil20" else case["query_id"]
        assert target_panels.setdefault(key, tuple(targets)) == tuple(targets)


def test_explicit_pilot_settings_are_recorded(tmp_path):
    path = tmp_path / "identity.pt"
    identity_flow().save(path)
    config = load_settings("synthetic/circle2d")
    config.update(study="budget_unit_fixture")
    config["model"].update(path=str(path), steps=2)
    config["methods"] = ["fsm", "local_pca"]
    config["fsm"].update(updates=3, datasets=16)
    config["evaluation"]["refine_flow"] = False
    config["panels"] = {"count": dict(x="count", where={"count": 32}, pilot={"repeat": [0]})}
    folder = tmp_path / "pilot"
    result = run(config, output=folder, device="cpu", pilot=True)
    assert result["scope"] == "pilot"
    settings = read_json(folder / "manifest.json")["settings"]
    assert settings["fsm"]["updates"] == 3 and settings["fsm"]["datasets"] == 16
    assert check_results(folder)["summary_verified"]


def test_query_only_evaluation_cache_preserves_scores_and_case_support_ids(tmp_path, monkeypatch):
    from ot_latent_model import workflow

    flow_path = tmp_path / "identity.pt"
    identity_flow().save(flow_path)
    config = load_settings("synthetic/circle2d")
    config.update(study="evaluation_cache_fixture", repeats=2)
    config["conditions"] = config["conditions"][:1]
    config["model"].update(path=str(flow_path), steps=2)
    config["methods"] = ["jacobian_svd"]
    config["evaluation"].update(refine_flow=False)
    calls = []
    original = workflow.evaluate

    def prepare(settings, case):
        observed = np.c_[np.arange(8), np.zeros(8)]
        targets = np.array([[0.2, 0.1], [0.7, 0.2]])
        return (
            observed,
            np.zeros(2),
            dict(
                kind="image",
                targets=targets,
                target_ids=np.array([10, 11]),
                support_ids=np.arange(8) + case["repeat"] * 20,
                pixel_scale=1.0,
            ),
        )

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow, "prepare_case", prepare)
    monkeypatch.setattr(workflow, "evaluate", counted)
    folder = tmp_path / "cached"
    run(config, output=folder, device="cpu")
    assert len(calls) == 1
    assert check_results(folder)["available"] == 2
    records = []
    for case in cases(config):
        path = folder / "cases" / case["case_id"]
        with np.load(path / "jacobian_svd_evaluation.npz") as data:
            np.testing.assert_array_equal(data["support_ids"], np.arange(8) + case["repeat"] * 20)
        records.append(read_json(path / "complete.json"))
    assert [r["evaluation_cache"][0]["hit"] for r in records] == [False, True]
    assert records[0]["rows"][0]["value"] == records[1]["rows"][0]["value"]

    # Changed held-out targets must force independent numerical evaluations.
    def distinct_targets(settings, case):
        observed, q, ev = prepare(settings, case)
        ev["targets"] = ev["targets"] + case["repeat"] * 0.3
        return observed, q, ev

    monkeypatch.setattr(workflow, "prepare_case", distinct_targets)
    calls.clear()
    run(config, output=tmp_path / "different", device="cpu")
    assert len(calls) == 2


def test_query_only_curve_cache_preserves_continuous_metrics(tmp_path, monkeypatch):
    from ot_latent_model import workflow

    model = tmp_path / "identity.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config.update(study="curve_cache_fixture", repeats=2)
    config["conditions"] = config["conditions"][:1]
    config["model"].update(path=str(model), steps=2)
    config["methods"] = ["jacobian_svd"]
    config["evaluation"].update(refine_flow=False, curve_resolutions=[32, 64, 128])
    original = workflow.evaluate
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow, "evaluate", counted)
    folder = tmp_path / "curves"
    run(config, output=folder, device="cpu")
    assert len(calls) == 1
    assert check_results(folder)["available"] == 6
    frame = pd.read_csv(folder / "metrics.csv")
    for _, group in frame.groupby(["metric", "view"]):
        np.testing.assert_array_equal(group.value.to_numpy(), np.repeat(group.value.iloc[0], 2))


def test_identical_conditions_share_fits_and_scores_but_changed_mmls_controls_do_not(tmp_path, monkeypatch):
    from ot_latent_model import workflow

    model = tmp_path / "identity.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config.update(study="score_cache_fixture", repeats=1, panels={})
    config["conditions"] = [
        dict(count=8, dimension=1, radius=0.4, label="a"),
        dict(count=8, dimension=1, radius=0.4, label="b"),
    ]
    config["methods"] = ["fsm", "local_pca", "pullback_pca", "jacobian_svd", "mmls"]
    config["model"].update(path=str(model), steps=2)
    config["fsm"].update(updates=2, datasets=8)
    config["baselines"].update(mmls_degree=1, mmls_bandwidth=1e4)
    config["evaluation"]["refine_flow"] = False

    def prepare(settings, case):
        x = np.linspace(-0.3, 0.3, 8)
        observed = np.c_[x, 0.15 * x * x]
        return (
            observed,
            np.zeros(2),
            dict(
                kind="image",
                targets=np.array([[0.1, 0.01], [0.2, -0.02]]),
                pixel_scale=1.0,
                support_ids=np.arange(8),
                target_ids=np.array([8, 9]),
            ),
        )

    monkeypatch.setattr(workflow, "prepare_case", prepare)
    original = workflow.evaluate
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(workflow, "evaluate", counted)
    shared = tmp_path / "shared"
    run(config, output=shared, device="cpu")
    # Two labels describe the same fitting problem: five fits, five evaluations.
    assert len(calls) == 5 and len(list((shared / "fits").glob("*/state.npz"))) == 5
    assert check_results(shared)["available"] == 10
    mmls = next(path for path in (shared / "fits").glob("*/fit.json") if read_json(path)["method"] == "mmls")
    with np.load(mmls.with_name("state.npz")) as state:
        assert "support" in state  # Exercise a nonlinear projector, not an affine shortcut.
    records = [read_json(path) for path in sorted((shared / "cases").glob("*/complete.json"))]
    assert sorted(item["hit"] for record in records for item in record["evaluation_cache"]) == [False] * 5 + [True] * 5
    assert records[0]["fits"] == records[1]["fits"] and None not in records[0]["fits"].values()
    frame = pd.read_csv(shared / "metrics.csv")
    for _, group in frame.groupby("method"):
        assert group.value.nunique() == 1
    # MMLS keeps the same PCA seed center/loading when its bandwidth changes,
    # but its nonlinear projector is a different chart with its own score.
    changed = copy.deepcopy(config)
    changed.update(study="score_cache_changed", methods=["mmls"])
    changed["conditions"][1]["mmls_bandwidth"] = 1e3
    calls.clear()
    run(changed, output=tmp_path / "changed", device="cpu")
    assert len(calls) == 2 and len(list((tmp_path / "changed/fits").glob("*/state.npz"))) == 2


def test_named_image_pilots_keep_balanced_queries_and_normal_budgets():
    from ot_latent_model.datasets import select_cases

    config = load_settings("images/mnist_rotation")
    original = copy.deepcopy(config)
    declared, selected = select_cases(config, panel="radius", pilot=True)
    assert len(declared) == 125 and len(selected) == 30
    assert {case["query_id"] for case in selected} == set(config["queries"])
    assert {case["repeat"] for case in selected} == {0, 1}
    assert {case["radius"] for case in selected} == {10, 20, 30}
    assert config == original and config["fsm"]["datasets"] == 256
    assert "pilot" not in config
    with pytest.raises(ValueError, match="Choose --panel"):
        select_cases(config, pilot=True)
    with pytest.raises(ValueError, match="Unknown case ID"):
        select_cases(config, case_ids=["not-a-case"])
    config["panels"]["radius"]["where"]["raduis"] = 20
    with pytest.raises(ValueError, match="Unknown panel filter"):
        select_cases(config, panel="radius")


def test_interrupted_evaluation_keeps_completed_methods(tmp_path, monkeypatch):
    from ot_latent_model import workflow

    model = tmp_path / "identity.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config.update(study="method_resume_fixture", repeats=1, panels={})
    config["conditions"] = [dict(count=3, dimension=1, radius=0.4)]
    config["methods"] = ["local_pca", "pullback_pca"]
    config["model"].update(path=str(model), steps=2)
    config["evaluation"]["refine_flow"] = False

    def prepare(settings, case):
        return (
            np.array([[0.0, -0.1], [0.0, 0.1], [0.0, 0.2]]),
            np.zeros(2),
            dict(
                kind="image",
                targets=np.array([[0.0, 0.05], [0.0, 0.15]]),
                pixel_scale=1.0,
                support_ids=np.arange(3),
                target_ids=np.array([3, 4]),
            ),
        )

    monkeypatch.setattr(workflow, "prepare_case", prepare)
    original = workflow.evaluate
    calls = []

    def evaluate(chart, *args, **kwargs):
        calls.append("local" if chart.flow is None else "pullback")
        if len(calls) == 2:
            raise KeyboardInterrupt("Stop after the first completed method")
        return original(chart, *args, **kwargs)

    monkeypatch.setattr(workflow, "evaluate", evaluate)
    folder = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        run(config, output=folder, device="cpu")
    arrays = next((folder / "cases").glob("*/local_pca_evaluation.npz"))
    saved = arrays.read_bytes()
    arrays.write_bytes(saved + b"changed")
    with pytest.raises(ValueError, match="Completed method artifact changed"):
        run(config, output=folder, device="cpu")
    arrays.write_bytes(saved)
    run(config, output=folder, device="cpu")
    assert calls == ["local", "pullback", "pullback"]
    assert check_results(folder)["available"] == 2
    np.testing.assert_allclose(pd.read_csv(folder / "metrics.csv").value, 0.0, atol=1e-25)


def test_failed_illustration_preserves_scores_and_resume(tmp_path, monkeypatch):
    from ot_latent_model import workflow

    model = tmp_path / "identity.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config.update(study="illustration_failure_fixture", illustration=True)
    config["model"].update(path=str(model), steps=2)
    config["methods"] = ["local_pca"]

    def fail_display(*args, **kwargs):
        raise ValueError("Optional display failed")

    monkeypatch.setattr(workflow, "_save_example", fail_display)
    folder = tmp_path / "run"
    result = run(config, output=folder, device="cpu", smoke=True)
    assert result["complete"] and not result["fit_errors"]
    assert result["illustration_errors"] == [dict(method="local_pca", reason="Optional display failed")]
    before = pd.read_csv(folder / "metrics.csv")
    assert len(before) == 3 and before.available.all()
    assert check_results(folder)["available"] == 3
    resumed = run(config, output=folder, device="cpu", smoke=True)
    assert resumed["illustration_errors"] == result["illustration_errors"]
    pd.testing.assert_frame_equal(before, pd.read_csv(folder / "metrics.csv"))


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "--study", "synthetic/circle2d", "--metric", "mse"],
        ["plan", "--study", "synthetic/circle2d", "--output", "unused"],
        ["plot", "--run", "unused", "--workers", "2"],
        ["run", "--study", "synthetic/circle2d", "--full", "--case-id", "unused"],
    ],
)
def test_cli_rejects_ignored_or_conflicting_options(arguments):
    result = subprocess.run(
        [sys.executable, "-m", "ot_latent_model", *arguments], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "error:" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "field,value",
    [
        (("fsm", "udpates"), 100),
        (("fsm", "datasets"), 7),
        (("fsm", "width"), float("nan")),
        (("evaluation", "mmls_projection_starts"), 0),
        (("evaluation", "mmls_projection_starts"), True),
        (("evaluation", "mmls_projection_starts"), 2.5),
        (("methods",), ["fsm", "unknown_method"]),
        (("repeats",), True),
        (("conditions", 0, "count"), 1),
        (("conditions", 0, "radius"), -1),
        (("conditions", 0, "cound"), 8),
    ],
)
def test_invalid_settings_fail_before_creating_outputs(tmp_path, field, value):
    config = load_settings("synthetic/circle2d")
    target = config
    for key in field[:-1]:
        target = target[key]
    target[field[-1]] = value
    folder = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run(config, output=folder, device="cpu")
    assert not folder.exists()


def test_smoke_clears_mmls_override_and_keeps_the_general_projection_budget():
    from ot_latent_model.workflow import effective_settings

    config = load_settings("images/frey_faces")
    original_starts = config["evaluation"]["mmls_projection_starts"]
    assert original_starts is not None
    smoke = effective_settings(config, smoke=True)
    assert smoke["evaluation"]["mmls_projection_starts"] is None
    assert smoke["evaluation"]["projection_starts"] == config["evaluation"]["projection_starts"] == 16
    assert config["evaluation"]["mmls_projection_starts"] == original_starts


def test_settings_reject_duplicate_json_keys_and_missing_assets(tmp_path):
    import json

    from ot_latent_model.workflow import plan

    config = load_settings("synthetic/circle2d")
    text = json.dumps(config)
    duplicate = text.replace('"updates": 200', '"updates": 200, "updates": 300', 1)
    path = tmp_path / "settings.json"
    path.write_text(duplicate)
    with pytest.raises(ValueError, match="Duplicate settings key: updates"):
        load_settings(path)
    config["model"]["path"] = str(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="Missing data files"):
        plan(config, panel="count")
    folder = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="Missing data files"):
        run(config, output=folder, device="cpu")
    assert not folder.exists()


@pytest.mark.parametrize("nonlinear", [False, True])
def test_saved_mmls_replays_without_fitting_or_an_anchor_solve(tmp_path, monkeypatch, nonlinear):
    from ot_latent_model import workflow
    from ot_latent_model.io import file_hash
    from ot_latent_model.mmls import MMLSProjector

    t = np.linspace(-0.3, 0.3, 12)
    observations = np.c_[t, 0.2 * t * t if nonlinear else np.zeros_like(t)]
    settings = load_settings("synthetic/circle2d")["baselines"]
    folder = tmp_path / "saved_mmls"
    chart, _ = workflow._fit_method("mmls", observations, np.zeros(2), None, None, 1, settings, folder)
    coordinates = np.array([[-0.1], [0.0], [0.1]])
    expected = chart.points(coordinates)
    before = file_hash(folder / "state.npz")

    def forbidden(*args, **kwargs):
        raise AssertionError("Loading a chart must not fit or solve an anchor")

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "fit_baseline", forbidden)
        patch.setattr(MMLSProjector, "project", forbidden)
        restored, _ = workflow.load_fit("mmls", None, folder, settings)
    np.testing.assert_array_equal(restored.points(coordinates), expected)
    assert file_hash(folder / "state.npz") == before
    assert (restored.projector is not None) == nonlinear
    metadata = read_json(folder / "fit.json")
    metadata["settings"]["mmls_bandwidth"] *= 2
    write_json(folder / "fit.json", metadata)
    with pytest.raises(ValueError, match="Fit settings differ"):
        workflow.load_fit("mmls", None, folder, settings)


def test_mnist_table_reuse_preserves_support_and_randomness(monkeypatch):
    from ot_latent_model import datasets

    original_sampler = datasets.ArcLengthSampler
    constructions = []

    def small_sampler(truth, interval):
        constructions.append(interval)
        return original_sampler(truth, interval, count=17)

    image = np.arange(784, dtype=np.uint16).reshape(28, 28).astype(np.uint8)
    bank = dict(ids=np.array([45293]), images=image[None])
    monkeypatch.setattr(datasets, "arrays", lambda path: bank)
    monkeypatch.setattr(datasets, "ArcLengthSampler", small_sampler)
    datasets.mnist_acquisition.cache_clear()
    config = load_settings("images/mnist_rotation")
    selected = [
        case
        for case in cases(config)
        if case["query_id"] == "45293:rotation"
        and case["radius"] == 20
        and case["count"] in {5, 10}
        and case["repeat"] == 0
    ]
    cached = [datasets.prepare_case(config, case) for case in selected]
    assert len(constructions) == 1
    with monkeypatch.context() as patch:
        patch.setattr(datasets, "mnist_acquisition", datasets.mnist_acquisition.__wrapped__)
        uncached = [datasets.prepare_case(config, case) for case in selected]
    for actual, expected in zip(cached, uncached):
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        assert actual[2]["scoring_radius"] == expected[2]["scoring_radius"]
    np.testing.assert_array_equal(cached[0][0], cached[1][0][:5])
    datasets.mnist_acquisition.cache_clear()


def test_plot_failure_leaves_completed_measurements_clear(tmp_path, monkeypatch):
    model = tmp_path / "flow.pt"
    identity_flow().save(model)
    config = load_settings("synthetic/circle2d")
    config["model"].update(path=str(model), steps=2)
    config["methods"] = ["local_pca"]

    def fail_plot(*args, **kwargs):
        raise ValueError("Plot display problem")

    monkeypatch.setattr("ot_latent_model.plotting.plot_results", fail_plot)
    folder = tmp_path / "run"
    result = run(config, output=folder, device="cpu", smoke=True)
    assert result["complete"] and result["plot_error"] == "ValueError: Plot display problem"
    assert read_json(folder / "status.json")["complete"]
    assert read_json(folder / "plot_error.json")["reason"] == result["plot_error"]
    assert check_results(folder)["summary_verified"]
