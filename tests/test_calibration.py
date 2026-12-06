import json
import subprocess
import sys
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from ot_latent_model import calibration, datasets
from ot_latent_model.io import read_json
from ot_latent_model.workflow import load_settings


def test_declared_calibration_counts_and_budgets_are_fixed():
    expected = {
        "circle2d": (2, 6),
        "curves": (4, 36),
        "spheres": (4, 36),
        "mnist": (4, 48),
        "coil20": (4, 48),
        "frey_faces": (4, 48),
        "head_turning": (4, 48),
    }
    total = unique = 0
    for family, definition in read_json(calibration.SPECS)["families"].items():
        plan = calibration.calibration_plan(definition["study"])
        assert (plan["cohort_size"], plan["trial_count"]) == expected[family]
        assert plan["seed"] == 0 and plan["repeats"] == [0, 1]
        assert plan["timeout_seconds"] == 3600
        assert len(plan["candidates"]["fsm"]) == 3
        reference = load_settings(definition["study"])
        for trial in plan["trials"]:
            settings, case = trial["settings"], trial["case"]
            assert settings["data_role"] == "development" and settings["seed"] == 0
            for name in ["width", "updates", "datasets", "learning_rate", "summary"]:
                assert settings["fsm"][name] == reference["fsm"][name]
            initializer = case.get("initialization", settings["fsm"]["initialization"])
            assert initializer == ("local_pca" if family == "spheres" and case["dimension"] == 5 else "random")
        total += plan["trial_count"]
        unique += plan["unique_trial_count"]
    assert total == 270 and unique == 246


def test_study_settings_hold_values_from_the_declared_candidate_grids():
    specification = read_json(calibration.SPECS)
    for definition in specification["families"].values():
        settings = load_settings(definition["study"])
        ridges = [definition["ridge_reference"] * multiplier for multiplier in specification["ridge_multipliers"]]
        assert settings["fsm"]["ridge"] in ridges
        if "mmls" not in settings["methods"]:
            continue
        assert settings["baselines"]["mmls_bandwidth"] in definition["bandwidths"]
        cap = settings["baselines"]["mmls_degree"]
        assert cap in definition["degrees"]
        for case in datasets.cases(settings):
            assert case["mmls_degree"] == calibration.feasible_degree(cap, case["count"], case["dimension"])


def test_related_studies_share_their_family_search():
    for study, reference in [
        ("images/mnist_variants", "images/mnist_rotation"),
        ("images/mnist_noise", "images/mnist_rotation"),
        ("ablations/likelihood", "synthetic/curves"),
        ("ablations/noise_sensitivity", "synthetic/curves"),
        ("ablations/flow_quality", "synthetic/curves"),
        ("illustrations/circle_neighborhood", "synthetic/circle2d"),
    ]:
        assert calibration.calibration_plan(study)["reference_study"] == reference
    for study in ["ablations/spectrum", "illustrations/double_ring"]:
        assert not calibration.calibration_plan(study)["required"]


@pytest.mark.parametrize(
    "cap,count,dimension,expected", [(3, 5, 2, 1), (3, 20, 5, 1), (3, 20, 4, 2), (3, 20, 3, 3), (4, 5, 1, 4)]
)
def test_polynomial_degree_respects_number_of_coefficients(cap, count, dimension, expected):
    assert calibration.feasible_degree(cap, count, dimension) == expected
    assert comb(dimension + expected, expected) <= count


def test_no_feasible_degree_is_reported():
    with pytest.raises(ValueError, match="No feasible"):
        calibration.feasible_degree(2, 2, 2)


def test_primary_score_requires_both_curve_views_but_ignores_tangent_failure():
    rows = [
        dict(metric="normalized_set_rms", view=view, value=value, available=True)
        for view, value in [("fixed", 0.2), ("matched", 0.4)]
    ]
    rows.append(dict(metric="tangent_angle", view="query", value=None, available=False))
    assert calibration.primary_score(rows, "curves") == pytest.approx(0.3)
    assert calibration.primary_score(rows[:1], "curves") is None
    rows[1]["available"] = False
    assert calibration.primary_score(rows, "curves") is None
    rows[1].update(available=True, value=float("nan"))
    assert calibration.primary_score(rows, "curves") is None


def test_selection_uses_the_complete_cohort_and_deterministic_ties():
    definition = calibration.calibration_plan("synthetic/circle2d")
    results = {trial["execution"]: dict(status="scored", score=2.0) for trial in definition["trials"]}
    first = [trial for trial in definition["trials"] if trial["candidate"] == 0]
    results[first[0]["execution"]]["score"] = 0.001
    results[first[1]["execution"]] = dict(status="timeout", score=None)
    outcome = calibration.select_candidates(definition, results)
    assert outcome["ready"]
    assert outcome["selected"]["fsm"] == definition["candidates"]["fsm"][1]
    assert outcome["candidates"]["fsm"][0]["mean"] is None
    for trial in definition["trials"]:
        if trial["candidate"] == 2:
            results[trial["execution"]] = dict(status="unavailable", score=0.0)
    assert not calibration.select_candidates(definition, results)["ready"]


@pytest.mark.parametrize("study", ["images/frey_faces", "images/head_turning"])
def test_development_targets_are_separate_from_main_targets(monkeypatch, study):
    values = np.random.default_rng(12).normal(size=(160, 5))
    roles = np.array(
        ["global_train"] * 20 + ["support"] * 100 + ["development_targets"] * 20 + ["confirmation_targets"] * 20
    )
    bank = dict(values=values, coordinates=values.copy(), roles=roles)
    monkeypatch.setattr(datasets, "arrays", lambda path: bank)
    settings = load_settings(study)
    settings.update(seed=0, data_role="development")
    case = dict(query_id="0", count=20, dimension=2, radius=1.0, repeat=0)
    observed, query, development = datasets.prepare_case(settings, case)
    settings["data_role"] = "main"
    main_observed, main_query, main = datasets.prepare_case(settings, case)
    np.testing.assert_array_equal(observed, main_observed)
    np.testing.assert_array_equal(query, main_query)
    assert len(development["target_ids"]) == 8
    assert (roles[development["target_ids"]] == "development_targets").all()
    assert not set(development["target_ids"]) & set(main["target_ids"])


def test_coil_development_uses_validation_views_with_identical_support(monkeypatch):
    bank = dict(values=np.random.default_rng(3).normal(size=(72, 5)))
    monkeypatch.setattr(datasets, "arrays", lambda path: bank)
    settings = load_settings("images/coil20")
    settings.update(seed=0, data_role="development")
    case = dict(query_id="6", count=4, dimension=1, radius=40, repeat=0)
    observed, _, development = datasets.prepare_case(settings, case)
    settings["data_role"] = "main"
    main_observed, _, main = datasets.prepare_case(settings, case)
    np.testing.assert_array_equal(observed, main_observed)
    assert (development["target_ids"] % 4 == 3).all()
    assert (main["target_ids"] % 4 == 1).all()
    assert not set(development["target_ids"]) & set(main["target_ids"])


def test_mnist_development_angle_changes_the_query_and_truth(monkeypatch):
    image = np.zeros((28, 28), dtype=np.uint8)
    image[5:13, 9:12] = 255
    bank = dict(ids=np.array([45293]), images=image[None])
    monkeypatch.setattr(datasets, "arrays", lambda path: bank)
    linear = lambda truth, interval: SimpleNamespace(sample=lambda q: interval[0] + q * (interval[1] - interval[0]))
    monkeypatch.setattr(datasets, "ArcLengthSampler", linear)
    datasets.mnist_acquisition.cache_clear()
    try:
        settings = load_settings("images/mnist_rotation")
        settings.update(seed=0, data_role="development")
        case = dict(query_id="45293:rotation", count=5, dimension=1, radius=20, repeat=0, query_angle=20)
        _, query, evaluation = datasets.prepare_case(settings, case)
        assert evaluation["truth"].query_angle == 20
        _, main_query, main = datasets.prepare_case(settings, dict(case, query_angle=-10))
        assert main["truth"].query_angle == -10
        assert not np.allclose(query, main_query)
    finally:
        datasets.mnist_acquisition.cache_clear()


def test_calibration_cli_plan_creates_nothing(monkeypatch, tmp_path, capsys):
    from ot_latent_model.__main__ import main

    monkeypatch.setattr(calibration, "calibrate", lambda *a, **k: pytest.fail("A dry plan started execution"))
    output = tmp_path / "not_created"
    arguments = ["ot-latent-model", "calibrate", "--study", "synthetic/spheres", "--plan", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    assert json.loads(capsys.readouterr().out)["trial_count"] == 36
    assert not output.exists()


def test_incomplete_calibration_cli_exits_unsuccessfully(monkeypatch, tmp_path, capsys):
    from ot_latent_model.__main__ import main

    monkeypatch.setattr(calibration, "calibrate", lambda *args, **kwargs: dict(state="incomplete"))
    arguments = ["ot-latent-model", "calibrate", "--study", "synthetic/spheres", "--output", str(tmp_path / "unused")]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["state"] == "incomplete"


def test_search_selects_records_and_resumes_without_rerunning_trials(monkeypatch, tmp_path):
    calls = []

    def scored(command, **kwargs):
        calls.append(command)
        settings = read_json(command[command.index("--study") + 1])
        case_id = command[command.index("--case-id") + 1]
        value = settings["fsm"]["ridge"]  # A larger ridge is "worse" in this stub.
        rows = [
            dict(metric="normalized_set_rms", view=view, value=value, available=True, reason="")
            for view in ["fixed", "matched"]
        ]
        folder = calibration.Path(command[command.index("--output") + 1]) / "cases" / case_id
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(json.dumps(dict(rows=rows)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", scored)
    output = tmp_path / "search"
    result = calibration.calibrate("synthetic/circle2d", output, device="cpu", workers=2)
    assert result["state"] == "complete" and len(calls) == 6
    assert result["selected"]["fsm"] == dict(ridge=0.0001)
    json.dumps(result)  # The command prints this summary as JSON.
    record = read_json(output / "calibration.json")
    assert record["family"] == "circle2d" and len(record["trials"]) == 6
    assert [candidate["available"] for candidate in record["candidates"]["fsm"]] == [2, 2, 2]
    calibration.calibrate("synthetic/circle2d", output, device="cpu")
    assert len(calls) == 6


def test_timed_out_trial_is_recorded_and_not_retried(monkeypatch, tmp_path):
    attempts = []

    def expire(command, **kwargs):
        attempts.append(command)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", expire)
    output = tmp_path / "search"
    result = calibration.calibrate("synthetic/circle2d", output, device="cpu")
    assert result["state"] == "incomplete" and len(attempts) == 6
    assert all(trial["status"] == "timeout" for trial in read_json(output / "calibration.json")["trials"].values())
    calibration.calibrate("synthetic/circle2d", output, device="cpu")
    assert len(attempts) == 6


def test_failed_trial_stops_the_search(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="Calibration trial failed"):
        calibration.calibrate("synthetic/circle2d", tmp_path / "search", device="cpu")
    assert not (tmp_path / "search/calibration.json").exists()
