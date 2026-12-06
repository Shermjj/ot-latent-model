import pandas as pd
import pytest

from ot_latent_model.datasets import cases, model_path
from ot_latent_model.io import ROOT, file_hash, read_json
from ot_latent_model.results import read_metrics, summarize
from ot_latent_model.workflow import load_settings

STUDIES = sorted(
    str(path.parent.relative_to(ROOT / "experiments")) for path in (ROOT / "experiments").rglob("settings.json")
)


def test_fifteen_studies_are_declared():
    assert len(STUDIES) == 15
    assert sum(len(cases(load_settings(study))) for study in STUDIES) == 3895


def test_data_files_match_their_checksums():
    ledger = read_json(ROOT / "data/checksums.json")
    present = {str(p.relative_to(ROOT / "data")) for p in (ROOT / "data").rglob("*") if p.is_file()}
    assert present == set(ledger) | {"checksums.json"}
    for name, expected in ledger.items():
        assert file_hash(ROOT / "data" / name) == expected, name


@pytest.mark.parametrize("study", STUDIES)
def test_every_declared_case_has_its_frozen_map(study):
    settings = load_settings(study)
    assert all(model_path(settings, case).is_file() for case in cases(settings))


@pytest.mark.parametrize("study", STUDIES)
def test_saved_tables_cover_the_declared_cases_and_summaries_follow_from_metrics(study):
    settings = load_settings(study)
    folder = ROOT / "experiments" / study
    frame = read_metrics(folder / "metrics.csv")
    assert set(frame.case_id) == {case["case_id"] for case in cases(settings)}
    # Unavailable scores stay in the table with a reason; they are never imputed.
    missing = frame[~frame.available.astype(bool)]
    assert missing.value.isna().all() and missing.reason.notna().all()
    pd.testing.assert_frame_equal(
        summarize(frame, settings["statistics"]).reset_index(drop=True),
        pd.read_csv(folder / "summary.csv").reset_index(drop=True),
        check_dtype=False,
        atol=1e-12,
        rtol=1e-9,
    )


def test_all_figures_are_present():
    counts = {"synthetic": 11, "images": 13, "manifold_traversals": 15, "supplementary": 7}
    for group, count in counts.items():
        folder = ROOT / "figures" / group
        stems = {path.stem for path in folder.glob("*.pdf")}
        assert len(stems) == count and stems == {path.stem for path in folder.glob("*.png")}
    arrays = {path.stem for path in (ROOT / "figures/manifold_traversals/arrays").glob("*.npz")}
    assert arrays == {path.stem for path in (ROOT / "figures/manifold_traversals").glob("*.pdf")}
