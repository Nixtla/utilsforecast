"""Frozen outputs of every loss and of evaluate() on today's code."""

import json
from pathlib import Path

import pytest
from snapshot_data import (
    AGG_FNS,
    METRIC_CALLS,
    metric_record,
    names_record,
    snapshot_cases,
)

SNAP = Path(__file__).parent / "snapshots"
ENGINES = ["pandas", "polars"]
_snaps = {e: json.loads((SNAP / f"losses_{e}.json").read_text()) for e in ENGINES}
_cases = {e: snapshot_cases(e) for e in ENGINES}
COMPLETE = ["complete_cutoff", "complete_nocutoff"]


def _check(engine, case, name):
    df, train = _cases[engine][case]
    assert metric_record(name, df, train) == _snaps[engine][case]["metrics"][name]


@pytest.mark.parametrize("metric", list(METRIC_CALLS))
@pytest.mark.parametrize("case", COMPLETE)
@pytest.mark.parametrize("engine", ENGINES)
def test_complete_data_matches_snapshot(engine, case, metric):
    _check(engine, case, metric)


@pytest.mark.missing_snapshot
@pytest.mark.parametrize("metric", list(METRIC_CALLS))
@pytest.mark.parametrize("engine", ENGINES)
def test_missing_data_matches_snapshot(engine, metric):
    _check(engine, "missing_cutoff", metric)


@pytest.mark.parametrize("agg_fn", AGG_FNS)
@pytest.mark.parametrize("case", list(_cases["pandas"]))
@pytest.mark.parametrize("engine", ENGINES)
def test_evaluate_metric_names_match_snapshot(engine, case, agg_fn):
    df, train = _cases[engine][case]
    assert names_record(df, train, agg_fn) == _snaps[engine][case]["names"][str(agg_fn)]


def test_signatures_snapshot_exists():
    assert (SNAP / "signatures.json").exists()


def test_polars_missing_frame_has_nan_not_null():
    df, _ = _cases["polars"]["missing_cutoff"]
    for col in ("y", "m1"):
        assert df[col].is_nan().sum() == 1
        assert df[col].null_count() == 0
