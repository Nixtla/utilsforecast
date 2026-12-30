# ruff: noqa: ARG001, ARG005
import inspect
import math
import warnings
from functools import partial

import dask.dataframe as dd
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest

import utilsforecast.forecast_stability as fs
import utilsforecast.losses as ufl
from utilsforecast.data import generate_series
from utilsforecast.evaluation import evaluate
from utilsforecast.forecast_stability import (
    StabilityMeta,
    StabilitySpec,
    stability,
    stability_meta,
)
from utilsforecast.forecast_stability._metrics import _pinball

warnings.filterwarnings("ignore", message="Unknown section References")

NAMES = [n for n in fs.__all__ if stability_meta(getattr(fs, n)) is not None]


def pd_vs_pl(pd_df, pl_df, models):
    pd.testing.assert_frame_equal(
        pd_df[models].reset_index(drop=True),
        pl_df[models].to_pandas().reset_index(drop=True),
    )


def _assert_null(value, engine):
    """A missing value: NaN on pandas, null on polars."""
    if engine == "polars":
        assert value is None
    else:
        assert np.isnan(value)


def _frame(data, engine):
    """None is null on both engines, np.nan stays NaN on polars."""
    return pl.DataFrame(data) if engine == "polars" else pd.DataFrame(data)


def _engine(df, engine):
    return pl.from_pandas(df) if engine == "polars" else df


def volatility_df(engine, forecasts, h, step_size=1, y=None):
    """Cross-validation output for one serie, with `forecasts[t]` issued at cutoff t."""
    rows = []
    for t, fcst in enumerate(forecasts):
        cutoff = t * step_size
        for k in range(h):
            ds = cutoff + k + 1
            rows.append(
                {
                    "unique_id": "id0",
                    "ds": ds,
                    "cutoff": cutoff,
                    "y": float(ds) if y is None else y,
                    "model": float(fcst[k]),
                }
            )
    return _engine(pd.DataFrame(rows), engine)


def volatility_to_pandas(res, engine):
    return res if engine == "pandas" else res.to_pandas()


def revised(res, engine, model="model"):
    """Scores of the revisions, after checking each serie's first cutoff is empty."""
    res = volatility_to_pandas(res, engine)
    first = (
        res.groupby("unique_id", observed=True)["cutoff"].transform("min")
        == res["cutoff"]
    )
    assert res.loc[first, model].isna().all()
    return res.loc[~first, model]


# --- sEV and sFPC, ported from the loss-engine versions ---------------------


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_is_zero_for_stable_forecasts(engine):
    # a rolling forecast that never revises a date, and a constant one
    pattern = np.arange(1, 11, dtype=float)
    rolling = [pattern[t : t + 5] for t in range(5)]
    constant = [np.ones(5)] * 5
    for forecasts in [rolling, constant]:
        df = volatility_df(engine, forecasts, h=5)
        ev = fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
        fpc = fs.forecast_percentage_change(df, ["model"])
        assert (revised(ev, engine) == 0.0).all()
        assert (revised(fpc, engine) == 0.0).all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_forecast_percentage_change_hand_computed(engine):
    # one revised date, from 10 to 20 -> 200 * 10 / 30
    df = volatility_df(engine, [[10.0, 10.0], [20.0, 20.0]], h=2)
    res = fs.forecast_percentage_change(df, ["model"])
    assert revised(res, engine).item() == pytest.approx(200 / 3)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_volatility_pairs_large_integer_cutoffs(engine, dtype):
    # Rounding the middle cutoff to 2**53 compares the last window to the first.
    df = volatility_df("pandas", [[10.0] * 3, [20.0] * 3, [20.0] * 3], h=3)
    df[["cutoff", "ds"]] = (df[["cutoff", "ds"]] + 2**53).astype(dtype)
    res = fs.forecast_percentage_change(_engine(df, engine), ["model"])
    np.testing.assert_allclose(revised(res, engine), [200 / 3, 0.0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "y, expected",
    [
        (10.0, 10.0),  # the old forecast was right, the revision was pure cost
        (20.0, 0.0),  # the revision moved exactly onto the truth
        (15.0, 5.0),  # the revision helped halfway, so half of its cost is excess
        (12.0, 8.0),  # the revision overshot the truth
    ],
)
def test_excess_volatility_hand_computed(engine, y, expected):
    # one revised date, from 10 to 20, scaled by |y| of that date
    df = volatility_df(engine, [[10.0, 10.0], [20.0, 20.0]], h=2, y=y)
    res = fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    assert revised(res, engine).item() == pytest.approx(expected / y)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_is_null_when_scale_is_zero(engine):
    # all-zero y with a real revision has no scale to divide by
    zero = volatility_df("pandas", [[10.0, 10.0], [20.0, 20.0]], h=2, y=0.0)
    live = volatility_df("pandas", [[10.0, 10.0], [20.0, 20.0]], h=2, y=10.0)
    df = pd.concat([zero, live.assign(unique_id="id1")], ignore_index=True)
    df = _engine(df, engine)
    res = fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    res = volatility_to_pandas(res, engine).set_index(["unique_id", "cutoff"])["model"]
    assert res["id0"].isna().all()
    assert res["id1"].loc[1:].notna().all()


def test_excess_volatility_is_never_negative():
    # the pinball loss is subadditive, so a revision never buys more than it costs
    rng = np.random.default_rng(0)
    quantiles = np.array([0.1, 0.5, 0.9])
    n_series, n_cutoffs, h = 40, 4, 3
    uid, cutoff, k = np.meshgrid(
        np.arange(n_series), np.arange(n_cutoffs), np.arange(h), indexing="ij"
    )
    ds = (cutoff + k + 1).ravel()
    # y must be the same across cutoffs for a given date
    y = rng.normal(0, 5, (n_series, n_cutoffs + h + 1))
    fcst = np.sort(rng.normal(0, 5, (ds.size, 3)), axis=1)
    df = pd.DataFrame(
        {
            "unique_id": uid.ravel(),
            "ds": ds,
            "cutoff": cutoff.ravel(),
            "y": y[uid.ravel(), ds],
            "q10": fcst[:, 0],
            "q50": fcst[:, 1],
            "q90": fcst[:, 2],
        }
    )
    res = fs.excess_volatility(df, {"model": ["q10", "q50", "q90"]}, quantiles)
    # allow rounding error where EV is exactly zero
    assert (revised(res, "pandas") >= -1e-12).all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_pairs_dates_across_step_sizes(engine):
    # with step_size=2 and h=3 only the last date of a window is revised
    df = volatility_df(engine, [[1.0, 1.0, 10.0], [20.0, 1.0, 1.0]], h=3, step_size=2)
    res = fs.forecast_percentage_change(df, ["model"])
    assert revised(res, engine).item() == pytest.approx(200 * 10 / 30)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_engines(engine):
    series = generate_series(3, n_models=1, level=[80], engine="pandas")
    folds = []
    for cutoff in pd.to_datetime(["2000-02-01", "2000-02-02", "2000-02-03"]):
        fold = series[series["ds"] > cutoff].groupby("unique_id", observed=True).head(4)
        folds.append(fold.assign(cutoff=cutoff))
    df = pd.concat(folds, ignore_index=True)
    models = {"model0": ["model0-lo-80", "model0", "model0-hi-80"]}
    quantiles = np.array([0.1, 0.5, 0.9])
    pd_ev = fs.excess_volatility(df, models, quantiles)
    pd_fpc = fs.forecast_percentage_change(df, ["model0"])
    if engine == "polars":
        pl_df = pl.from_pandas(df)
        pd_vs_pl(pd_ev, fs.excess_volatility(pl_df, models, quantiles), ["model0"])
        pd_vs_pl(pd_fpc, fs.forecast_percentage_change(pl_df, ["model0"]), ["model0"])
    assert pd_ev.shape[0] == pd_fpc.shape[0] == 9
    revised(pd_ev, "pandas", "model0")
    revised(pd_fpc, "pandas", "model0")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_scores_each_cutoff(engine):
    # c1 -> c2 revises d2 from 10 to 20, c2 -> c3 leaves d3 at 10
    forecasts = [[10.0, 10.0], [20.0, 10.0], [10.0, 10.0]]
    df = volatility_df(engine, forecasts, h=2, y=10.0)
    res = fs.forecast_percentage_change(df, ["model"])
    mae = volatility_to_pandas(ufl.mae(df, ["model"]), engine)
    res = volatility_to_pandas(res, engine)
    # same layout as the per-cutoff metrics
    assert res.columns.tolist() == mae.columns.tolist()
    assert res["cutoff"].tolist() == mae["cutoff"].tolist() == [0, 1, 2]
    np.testing.assert_allclose(res["model"], [np.nan, 200 / 3, 0.0])
    ev = fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    ev = volatility_to_pandas(ev, engine)
    np.testing.assert_allclose(ev["model"], [np.nan, 1.0, 0.0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_cutoffs_average_to_pooled(engine):
    # windows with very different scales, so per-cutoff scaling would not average back
    rng = np.random.default_rng(0)
    rows = []
    for uid in range(2):
        for t in range(5):
            for k in range(4):
                ds = t + k + 1
                rows.append(
                    {
                        "unique_id": uid,
                        "ds": ds,
                        "cutoff": t,
                        "y": 10.0**ds,
                        "q50": 10.0**ds * rng.uniform(0.5, 1.5),
                    }
                )
    pd_df = pd.DataFrame(rows)
    df = _engine(pd_df, engine)
    res = fs.excess_volatility(df, {"model": ["q50"]}, quantiles=np.array([0.5]))
    res = volatility_to_pandas(res, engine)
    # pooled sEV per serie: sum of EV over all pairs over the sum of |y| of those pairs
    nxt = pd_df.assign(cutoff=pd_df["cutoff"] - 1)
    pairs = pd_df.merge(nxt, on=["unique_id", "ds", "cutoff"], suffixes=("", "_up"))
    ev = 0.5 * (pairs["q50_up"] - pairs["q50"]).abs() - (
        0.5 * (pairs["y"] - pairs["q50"]).abs()
        - 0.5 * (pairs["y"] - pairs["q50_up"]).abs()
    )
    pooled = (
        ev.groupby(pairs["unique_id"]).sum()
        / pairs["y"].abs().groupby(pairs["unique_id"]).sum()
    )
    np.testing.assert_allclose(res.groupby("unique_id")["model"].mean(), pooled)


@pytest.mark.parametrize("missing", ["pandas", "polars-null", "polars-nan"])
def test_volatility_skips_missing_forecasts(missing):
    # the NaN forecast of d3 drops one pair at each revision cutoff
    forecasts = [[10.0, 10.0, 10.0], [20.0, np.nan, 10.0], [10.0, 10.0, 10.0]]
    df = volatility_df("pandas", forecasts, h=3, y=10.0)
    if missing != "pandas":
        df = pl.from_pandas(df, nan_to_null=missing == "polars-null")
    ev = fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    fpc = fs.forecast_percentage_change(df, ["model"])
    engine = "pandas" if missing == "pandas" else "polars"
    ev = volatility_to_pandas(ev, engine)
    fpc = volatility_to_pandas(fpc, engine)
    np.testing.assert_allclose(ev["model"], [np.nan, 1.0, 0.0])
    np.testing.assert_allclose(fpc["model"], [np.nan, 200 / 3, 0.0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_pairs_across_a_missing_cutoff(engine):
    # cutoff 2 is missing, so cutoff 3 revises cutoff 1, on the one date they share:
    # d4 goes from 20 to 40, while position-based pairing would compare 10s
    forecasts = [
        [10.0, 10.0, 10.0],
        [10.0, 10.0, 20.0],
        [0.0, 0.0, 0.0],
        [40.0, 10.0, 10.0],
    ]
    df = volatility_df("pandas", forecasts, h=3, y=10.0)
    df = _engine(df[df["cutoff"] != 2], engine)
    with pytest.warns(UserWarning, match=r"not evenly spaced for 1 series .*'id0'"):
        fpc = fs.forecast_percentage_change(df, ["model"])
    with pytest.warns(UserWarning, match="not evenly spaced"):
        ev = fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    fpc = volatility_to_pandas(fpc, engine)
    ev = volatility_to_pandas(ev, engine)
    assert fpc["cutoff"].tolist() == ev["cutoff"].tolist() == [0, 1, 3]
    np.testing.assert_allclose(fpc["model"], [np.nan, 0.0, 200 * 20 / 60])
    # EV of the d4 revision is 10 - (5 - 15) = 20, scale is 3 pairs * |10| / 2 cutoffs
    np.testing.assert_allclose(ev["model"], [np.nan, 0.0, 20 / 15])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_warns_for_series_missing_a_cutoff(engine):
    full = volatility_df("pandas", [[10.0, 10.0]] * 3, h=2, y=10.0)
    gap = full[full["cutoff"] != 1].assign(unique_id="id1")
    df = _engine(pd.concat([full, gap], ignore_index=True), engine)
    with pytest.warns(UserWarning, match=r"not evenly spaced for 1 series .*'id1'"):
        fs.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("n_series", [1, 2])
def test_volatility_warns_when_all_series_miss_a_cutoff(engine, n_series):
    # 4 windows minus cutoff 2: steps are 1, 2, 1 for every serie
    full = volatility_df("pandas", [[10.0, 10.0]] * 4, h=2, y=10.0)
    full = full[full["cutoff"] != 2]
    df = pd.concat(
        [full.assign(unique_id=f"id{i}") for i in range(n_series)], ignore_index=True
    )
    df = _engine(df, engine)
    with pytest.warns(UserWarning, match=rf"not evenly spaced for {n_series} series"):
        fs.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_dropped_row_does_not_warn_for_every_series(engine):
    # step_size 2, h 4: dropping one row shrinks a single window, not the spacing
    full = volatility_df("pandas", [[10.0] * 4] * 4, h=4, step_size=2, y=10.0)
    df = pd.concat(
        [full.assign(unique_id=f"id{i}") for i in range(3)], ignore_index=True
    )
    df = df[~((df["unique_id"] == "id0") & (df["cutoff"] == 2) & (df["ds"] == 3))]
    df = _engine(df, engine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fs.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_month_end_cutoffs_do_not_warn(engine):
    # month lengths differ, but no cutoff is missing
    cutoffs = pd.date_range("2024-01-31", periods=3, freq="ME")
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": "id0",
                    "ds": pd.date_range(
                        c + pd.offsets.MonthEnd(1), periods=3, freq="ME"
                    ),
                    "cutoff": c,
                    "y": 10.0,
                    "model": 10.0 + i,
                }
            )
            for i, c in enumerate(cutoffs)
        ],
        ignore_index=True,
    )
    df = _engine(df, engine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fs.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_series_with_fewer_cutoffs(engine):
    # id1 only has the last two cutoffs of id0, and neither changes the other
    # revisions: d2 10 -> 20 at cutoff 1, d3 10 -> 10 at 2, d4 30 -> 15 at 3
    forecasts = [[10.0, 10.0], [20.0, 10.0], [10.0, 30.0], [15.0, 10.0]]
    full = volatility_df("pandas", forecasts, h=2, y=10.0)
    short = full[full["cutoff"] >= 2].assign(unique_id="id1")
    df = _engine(pd.concat([full, short], ignore_index=True), engine)
    # starting later is not a gap, so there is nothing to warn about
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fpc = fs.forecast_percentage_change(df, ["model"])
    fpc = volatility_to_pandas(fpc, engine).set_index(["unique_id", "cutoff"])["model"]
    np.testing.assert_allclose(fpc["id0"], [np.nan, 200 / 3, 0.0, 200 / 3])
    np.testing.assert_allclose(fpc["id1"], [np.nan, 200 / 3])


@pytest.mark.parametrize(
    "forecasts, step_size, match",
    [
        ([[1.0, 2.0]], 1, "No target date"),  # a single window
        ([[1.0, 2.0], [3.0, 4.0]], 2, "No target date"),  # step_size == h
    ],
)
def test_volatility_requires_overlapping_windows(forecasts, step_size, match):
    df = volatility_df("pandas", forecasts, h=2, step_size=step_size)
    with pytest.raises(ValueError, match=match):
        fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    with pytest.raises(ValueError, match=match):
        fs.forecast_percentage_change(df, ["model"])


def test_volatility_requires_cutoff_column():
    df = volatility_df("pandas", [[1.0, 2.0], [3.0, 4.0]], h=2).drop(columns="cutoff")
    with pytest.raises(ValueError, match="cutoff"):
        fs.forecast_percentage_change(df, ["model"])


def test_volatility_warning_points_at_caller():
    df = volatility_df("pandas", [[10.0, 10.0]] * 4, h=2, y=10.0)
    df = df[df["cutoff"] != 2]
    df = df.assign(**{"model-lo-80": df["model"], "model-hi-80": df["model"]})
    with pytest.warns(UserWarning, match="not evenly spaced") as record:
        fs.forecast_percentage_change(df, ["model"])
        fs.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
        evaluate(df, [fs.forecast_percentage_change])
        evaluate(df, [fs.excess_volatility], level=[80])
    uneven = [w for w in record if "not evenly spaced" in str(w.message)]
    assert len(uneven) == 4
    assert {w.filename for w in uneven} == {__file__}


def test_lazy_uneven_cutoffs_does_not_warn():
    df = volatility_df("polars", [[10.0, 10.0]] * 4, h=2, y=10.0)
    df = df.filter(pl.col("cutoff") != 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fs.forecast_percentage_change(df.lazy(), ["model"]).collect()


def test_lazy_without_consecutive_cutoffs_is_null():
    df = volatility_df("polars", [[1.0, 2.0]], h=2)
    res = fs.forecast_percentage_change(df.lazy(), ["model"]).collect()
    assert res.height == 1 and res["model"].null_count() == 1


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_models_sharing_columns(engine):
    # the old code raised DuplicateError when two models shared a column
    m = EV["m"]
    data = {**EV, "y": [10.0] * 9, "lo": [v - 1 for v in m], "hi": [v + 2 for v in m]}
    df, quantiles = _frame(data, engine), np.array([0.25, 0.75])
    models = {"a": ["lo", "m"], "b": ["m", "hi"]}
    together = nw.from_native(fs.excess_volatility(df, models, quantiles))
    for name, cols in models.items():
        alone = nw.from_native(fs.excess_volatility(df, {name: cols}, quantiles))
        np.testing.assert_allclose(together[name], alone[name], equal_nan=True)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_model_named_like_a_suffix_does_not_collide(engine):
    # `m_update` was the name the loss engine gave the revision of `m`
    df = volatility_df("pandas", [[10.0, 10.0], [20.0, 20.0]], h=2)
    df["model_update"] = df["model"] * 2
    df = _engine(df, engine)
    together = volatility_to_pandas(
        fs.forecast_percentage_change(df, ["model", "model_update"]), engine
    )
    for col in ["model", "model_update"]:
        alone = volatility_to_pandas(fs.forecast_percentage_change(df, [col]), engine)
        pd.testing.assert_series_equal(together[col], alone[col])
    np.testing.assert_allclose(together["model"], [np.nan, 200 / 3])


# --- sMAPC, sQPC and sMQPC ----------------------------------------------------


def quantile_volatility_df(engine):
    """Cutoffs 0 and 1 revise d2 and d3: lo goes 10 -> 20 and d3's revision is
    missing, hi stays at 30 on d2 and goes 10 -> 30 on d3, zero stays at 0."""
    df = volatility_df("pandas", [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]], h=3)
    df["lo"] = [5.0, 10.0, 10.0, 20.0, np.nan, 5.0]
    df["hi"] = [5.0, 30.0, 10.0, 30.0, 30.0, 5.0]
    df["zero"] = 0.0
    return _engine(df, engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_sqpc_hand_computed(engine):
    df = quantile_volatility_df(engine)
    lo = fs.sqpc(df, {"model": "lo"})
    hi = fs.sqpc(df, {"model": "hi"})
    # the missing revision of lo on d3 is skipped
    assert revised(lo, engine).item() == pytest.approx(200 * 10 / 30)
    assert revised(hi, engine).item() == pytest.approx((0 + 200 * 20 / 40) / 2)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smqpc_is_mean_of_per_quantile_sqpc(engine):
    df = quantile_volatility_df(engine)
    res = fs.smqpc(df, {"model": ["lo", "hi"]}, quantiles=np.array([0.1, 0.9]))
    # mean of the per-quantile means, not of the 3 valid pairs (55.6)
    expected = (200 * 10 / 30 + 50) / 2
    assert revised(res, engine).item() == pytest.approx(expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_quantile_percentage_change_zero_over_zero(engine):
    df = quantile_volatility_df(engine)
    quantiles = np.array([0.1, 0.9])
    assert revised(fs.sqpc(df, {"model": "zero"}), engine).item() == 0.0
    res = fs.smqpc(df, {"model": ["zero", "zero"]}, quantiles)
    assert revised(res, engine).item() == 0.0
    res = fs.sqpc(df, {"model": "zero"}, zero_division=None)
    assert revised(res, engine).isna().all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smapc_equals_forecast_percentage_change(engine):
    df = quantile_volatility_df(engine)
    models = ["model", "lo", "hi"]
    smapc = volatility_to_pandas(fs.smapc(df, models), engine)
    fpc = volatility_to_pandas(fs.forecast_percentage_change(df, models), engine)
    pd.testing.assert_frame_equal(smapc, fpc)
    assert fs.smapc.__name__ == "smapc"


def _missing_quantile_df(engine, lo_d3=np.nan, hi_d3=13.0):
    """Cutoff 1 revises d2 and d3 with y=10; `lo_d3`/`hi_d3` are the revisions of d3."""
    df = pd.DataFrame(
        {
            "unique_id": "id0",
            "ds": [1, 2, 3, 2, 3, 4],
            "cutoff": [0, 0, 0, 1, 1, 1],
            "y": 10.0,
            "lo": [8.0, 8.0, 9.0, 9.0, lo_d3, 9.0],
            "hi": [12.0, 12.0, 11.0, 14.0, hi_d3, 12.0],
        }
    )
    return _engine(df, engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_spec_check_gets_the_paired_frame_once_on_eager_input(engine):
    seen = []

    @stability.point()
    def probe(df, models, id_col="unique_id", time_col="ds", cutoff_col="cutoff"):
        return StabilitySpec(rows=lambda p: p.current - p.previous, check=seen.append)

    df = _missing_quantile_df(engine)
    probe(df, ["lo"])
    assert len(seen) == 1 and isinstance(seen[0], nw.DataFrame)
    assert "__ufs_prev_lo" in seen[0].columns
    if engine == "polars":
        probe(df.lazy(), ["lo"]).collect()
        assert len(seen) == 1


Q2, M2 = np.array([0.1, 0.9]), {"m": ["lo", "hi"]}


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_averages_present_quantiles(engine):
    df = _missing_quantile_df(engine)
    # EV of d2 is (0 + 2) / 2 = 1; d3 lost lo, so its EV is hi's alone,
    # 1.8 - 0.1 + 0.3 = 2; the scale is |y| of both pairs
    with pytest.warns(
        UserWarning, match=r"1 pairs of model 'm' .* quantiles \[0.1\]"
    ) as rec:
        ev = fs.excess_volatility(df, M2, Q2)
    assert rec[0].filename == __file__
    assert revised(ev, engine, "m").item() == pytest.approx(3 / 20)
    if engine == "polars":
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            lazy = fs.excess_volatility(df.lazy(), M2, Q2).collect()
        pl.testing.assert_frame_equal(lazy, ev)
    # with every quantile of d3 missing the pair is dropped, as before
    df = _missing_quantile_df(engine, hi_d3=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ev = fs.excess_volatility(df, M2, Q2)
    assert revised(ev, engine, "m").item() == pytest.approx(1 / 10)


@stability.quantiles(uses_target=True)
def _ev_with_recomputed_mask(
    df,
    models,
    quantiles,
    id_col="unique_id",
    time_col="ds",
    target_col="y",
    cutoff_col="cutoff",
):
    """sEV with the original abs_y, which rebuilt EV to find the scored pairs."""

    qs = np.asarray(quantiles)

    def ev(p):
        per_q = [
            _pinball(u, b, q) - _pinball(p.y, b, q) + _pinball(p.y, u, q)
            for b, u, q in zip(p.previous, p.current, qs)
        ]
        present = [e.is_finite().fill_null(False) for e in per_q]
        total = nw.sum_horizontal(
            *(nw.when(ok).then(e) for e, ok in zip(per_q, present))
        )
        n = nw.sum_horizontal(*(ok.cast(nw.Int64) for ok in present))
        return total / nw.when(n > 0).then(n)

    def abs_y(p):
        return nw.when(ev(p).is_finite()).then(p.y.abs())

    def combine(g):
        n_scored = (g.n > 0).cast(nw.Int64).sum().over(id_col)
        scale = g["abs_y"].sum().over(id_col) / n_scored
        return nw.when(scale != 0).then(g["ev"] / scale)

    return StabilitySpec(rows={"ev": ev, "abs_y": abs_y}, agg="sum", combine=combine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_mask_matches_recomputed_ev_mask(engine):
    nan = np.nan
    rows = []
    # a: NaN target, NaN lo at one cutoff, and cutoff 3 missing (0, 1, 2, 4)
    # b: clean; c: every target missing, so no pair is scored
    for uid, cutoffs in [("a", [0, 1, 2, 4]), ("b", [0, 1, 2]), ("c", [0, 1, 2])]:
        for c in cutoffs:
            for k in range(1, 4):
                ds = c + k
                y = nan if (uid == "c" or (uid == "a" and ds == 3)) else 5.0 + ds
                lo = nan if (uid == "a" and c == 1 and k == 1) else 4.0 + ds + c % 2
                rows.append((uid, ds, c, y, lo, 6.0 + ds - 0.5 * c))
    df = pd.DataFrame(rows, columns=["unique_id", "ds", "cutoff", "y", "lo", "hi"])
    df = _engine(df, engine)
    if engine == "polars":
        # null instead of NaN on part of the data
        df = df.with_columns(
            pl.when(
                (pl.col("unique_id") == "b")
                & (pl.col("cutoff") == 1)
                & (pl.col("ds") == 3)
            )
            .then(None)
            .otherwise(pl.col("hi"))
            .alias("hi")
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = fs.excess_volatility(df, M2, Q2)
        old = _ev_with_recomputed_mask(df, M2, Q2)
    new, old = (volatility_to_pandas(r, engine) for r in (new, old))
    pd.testing.assert_frame_equal(new, old)
    assert new.loc[new["unique_id"] == "c", "m"].isna().all()
    assert new["m"].notna().any()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smqpc_scores_each_quantile_on_its_own_pairs(engine):
    df = _missing_quantile_df(engine)
    # lo scores d2 only, hi scores d2 and d3
    res = fs.smqpc(df, M2, Q2)
    lo, hi = 200 * 1 / 17, (200 * 2 / 26 + 200 * 2 / 24) / 2
    assert revised(res, engine, "m").item() == pytest.approx((lo + hi) / 2)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smqpc_warns_when_a_cutoff_averages_fewer_quantiles(engine):
    df = pd.DataFrame(
        {
            "unique_id": "id0",
            "ds": [1, 2, 3, 2, 3, 4],
            "cutoff": [0, 0, 0, 1, 1, 1],
            "lo": [8.0, 8.0, 9.0, np.nan, np.nan, np.nan],
            "hi": [12.0, 12.0, 11.0, 14.0, 13.0, 12.0],
        }
    )
    df = _engine(df, engine)
    with pytest.warns(
        UserWarning, match=r"smqpc: 1 cutoffs .* quantiles \[0.1\]"
    ) as rec:
        res = fs.smqpc(df, M2, Q2)
    assert rec[0].filename == __file__
    # only hi has pairs at the cutoff, so its sQPC is the score
    assert revised(res, engine, "m").item() == pytest.approx(
        (200 * 2 / 26 + 200 * 2 / 24) / 2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fs.smqpc(_missing_quantile_df(engine), M2, Q2)
        if engine == "polars":
            fs.smqpc(df.lazy(), M2, Q2).collect()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smqpc_does_not_warn_when_every_quantile_is_missing_at_a_cutoff(engine):
    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 6 + ["b"] * 6,
            "ds": [1, 2, 3, 2, 3, 4] * 2,
            "cutoff": [0, 0, 0, 1, 1, 1] * 2,
            "lo": [8.0, 8.0, 9.0, np.nan, np.nan, np.nan]
            + [8.0, 8.0, 9.0, 8.0, 9.0, 9.0],
            "hi": [12.0, 12.0, 11.0, np.nan, np.nan, np.nan]
            + [12.0, 12.0, 11.0, 14.0, 13.0, 12.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = volatility_to_pandas(fs.smqpc(_engine(df, engine), M2, Q2), engine)
    at_cutoff = res[(res["unique_id"] == "a") & (res["cutoff"] == 1)]
    assert len(at_cutoff) == 1 and at_cutoff["m"].isna().all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smqpc_warns_when_a_quantile_forecast_is_infinite(engine):
    df = pd.DataFrame(
        {
            "unique_id": "id0",
            "ds": [1, 2, 3, 2, 3, 4],
            "cutoff": [0, 0, 0, 1, 1, 1],
            "lo": [8.0, 8.0, 9.0, np.inf, np.inf, np.inf],
            "hi": [12.0, 12.0, 11.0, 14.0, 13.0, 12.0],
        }
    )
    with pytest.warns(UserWarning, match=r"smqpc: 1 cutoffs .* quantiles \[0.1\]"):
        fs.smqpc(_engine(df, engine), M2, Q2)


# --- MASC and RMSSC -----------------------------------------------------------

# Serie "a" has cutoffs 3 and 4 (h=3): cutoff 4 revises d5 from 1 to 3
# and d6 from 2 to 6, so the mean |change| is 3 and the mean squared change is 10.
# Serie "b" is constant (zero scale) and serie "c" is missing from the training set.
SC_TRAIN = {"unique_id": ["a"] * 6 + ["b"] * 6, "ds": list(range(6)) * 2,
            "y": [1.0, 3.0, 2.0, 6.0, 4.0, 9.0] + [5.0] * 6}  # fmt: skip
SC_DF = {
    "unique_id": [u for u in "abc" for _ in range(6)],
    "ds": [4, 5, 6, 5, 6, 7] * 3,
    "cutoff": [3, 3, 3, 4, 4, 4] * 3,
    "m": [0.0, 1.0, 2.0, 3.0, 6.0, 0.0] * 3,
}
# (seasonality, scale_origin) -> (MASC, RMSSC) of serie "a". "previous" scales by
# y[0..3] = 1, 3, 2, 6 and "current" by y[0..4] = 1, 3, 2, 6, 4
SC_EXPECTED = {
    (1, "previous"): (3 / (7 / 3), math.sqrt(10 / 7)),  # |diffs| 2, 1, 4
    (2, "previous"): (3 / 2, math.sqrt(10 / 5)),  # |diffs| 1, 3
    (1, "current"): (3 / (9 / 4), math.sqrt(10 / (25 / 4))),  # |diffs| 2, 1, 4, 2
    (2, "current"): (3 / 2, math.sqrt(10 / (14 / 3))),  # |diffs| 1, 3, 2
}


@pytest.mark.parametrize(
    "engine, lazy", [("pandas", False), ("polars", False), ("polars", True)]
)
@pytest.mark.parametrize("per_cutoff_train", [False, True])
@pytest.mark.parametrize("seasonality, origin", list(SC_EXPECTED))
def test_scaled_change_hand_computed(
    engine, lazy, per_cutoff_train, seasonality, origin
):
    train = pd.DataFrame(SC_TRAIN)
    if per_cutoff_train:
        # one training window per cutoff, as cross-validation would give
        train = pd.concat(
            [train[train["ds"] <= c].assign(cutoff=c) for c in (3, 4)]
        ).reset_index(drop=True)
    train, df = _frame(train.to_dict("list"), engine), _frame(SC_DF, engine)
    if lazy:
        train, df = train.lazy(), df.lazy()
    for name, expected in zip(["masc", "rmssc"], SC_EXPECTED[seasonality, origin]):
        metric = getattr(fs, name)
        res = metric(df, ["m"], seasonality, train, scale_origin=origin)
        res = nw.from_native(res.collect() if lazy else res)
        assert res.select("unique_id", "cutoff").rows() == [
            ("a", 3), ("b", 3), ("c", 3), ("a", 4), ("b", 4), ("c", 4)
        ]  # fmt: skip
        values = res["m"].to_list()
        np.testing.assert_allclose(values[3], expected)
        # first cutoffs have no revision, "b" has a zero scale, "c" no training data
        for value in [*values[:3], *values[4:]]:
            _assert_null(value, engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_scaled_change_zero_division(engine):
    train, df = _frame(SC_TRAIN, engine), _frame(SC_DF, engine)
    for metric in (fs.masc, fs.rmssc):
        res = nw.from_native(metric(df, ["m"], 1, train, zero_division=7.0))
        assert res.filter(nw.col("unique_id") == "b", nw.col("cutoff") == 4)[
            "m"
        ].to_list() == [7.0]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("origin", ["previous", "current"])
def test_truncated_train_warns(engine, origin):
    # train ends at t=20, cutoffs 20/21/22 need history up to t=21 or 22
    train = _frame({"unique_id": ["a"] * 20, "ds": list(range(1, 21)),
                    "y": [float(t % 3) for t in range(20)]}, engine)  # fmt: skip
    df = _frame({"unique_id": ["a"] * 6, "ds": [21, 22, 22, 23, 23, 24],
                 "cutoff": [20, 20, 21, 21, 22, 22], "m": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
                engine)  # fmt: skip
    with pytest.warns(UserWarning, match=r"ends before a cutoff .* 1 series") as rec:
        fs.masc(df, ["m"], 1, train, scale_origin=origin)
    assert rec[0].filename == __file__
    # a lazy frame is never read, and a per-cutoff `train_df` has explicit windows
    per_cutoff = nw.from_native(train).with_columns(cutoff=nw.lit(20)).to_native()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fs.rmssc(df, ["m"], 1, per_cutoff, scale_origin=origin)
        if engine == "polars":
            fs.masc(df.lazy(), ["m"], 1, train.lazy(), scale_origin=origin).collect()


def test_scaled_change_scale_origin_is_validated():
    df, train = pd.DataFrame(SC_DF), pd.DataFrame(SC_TRAIN)
    with pytest.raises(ValueError, match="origin must be"):
        fs.masc(df, ["m"], 1, train, scale_origin="older")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_evaluate_scaled_change(engine):
    df = _frame({**SC_DF, "y": [1.0] * 18}, engine)
    train = _frame({**SC_TRAIN, "unique_id": ["a"] * 6 + ["c"] * 6}, engine)
    df = nw.from_native(df).filter(nw.col("unique_id") != "b").to_native()
    metrics = [partial(fs.masc, seasonality=2), partial(fs.rmssc, seasonality=1)]
    res = nw.from_native(evaluate(df, metrics, train_df=train))
    assert sorted(set(res["metric"].to_list())) == ["masc", "rmssc"]
    masc = res.filter(nw.col("metric") == "masc", nw.col("unique_id") == "a")
    np.testing.assert_allclose(masc["m"].to_list()[1], SC_EXPECTED[2, "previous"][0])


# --- cases, as in test_losses.py ----------------------------------------------

# fmt: off
NULL = None
# cutoff 1 revises d2 from 0 to 0 (0/0) and d3 from 0 to 10 (200)
FPC = {"unique_id": ["id0"] * 6, "ds": [1, 2, 3, 2, 3, 4], "cutoff": [0, 0, 0, 1, 1, 1],
       "y": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0], "m": [5.0, 0.0, 0.0, 0.0, 10.0, 0.0]}
# y at d4 is missing: only cutoff 2 revises a forecast of d4
EV = {"unique_id": ["id0"] * 9, "ds": [1, 2, 3, 2, 3, 4, 3, 4, 5], "cutoff": [0, 0, 0, 1, 1, 1, 2, 2, 2],
      "y": [10.0] * 5 + [None, 10.0, None, 10.0], "m": [10.0, 12.0, 9.0, 11.0, 8.0, 10.0, 9.0, 13.0, 10.0]}
FPC_ARGS = ("forecast_percentage_change", FPC, ["m"])
EV_ARGS = ("excess_volatility", EV, {"m": ["m"]})
CASES = {
    # the first cutoff has no revision; 0/0 is skipped or filled
    "fpc_0/0_zero": (*FPC_ARGS, {}, [NULL, 100.0]),
    "fpc_0/0_skipped": (*FPC_ARGS, {"zero_division": None}, [NULL, 200.0]),
    "fpc_0/0_filled": (*FPC_ARGS, {"zero_division": 7.0}, [NULL, 103.5]),
    "ev_missing_y": (*EV_ARGS, {"quantiles": [0.5]}, [NULL, 1 / 15, 0.0]),
    **{f"{name}_quantiles_mismatch": (name, EV, {"m1": ["m"] * 3}, {"quantiles": np.array([0.1, 0.9])},
                                      (ValueError, "Got 2 quantiles, but model 'm1' has 3"))
       for name in ("excess_volatility", "smqpc")},
}
# fmt: on


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("case", CASES)
def test_cases(case, engine):
    name, data, models, kwargs, expected = CASES[case]
    df = _frame(data, engine)
    metric = getattr(fs, name)
    if isinstance(expected, tuple):
        with pytest.raises(expected[0], match=expected[1]):
            metric(df, models, **kwargs)
        return
    res = nw.from_native(metric(df, models, **kwargs))
    keys = ["cutoff", "unique_id"]
    assert res[keys].rows() == nw.from_native(df)[keys].unique().sort(keys).rows()
    for value, exp in zip(res["m"].to_list(), expected, strict=True):
        if exp is NULL:
            _assert_null(value, engine)
        else:
            np.testing.assert_allclose(value, exp)


# --- contract every public stability metric meets ------------------------------

DEFAULTS = {"id_col": "unique_id", "target_col": "y", "cutoff_col": "cutoff",
            "time_col": "ds"}  # fmt: skip
_ITC = ("id_col", "time_col", "cutoff_col")
SIGNATURES = {
    **dict.fromkeys(["forecast_percentage_change", "smapc", "sqpc"], _ITC),
    "smqpc": ("quantiles", *_ITC),
    "excess_volatility": ("quantiles", "id_col", "time_col", "target_col", "cutoff_col"),
    **dict.fromkeys(["masc", "rmssc"], ("seasonality", "train_df", "id_col", "target_col",
                                        "cutoff_col", "time_col")),
}  # fmt: skip
RATIO_NAMES = ["forecast_percentage_change", "smapc", "sqpc", "smqpc", "masc", "rmssc"]


def _missing_cutoff(engine):
    """3 series of lengths 20/25/30, 3 cutoffs, h=4, step=2, with NaN y, a NaN
    prediction (null on polars), y=0, a 0/0 row and a constant (zero-scale) serie."""
    rng = np.random.default_rng(0)
    train, cv = [], []
    for uid, n in zip("abc", [20, 25, 30]):
        y = 10 + rng.random(n) if uid != "c" else np.full(n, 5.0)
        train.append(pd.DataFrame({"unique_id": uid, "ds": np.arange(n), "y": y}))
        for c in (n - 8, n - 6, n - 4):
            ds = np.arange(c + 1, c + 5)
            y = 10 + rng.random(4)
            cv.append(pd.DataFrame({"unique_id": uid, "ds": ds, "cutoff": c, "y": y}))
    train = pd.concat(train, ignore_index=True)
    df = pd.concat(cv, ignore_index=True)
    for m in ("m1", "m2"):
        df[m] = df["y"] + rng.normal(size=len(df))
    df.loc[1, "y"] = np.nan
    df.loc[5, "m1"] = np.nan
    df.loc[14, "y"] = 0.0
    df.loc[[20, 21], ["y", "m1", "m2"]] = 0.0
    for m in ("m1", "m2"):
        df[f"{m}-lo-80"], df[f"{m}-hi-80"] = df[m] - 1, df[m] + 1
    if engine == "polars":
        df = pl.from_pandas(df, nan_to_null=False)
        df, train = df.with_columns(pl.col("m1").fill_nan(None)), pl.from_pandas(train)
    return df, train


def _call(name, df, train, **kwargs):
    metric = getattr(fs, name)
    params = inspect.signature(metric).parameters
    kind = stability_meta(metric).input_kind
    models = ["m1", "m2"]
    if kind == "quantile":
        models = {m: f"{m}-lo-80" for m in models}
    elif kind == "quantiles":
        models = {m: [f"{m}-lo-80", m, f"{m}-hi-80"] for m in models}
    extra = {
        "train_df": train,
        "seasonality": 2,
        "quantiles": np.array([0.1, 0.5, 0.9]),
    }
    kwargs.update({k: v for k, v in extra.items() if k in params})
    return nw.from_native(metric(df, models, **kwargs))


@pytest.mark.parametrize("name", NAMES)
def test_declaration_and_signature(name):
    metric = getattr(fs, name)
    assert metric.__name__ == name
    assert isinstance(stability_meta(metric), StabilityMeta)
    assert "Args:" in metric.__doc__ and "Returns:" in metric.__doc__
    params = inspect.signature(metric).parameters
    positional = [p for p in params.values() if p.kind is p.POSITIONAL_OR_KEYWORD]
    assert [p.name for p in positional] == ["df", "models", *SIGNATURES[name]]
    for p in positional:
        assert repr(p.default) == repr(DEFAULTS.get(p.name, p.empty))
    assert "skipna" not in params
    if name in RATIO_NAMES:
        assert params["zero_division"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("name", NAMES)
def test_engines_sorting_and_lazy(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = {e: _call(name, *_missing_cutoff(e)) for e in ("pandas", "polars")}
        df, train = _missing_cutoff("polars")
        lazy = _call(name, df.lazy(), train.lazy()).to_native().collect()
    pl.testing.assert_frame_equal(lazy, res["polars"].to_native())
    for out in res.values():
        keys = out.select("cutoff", "unique_id")
        assert keys.rows() == keys.sort("cutoff", "unique_id").rows()
    pd_res = res["pandas"].to_native()
    assert pd_res.index.equals(pd.RangeIndex(len(pd_res)))
    pd.testing.assert_frame_equal(pd_res, res["polars"].to_pandas(), check_dtype=False)
    if not stability_meta(getattr(fs, name)).uses_target:
        for engine, out in res.items():
            df, train = _missing_cutoff(engine)
            df = nw.from_native(df).drop("y").to_native()
            assert _call(name, df, train).to_pandas().equals(out.to_pandas())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", RATIO_NAMES)
def test_zero_division_on_all_zero_frame(engine, name):
    df, train = _missing_cutoff("pandas")
    df[[c for c in df.columns if c not in ("unique_id", "ds", "cutoff")]] = 0.0
    train["y"] = 0.0
    df, train = _engine(df, engine), _engine(train, engine)
    default = _call(name, df, train).to_pandas()
    filled = _call(name, df, train, zero_division=7.0).to_pandas()
    values = [c for c in filled.columns if c not in ("unique_id", "cutoff")]
    # the first cutoff of each serie has no revision to pair with
    cutoff = filled["cutoff"]
    first = cutoff == cutoff.groupby(filled["unique_id"]).transform("min")
    assert filled.loc[first, values].isna().all().all()
    default, filled = default[~first], filled[~first]
    zero = inspect.signature(getattr(fs, name)).parameters["zero_division"].default
    if zero is None:
        assert default[values].isna().all().all()
    else:
        assert (default[values] == zero).all().all()
    assert (filled[values] == 7.0).all().all()


# --- decorator ---------------------------------------------------------------


@stability.point()
def _change(df, models, id_col="unique_id", time_col="ds", cutoff_col="cutoff"):
    return StabilitySpec(rows=lambda p: (p.current - p.previous).abs())


@stability.point()
def _changed(df, models, id_col="unique_id", time_col="ds", cutoff_col="cutoff"):
    return StabilitySpec(rows=lambda p: p.current != p.previous)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_boolean_rows(engine):
    # cutoff 1 keeps date 2 at 2 and moves date 3 from 3 to 5
    df = volatility_df(engine, [[1.0, 2.0, 3.0], [2.0, 5.0, 9.0]], h=3)
    res = volatility_to_pandas(_changed(df, ["model"]), engine)
    np.testing.assert_allclose(res["model"], [np.nan, 0.5])


def test_custom_metric_and_meta():
    df = volatility_df("pandas", [[10.0, 10.0], [20.0, 20.0]], h=2)
    res = _change(df, ["model"])
    np.testing.assert_allclose(res["model"], [np.nan, 10.0])
    assert (
        stability_meta(partial(partial(_change), models=["model"])) == StabilityMeta()
    )
    assert stability_meta(ufl.mae) is None


def _decorate(params, **kwargs):
    namespace: dict = {}
    exec(f"def f({params}): pass", namespace)
    return stability(**kwargs)(namespace["f"])


_BASE = "df, models, id_col, time_col, cutoff_col"


@pytest.mark.parametrize(
    "make, exc, match",
    [
        (lambda: _decorate("df, models, id_col, time_col"), TypeError, "cutoff_col"),
        (lambda: _decorate(_BASE, uses_target=True), TypeError, "target_col"),
        (lambda: _decorate(f"{_BASE}, train_df"), TypeError, "target_col"),
        (lambda: stability(input_kind="interval"), ValueError, "input_kind"),
        (lambda: StabilitySpec(rows=lambda p: p.y, agg="median"), ValueError, "agg"),
        (lambda: StabilitySpec(rows={}), ValueError, "empty"),
        (lambda: StabilitySpec(rows={"_n": abs}), ValueError, "reserved"),
        (lambda: StabilitySpec(rows={"a": abs, "b": abs}), ValueError, "combine"),
    ],
)
def test_invalid_declarations(make, exc, match):
    with pytest.raises(exc, match=match):
        make()


def test_metric_must_return_spec():
    @stability.point()
    def bad(df, models, id_col="unique_id", time_col="ds", cutoff_col="cutoff"):
        return None

    with pytest.raises(TypeError, match="must return a StabilitySpec"):
        bad(volatility_df("pandas", [[1.0], [2.0]], h=1), ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_custom_scale_must_return_scale_column(engine):
    @stability.point()
    def bad(
        df,
        models,
        id_col="unique_id",
        time_col="ds",
        cutoff_col="cutoff",
        target_col="y",
    ):
        return StabilitySpec(
            rows=lambda p: p.current - p.previous,
            scale=lambda ctx: ctx.df.with_columns(s=nw.lit(1.0)),
        )

    df = volatility_df(engine, [[1.0, 2.0], [2.0, 3.0]], h=2)
    with pytest.raises(ValueError, match='must return a "scale" column'):
        bad(df, ["model"])


def test_needs_train_is_read_from_the_signature():
    assert stability_meta(fs.masc).needs_train
    assert not stability_meta(fs.forecast_percentage_change).needs_train


# --- evaluate ------------------------------------------------------------------


def _cv(n_series=3, n_cutoffs=3, h=4, level=(80,)):
    series = generate_series(n_series, n_models=1, level=list(level), engine="pandas")
    folds = []
    cutoffs = pd.date_range("2000-02-01", periods=n_cutoffs, freq="D")
    for cutoff in cutoffs:
        fold = series[series["ds"] > cutoff].groupby("unique_id", observed=True).head(h)
        folds.append(fold.assign(cutoff=cutoff))
    return pd.concat(folds, ignore_index=True), series


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "metric", [fs.forecast_percentage_change, fs.excess_volatility]
)
def test_evaluate_forwards_time_and_cutoff_cols(engine, metric):
    df, _ = _cv()
    renamed = df.rename(columns={"ds": "date", "cutoff": "fold"})
    df, renamed = _engine(df, engine), _engine(renamed, engine)
    expected = evaluate(df, [metric], level=[80])
    result = evaluate(renamed, [metric], level=[80], time_col="date", cutoff_col="fold")
    result = nw.from_native(result).rename({"fold": "cutoff"}).to_native()
    if engine == "pandas":
        pd.testing.assert_frame_equal(result, expected)
    else:
        pl.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_evaluate_names_stability_metrics(engine):
    df, _ = _cv(n_series=2, n_cutoffs=2, h=3, level=(80, 90))
    df = _engine(df, engine)
    metrics = [fs.smapc, fs.forecast_percentage_change, fs.sqpc, fs.smqpc]
    res = evaluate(df, metrics, level=[80, 90], agg_fn="mean")
    names = nw.from_native(res)["metric"].unique().sort().to_list()
    assert names == [
        "forecast_percentage_change",
        "smapc",
        "smqpc",
        "sqpc_q0.05",
        "sqpc_q0.1",
        "sqpc_q0.9",
        "sqpc_q0.95",
    ]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.filterwarnings("ignore:`train_df` ends before")
def test_evaluate_mixes_accuracy_and_stability_metrics(engine):
    df, series = _cv()
    train = series[series["ds"] <= pd.Timestamp("2000-02-01")][["unique_id", "ds", "y"]]
    df, train = _engine(df, engine), _engine(train, engine)
    masc = partial(fs.masc, seasonality=1)
    res = evaluate(
        df,
        [ufl.mae, fs.forecast_percentage_change, fs.excess_volatility, masc],
        level=[80],
        train_df=train,
    )
    res = nw.from_native(res)
    q_models = {"model0": ["model0-lo-80", "model0-hi-80"]}
    direct = {
        "mae": ufl.mae(df, ["model0"]),
        "forecast_percentage_change": fs.forecast_percentage_change(df, ["model0"]),
        "excess_volatility": fs.excess_volatility(df, q_models, np.array([0.1, 0.9])),
        "masc": fs.masc(df, ["model0"], 1, train),
    }
    for name, expected in direct.items():
        got = res.filter(nw.col("metric") == name).sort("cutoff", "unique_id")
        expected = nw.from_native(expected).sort("cutoff", "unique_id")
        np.testing.assert_allclose(
            got["model0"].to_numpy(), expected["model0"].to_numpy(), equal_nan=True
        )
        assert got["cutoff"].to_list() == expected["cutoff"].to_list()


def test_distributed_evaluate_rejects_stability_metrics():
    df, _ = _cv()
    with pytest.raises(NotImplementedError, match="stability"):
        evaluate(dd.from_pandas(df, npartitions=2), [fs.forecast_percentage_change])


def _staggered_df(engine, bad=None):
    """Series a, b have cutoffs 0..3; series c only 2..3, so cutoff 2 is c's first."""
    rows = [
        (uid, c + k + 1, c, np.nan if (uid, c) == bad else b + c**2 + k)
        for uid, first, b in [("a", 0, 10.0), ("b", 0, 20.0), ("c", 2, 30.0)]
        for c in range(first, 4)
        for k in range(2)
    ]
    df = pd.DataFrame(rows, columns=["unique_id", "ds", "cutoff", "model"])
    return _engine(df.assign(y=df["ds"].astype(float)), engine)


def _fpc(df, **kw):
    """forecast_percentage_change from evaluate, as pandas."""
    res = evaluate(df, [fs.forecast_percentage_change], **kw)
    return nw.from_native(res).to_pandas()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "kw", [dict(agg_fn="mean"), dict(agg_fn="weighted_mean", weights="auto")]
)
def test_evaluate_agg_ignores_first_cutoff_of_each_series(engine, kw):
    df = _staggered_df(engine)
    per_series = _fpc(df).set_index(["unique_id", "cutoff"])["model"]
    res = _fpc(df, skipna=False, **kw).set_index("cutoff")["model"]
    assert 0 not in res.index
    # equal weights for every series here, so both aggregations are the plain mean
    assert res[2] == pytest.approx((per_series["a", 2] + per_series["b", 2]) / 2)
    assert res[3] == pytest.approx(per_series.xs(3, level="cutoff").mean())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_evaluate_agg_keeps_genuine_missing_scores(engine):
    df = _staggered_df(engine, bad=("a", 3))
    with pytest.warns(UserWarning, match="with no values"):
        res = _fpc(df, agg_fn="mean", skipna=False).set_index("cutoff")["model"]
    assert np.isnan(res[3])
    assert not np.isnan(res[2])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_evaluate_without_agg_keeps_first_cutoff_rows(engine):
    res = _fpc(_staggered_df(engine))
    assert len(res) == 10
    first = res[(res["unique_id"] == "c") & (res["cutoff"] == 2)]
    assert first["model"].isna().all()
