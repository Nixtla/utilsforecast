import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest

from utilsforecast.ensembling import ensemble_forecast_windows


def _cv_df(engine="pandas", n_series=2, n_windows=6, h=4, step_size=1, seed=0):
    """Cross-validation output with overlapping windows, shuffled rows and a missing forecast."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_series):
        for t in range(n_windows):
            cutoff = pd.Timestamp("2000-01-01") + pd.Timedelta(days=t * step_size)
            for k in range(1, h + 1):
                rows.append(
                    {
                        "unique_id": f"id_{i}",
                        "ds": cutoff + pd.Timedelta(days=k),
                        "cutoff": cutoff,
                        "y": rng.normal(),
                        "model0": rng.normal(),
                        "model1": rng.normal(),
                    }
                )
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.loc[3, "model0"] = np.nan
    if engine == "polars":
        return pl.from_pandas(df).with_columns(
            pl.col("model0").fill_nan(None).alias("model0")
        )
    return df


def _reference(df, model, method, window_size, alpha):
    """Pool the forecasts of each date from the same or earlier cutoffs, one row at a time."""
    df = nw.from_native(df).to_pandas()
    rank = df.groupby("unique_id")["cutoff"].rank(method="dense").astype(int)
    df = df.assign(_fcd=rank)
    out = []
    for _, row in df.iterrows():
        if pd.isna(row[model]):
            out.append(np.nan)
            continue
        k = row["_fcd"] - df["_fcd"]
        in_pool = (df["unique_id"] == row["unique_id"]) & (df["ds"] == row["ds"])
        in_pool &= (k >= 0) & (k < (window_size or np.inf))
        values, lags = df.loc[in_pool, model], k[in_pool]
        lags = lags[values.notna()]
        values = values.dropna()
        if values.empty:
            out.append(np.nan)
        elif method == "mean":
            out.append(values.mean())
        elif method == "median":
            out.append(values.median())
        else:
            weights = (1 - alpha) ** lags
            out.append((weights * values).sum() / weights.sum())
    return np.array(out)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("method", ["mean", "median", "ewm"])
@pytest.mark.parametrize("step_size", [1, 2, 3])
@pytest.mark.parametrize("window_size", [None, 2])
def test_matches_reference(engine, method, step_size, window_size):
    df = _cv_df(engine=engine, step_size=step_size)
    res = ensemble_forecast_windows(
        df,
        models=["model0", "model1"],
        method=method,
        window_size=window_size,
        alpha=0.3,
    )
    res_nw = nw.from_native(res)
    df_nw = nw.from_native(df)
    assert res_nw.columns == df_nw.columns
    for col in ["unique_id", "ds", "cutoff", "y"]:
        assert res_nw[col].to_list() == df_nw[col].to_list()
    for model in ["model0", "model1"]:
        expected = _reference(df, model, method, window_size, alpha=0.3)
        np.testing.assert_allclose(
            res_nw[model].to_numpy().astype(float), expected, rtol=1e-12
        )


@pytest.mark.parametrize("method", ["mean", "median", "ewm"])
def test_lazy_matches_eager(method):
    df = _cv_df(engine="polars", step_size=2)
    models = ["model0", "model1"]
    lazy = ensemble_forecast_windows(df.lazy(), models=models, method=method)
    assert isinstance(lazy, pl.LazyFrame)
    eager = ensemble_forecast_windows(df, models=models, method=method)
    keys = ["unique_id", "ds", "cutoff"]
    pl.testing.assert_frame_equal(lazy.collect(), eager.sort(keys))


def test_hand_computed():
    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 6,
            "cutoff": pd.to_datetime(
                ["2000-01-01"] * 2 + ["2000-01-02"] * 2 + ["2000-01-03"] * 2
            ),
            "ds": pd.to_datetime(
                [
                    "2000-01-02",
                    "2000-01-03",
                    "2000-01-03",
                    "2000-01-04",
                    "2000-01-04",
                    "2000-01-05",
                ]
            ),
            "model": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        }
    )
    mean = ensemble_forecast_windows(df, models=["model"], method="mean")
    np.testing.assert_allclose(mean["model"], [1.0, 2.0, 3.0, 8.0, 12.0, 32.0])
    ewm = ensemble_forecast_windows(df, models=["model"], method="ewm", alpha=0.5)
    # 2000-01-03 from the second cutoff: (4 + 0.5 * 2) / (1 + 0.5)
    np.testing.assert_allclose(ewm["model"], [1.0, 2.0, 10 / 3, 8.0, 40 / 3, 32.0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_missing_forecasts(engine):
    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 3,
            "cutoff": pd.to_datetime(["2000-01-01", "2000-01-02", "2000-01-03"]),
            "ds": pd.to_datetime(["2000-01-04"] * 3),
            "model": [10.0, np.nan, 14.0],
        }
    )
    expected = [10.0, np.nan, 12.0]
    if engine == "polars":
        nulls = pl.from_pandas(df)
        nans = nulls.with_columns(pl.col("model").fill_null(float("nan")))
        for native in (nulls, nans):
            res = ensemble_forecast_windows(native, models=["model"])
            np.testing.assert_allclose(res["model"].to_numpy(), expected)
    else:
        res = ensemble_forecast_windows(df, models=["model"])
        np.testing.assert_allclose(res["model"], expected)
    # a dropped row is not pooled either
    res = ensemble_forecast_windows(df.drop(index=1), models=["model"])
    np.testing.assert_allclose(res["model"], [10.0, 12.0])


@pytest.mark.parametrize("method", ["mean", "median", "ewm"])
def test_is_causal(method):
    df = _cv_df()
    last = df["cutoff"].max()
    changed = df.copy()
    changed.loc[changed["cutoff"] == last, ["model0", "model1"]] += 100.0
    res = ensemble_forecast_windows(df, models=["model0", "model1"], method=method)
    res_changed = ensemble_forecast_windows(
        changed, models=["model0", "model1"], method=method
    )
    earlier = df["cutoff"] < last
    pd.testing.assert_frame_equal(res[earlier], res_changed[earlier])


@pytest.mark.parametrize("method", ["mean", "median", "ewm"])
def test_first_cutoff_unchanged(method):
    df = _cv_df()
    res = ensemble_forecast_windows(df, models=["model0", "model1"], method=method)
    first = df["cutoff"] == df["cutoff"].min()
    pd.testing.assert_frame_equal(res[first], df[first])


def test_no_pooling_returns_input():
    df = _cv_df()
    models = ["model0", "model1"]
    pd.testing.assert_frame_equal(
        ensemble_forecast_windows(df, models=models, window_size=1), df
    )
    pd.testing.assert_frame_equal(
        ensemble_forecast_windows(df, models=models, method="ewm", alpha=1.0), df
    )
    # non-overlapping windows leave nothing to pool
    df = _cv_df(step_size=4, h=4)
    pd.testing.assert_frame_equal(ensemble_forecast_windows(df, models=models), df)


def test_identity():
    df = _cv_df()
    assert ensemble_forecast_windows(df, models=["model0"], method="identity") is df


def test_only_models_change():
    df = _cv_df()
    res = ensemble_forecast_windows(df, models=["model0"])
    pd.testing.assert_series_equal(res["model1"], df["model1"])
    assert not np.allclose(res["model0"].iloc[4:], df["model0"].iloc[4:])


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"method": "max"}, "method must be one of"),
        ({"window_size": 0}, "window_size=0"),
        ({"method": "ewm", "alpha": 0.0}, "alpha=0.0"),
        ({"method": "ewm", "alpha": 1.5}, "alpha=1.5"),
        ({"cutoff_col": "fcd"}, "['fcd']"),
        ({"models": ["model2"]}, "['model2']"),
    ],
)
def test_errors(kwargs, msg):
    kwargs = {"models": ["model0"], **kwargs}
    with pytest.raises(ValueError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        ensemble_forecast_windows(_cv_df(), **kwargs)
