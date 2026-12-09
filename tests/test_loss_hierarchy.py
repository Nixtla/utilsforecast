import pickle
from functools import partial

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

import utilsforecast.losses as ufl
from utilsforecast.data import generate_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import (
    CFE,
    MAE,
    MAPE,
    MASE,
    MSE,
    MSSE,
    ND,
    PIS,
    RMAE,
    RMSE,
    RMSSE,
    SMAPE,
    SPIS,
    WAPE,
    Bias,
    Calibration,
    Coverage,
    ExcessVolatility,
    ForecastPercentageChange,
    Linex,
    MQLoss,
    PointLoss,
    QuantileLoss,
    ScaledCRPS,
    ScaledMQLoss,
    ScaledQuantileLoss,
    TweedieDeviance,
    WinklerScore,
)


def _to_engine(df: pd.DataFrame, engine: str, *, nan_to_null: bool = True):
    if engine == "pandas":
        return df
    return pl.from_pandas(df, nan_to_null=nan_to_null)


def _assert_frame_equal(actual, expected, engine: str):
    if engine == "pandas":
        pd.testing.assert_frame_equal(actual, expected)
    else:
        import polars.testing

        polars.testing.assert_frame_equal(actual, expected)


def _make_cv_df(engine: str):
    rows = []
    for uid, base in [("b", 10.0), ("a", 20.0)]:
        for cutoff in [1, 2, 3]:
            for step in [1, 2, 3]:
                ds = cutoff + step
                y = base + ds
                rows.append(
                    {
                        "unique_id": uid,
                        "ds": ds,
                        "cutoff": cutoff,
                        "y": y,
                        "model0": y + 0.5 * step,
                        "model1": y - 0.3 * step,
                        "model0-lo-80": y - 1.5,
                        "model0-hi-80": y + 1.5,
                        "model1-lo-80": y - 2.0,
                        "model1-hi-80": y + 2.0,
                    }
                )
    return _to_engine(pd.DataFrame(rows), engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_all_27_loss_classes_match_functions(engine):
    df = generate_series(4, n_models=2, level=[80], engine=engine)
    models = ["model0", "model1"]
    q_models = {"model0": "model0-lo-80", "model1": "model1-lo-80"}
    mq_models = {
        "model0": ["model0-lo-80", "model0-hi-80"],
        "model1": ["model1-lo-80", "model1-hi-80"],
    }
    quantiles = np.array([0.1, 0.9])

    pairs = [
        (MAE(), ufl.mae, (df, models), {}),
        (MSE(), ufl.mse, (df, models), {}),
        (RMSE(), ufl.rmse, (df, models), {}),
        (Bias(), ufl.bias, (df, models), {}),
        (CFE(), ufl.cfe, (df, models), {}),
        (PIS(), ufl.pis, (df, models), {}),
        (SPIS(), ufl.spis, (df, models), {"train_df": df}),
        (MAPE(), ufl.mape, (df, models), {}),
        (SMAPE(), ufl.smape, (df, models), {}),
        (
            MASE(seasonality=3),
            ufl.mase,
            (df, models),
            {"seasonality": 3, "train_df": df},
        ),
        (RMAE(baseline="model0"), ufl.rmae, (df, models), {"baseline": "model0"}),
        (ND(), ufl.nd, (df, models), {}),
        (WAPE(), ufl.wape, (df, models), {}),
        (
            MSSE(seasonality=3),
            ufl.msse,
            (df, models),
            {"seasonality": 3, "train_df": df},
        ),
        (
            RMSSE(seasonality=3),
            ufl.rmsse,
            (df, models),
            {"seasonality": 3, "train_df": df},
        ),
        (QuantileLoss(q=0.1), ufl.quantile_loss, (df, q_models), {"q": 0.1}),
        (
            ScaledQuantileLoss(seasonality=3, q=0.1),
            ufl.scaled_quantile_loss,
            (df, q_models),
            {"seasonality": 3, "train_df": df, "q": 0.1},
        ),
        (
            MQLoss(quantiles=quantiles),
            ufl.mqloss,
            (df, mq_models),
            {"quantiles": quantiles},
        ),
        (
            ScaledMQLoss(seasonality=3, quantiles=quantiles),
            ufl.scaled_mqloss,
            (df, mq_models),
            {"quantiles": quantiles, "seasonality": 3, "train_df": df},
        ),
        (Coverage(level=80), ufl.coverage, (df, models), {"level": 80}),
        (WinklerScore(level=80), ufl.winkler_score, (df, models), {"level": 80}),
        (Calibration(), ufl.calibration, (df, q_models), {}),
        (
            ScaledCRPS(quantiles=quantiles),
            ufl.scaled_crps,
            (df, mq_models),
            {"quantiles": quantiles},
        ),
        (
            TweedieDeviance(power=1.5),
            ufl.tweedie_deviance,
            (df, models),
            {"power": 1.5},
        ),
        (Linex(a=0.5), ufl.linex, (df, models), {"a": 0.5}),
    ]
    for cls_obj, fn, args, kw in pairs:
        cls_kw = {k: v for k, v in kw.items() if k in ("train_df",)}
        _assert_frame_equal(cls_obj(*args, **cls_kw), fn(*args, **kw), engine)

    cv_df = _make_cv_df(engine)
    _assert_frame_equal(
        ExcessVolatility(quantiles=quantiles)(cv_df, mq_models),
        ufl.excess_volatility(cv_df, mq_models, quantiles=quantiles),
        engine,
    )
    _assert_frame_equal(
        ForecastPercentageChange()(cv_df, models),
        ufl.forecast_percentage_change(cv_df, models),
        engine,
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_issue_340_repro_and_all_seasonal_naive_losses(engine):
    rng = np.random.default_rng(0)
    ds = pd.date_range("2024-01-01", periods=34, freq="D")
    y = 50 + 10 * np.sin(np.arange(34) / 3) + rng.normal(size=34)
    train = pd.DataFrame({"unique_id": "a", "ds": ds[:30], "y": y[:30]})
    test = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": ds[30:],
            "y": y[30:],
            "model": y[30:] + 2,
            "model-lo-80": y[30:] - 1,
            "model-hi-80": y[30:] + 3,
        }
    )
    shuffled = train.sample(frac=1, random_state=0).reset_index(drop=True)

    test_df = _to_engine(test, engine)
    train_df = _to_engine(train, engine)
    shuffled_df = _to_engine(shuffled, engine)

    # Exact issue #340 reproducer
    _assert_frame_equal(
        ufl.mase(test_df, ["model"], seasonality=7, train_df=shuffled_df),
        ufl.mase(test_df, ["model"], seasonality=7, train_df=train_df),
        engine,
    )
    _assert_frame_equal(
        ufl.msse(test_df, ["model"], seasonality=7, train_df=shuffled_df),
        ufl.msse(test_df, ["model"], seasonality=7, train_df=train_df),
        engine,
    )
    _assert_frame_equal(
        ufl.rmsse(test_df, ["model"], seasonality=7, train_df=shuffled_df),
        ufl.rmsse(test_df, ["model"], seasonality=7, train_df=train_df),
        engine,
    )
    _assert_frame_equal(
        ufl.scaled_quantile_loss(
            test_df,
            {"model": "model-lo-80"},
            seasonality=7,
            train_df=shuffled_df,
            q=0.1,
        ),
        ufl.scaled_quantile_loss(
            test_df, {"model": "model-lo-80"}, seasonality=7, train_df=train_df, q=0.1
        ),
        engine,
    )
    _assert_frame_equal(
        ufl.scaled_mqloss(
            test_df,
            {"model": ["model-lo-80", "model-hi-80"]},
            quantiles=np.array([0.1, 0.9]),
            seasonality=7,
            train_df=shuffled_df,
        ),
        ufl.scaled_mqloss(
            test_df,
            {"model": ["model-lo-80", "model-hi-80"]},
            quantiles=np.array([0.1, 0.9]),
            seasonality=7,
            train_df=train_df,
        ),
        engine,
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_issues_344_350_per_cutoff_train_windows_and_missing_series(engine):
    df_pd = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "ds": [4, 5],
            "cutoff": [3, 4],
            "y": [40.0, 50.0],
            "model": [30.0, 40.0],
            "model-lo-80": [25.0, 35.0],
            "model-hi-80": [35.0, 45.0],
        }
    )
    train_no_cutoff = pd.DataFrame(
        {"unique_id": ["a"] * 4, "ds": [1, 2, 3, 4], "y": [10.0, 20.0, 30.0, 40.0]}
    )
    train_with_cutoff = pd.DataFrame(
        {
            "unique_id": ["a"] * 7,
            "ds": [1, 2, 3, 1, 2, 3, 4],
            "cutoff": [3, 3, 3, 4, 4, 4, 4],
            "y": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0, 40.0],
        }
    )

    df = _to_engine(df_pd, engine)
    train_a = _to_engine(train_no_cutoff, engine)
    train_b = _to_engine(train_with_cutoff, engine)

    for loss_obj in [
        MASE(seasonality=1),
        MSSE(seasonality=1),
        RMSSE(seasonality=1),
        SPIS(),
    ]:
        _assert_frame_equal(
            loss_obj(df, ["model"], train_df=train_b),
            loss_obj(df, ["model"], train_df=train_a),
            engine,
        )

    _assert_frame_equal(
        ScaledQuantileLoss(seasonality=1, q=0.1)(
            df, {"model": "model-lo-80"}, train_df=train_b
        ),
        ScaledQuantileLoss(seasonality=1, q=0.1)(
            df, {"model": "model-lo-80"}, train_df=train_a
        ),
        engine,
    )
    _assert_frame_equal(
        ScaledMQLoss(seasonality=1, quantiles=[0.1, 0.9])(
            df, {"model": ["model-lo-80", "model-hi-80"]}, train_df=train_b
        ),
        ScaledMQLoss(seasonality=1, quantiles=[0.1, 0.9])(
            df, {"model": ["model-lo-80", "model-hi-80"]}, train_df=train_a
        ),
        engine,
    )

    missing_train = _to_engine(
        pd.DataFrame({"unique_id": ["other"], "ds": [1], "y": [1.0]}), engine
    )
    with pytest.raises(ValueError, match="missing from the train_df"):
        MASE(seasonality=1)(df, ["model"], train_df=missing_train)


@pytest.mark.parametrize("mode", ["pandas", "polars-null", "polars-nan"])
def test_skipna_across_loss_families(mode):
    engine = "pandas" if mode == "pandas" else "polars"
    nan_to_null = mode == "polars-null"
    df_pd = pd.DataFrame(
        {
            "unique_id": ["a", "a", "a", "b", "b"],
            "ds": [1, 2, 3, 1, 2],
            "y": [10.0, 20.0, 30.0, 10.0, 20.0],
            "m": [11.0, np.nan, 33.0, np.nan, np.nan],
            "m-lo-80": [9.0, np.nan, 28.0, np.nan, np.nan],
            "m-hi-80": [12.0, 22.0, 34.0, np.nan, np.nan],
        }
    )
    train_pd = pd.DataFrame(
        {
            "unique_id": ["a", "a", "a", "b", "b", "b"],
            "ds": [1, 2, 3, 1, 2, 3],
            "y": [1.0, 3.0, 6.0, 2.0, 4.0, 6.0],
        }
    )
    df = _to_engine(df_pd, engine, nan_to_null=nan_to_null)
    train_df = _to_engine(train_pd, engine, nan_to_null=nan_to_null)

    # Point, sum, ratio, scaled, single-quantile, interval
    for fn, args, kw in [
        (ufl.mae, (df, ["m"]), {}),
        (ufl.cfe, (df, ["m"]), {}),
        (ufl.nd, (df, ["m"]), {}),
        (ufl.mase, (df, ["m"]), {"seasonality": 1, "train_df": train_df}),
        (ufl.quantile_loss, (df, {"m": "m-lo-80"}), {"q": 0.1}),
        (ufl.coverage, (df, ["m"]), {"level": 80}),
    ]:
        res_skip = nw.from_native(fn(*args, **kw, skipna=True)).sort("unique_id")
        res_strict = nw.from_native(fn(*args, **kw, skipna=False)).sort("unique_id")
        # series "a" has 1 missing value -> valid when skipna=True, null when skipna=False
        # series "b" is all-missing -> always null
        assert res_skip["m"].to_list()[0] is not None and not np.isnan(
            res_skip["m"].to_list()[0]
        )
        assert res_skip["m"].to_list()[1] is None or np.isnan(
            res_skip["m"].to_list()[1]
        )
        assert all(v is None or np.isnan(v) for v in res_strict["m"].to_list())

    # Multi-quantile: mask_by_component=True drops only missing quantile when skipna=True,
    # and requires all components on all rows when skipna=False
    mq_models = {"m": ["m-lo-80", "m-hi-80"]}
    mql_skip = nw.from_native(
        ufl.mqloss(df, mq_models, quantiles=np.array([0.1, 0.9]), skipna=True)
    ).sort("unique_id")
    mql_strict = nw.from_native(
        ufl.mqloss(df, mq_models, quantiles=np.array([0.1, 0.9]), skipna=False)
    ).sort("unique_id")
    assert np.isfinite(mql_skip["m"].to_list()[0])
    assert mql_strict["m"].to_list()[0] is None or np.isnan(
        mql_strict["m"].to_list()[0]
    )

    # Constructor toggle + call-time override without mutating instance
    loss_strict = MAE(skipna=False)
    assert all(
        v is None or np.isnan(v)
        for v in nw.from_native(loss_strict(df, ["m"]))["m"].to_list()
    )
    assert np.isfinite(
        nw.from_native(loss_strict(df, ["m"], skipna=True))
        .sort("unique_id")["m"]
        .to_list()[0]
    )
    assert loss_strict.skipna is False

    with pytest.raises(TypeError, match="skipna"):
        MAE(skipna="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_zero_division_toggles_and_errors(engine):
    df_pd = pd.DataFrame(
        {
            "unique_id": ["zero", "zero", "live", "live"],
            "ds": [1, 2, 1, 2],
            "y": [0.0, 0.0, 10.0, 20.0],
            "m": [0.0, 0.0, 12.0, 18.0],
            "base": [0.0, 0.0, 11.0, 19.0],
            "q10": [0.0, 0.0, 9.0, 19.0],
            "q90": [0.0, 0.0, 11.0, 21.0],
        }
    )
    train_pd = pd.DataFrame(
        {
            "unique_id": ["zero", "zero", "live", "live"],
            "ds": [1, 2, 1, 2],
            "y": [5.0, 5.0, 10.0, 12.0],
        }
    )
    df = _to_engine(df_pd, engine)
    train_df = _to_engine(train_pd, engine)

    # Default None -> null for MAPE/ND/MASE/RMSSE/ScaledCRPS; toggle to 4.0 works
    for fn, args, kw in [
        (ufl.mape, (df, ["m"]), {}),
        (ufl.nd, (df, ["m"]), {}),
        (ufl.wape, (df, ["m"]), {}),
        (ufl.rmae, (df, ["m"]), {"baseline": "base"}),
        (ufl.mase, (df, ["m"]), {"seasonality": 1, "train_df": train_df}),
        (ufl.msse, (df, ["m"]), {"seasonality": 1, "train_df": train_df}),
        (ufl.rmsse, (df, ["m"]), {"seasonality": 1, "train_df": train_df}),
        (
            ufl.scaled_crps,
            (df, {"m": ["q10", "q90"]}),
            {"quantiles": np.array([0.1, 0.9])},
        ),
    ]:
        default_res = nw.from_native(fn(*args, **kw)).sort("unique_id")
        filled_res = nw.from_native(fn(*args, **kw, zero_division=4.0)).sort(
            "unique_id"
        )
        zero_val = default_res["m"].to_list()[1]  # "zero" sorts after "live"
        filled_val = filled_res["m"].to_list()[1]
        assert zero_val is None or np.isnan(zero_val)
        # Crucial check for RMSSE: fill value 4.0 is NOT square-rooted
        assert filled_val == pytest.approx(4.0)

    # SMAPE defaults to 0.0 and can be toggled to None
    smape_default = nw.from_native(ufl.smape(df, ["m"])).sort("unique_id")
    smape_none = nw.from_native(ufl.smape(df, ["m"], zero_division=None)).sort(
        "unique_id"
    )
    assert smape_default["m"].to_list()[1] == pytest.approx(0.0)
    assert smape_none["m"].to_list()[1] is None or np.isnan(
        smape_none["m"].to_list()[1]
    )

    # Constructor toggle + call-time override without mutation
    mape_zero = MAPE(zero_division=0.0)
    assert (
        nw.from_native(mape_zero(df, ["m"])).sort("unique_id")["m"].to_list()[1] == 0.0
    )
    v_none = (
        nw.from_native(mape_zero(df, ["m"], zero_division=None))
        .sort("unique_id")["m"]
        .to_list()[1]
    )
    assert v_none is None or np.isnan(v_none)
    assert mape_zero.zero_division == 0.0

    # Non-ratio losses reject zero_division
    with pytest.raises(TypeError, match="zero_division"):
        MAE(zero_division=0.0)
    with pytest.raises(TypeError, match="zero_division"):
        MAE(zero_division=None)
    with pytest.raises(TypeError, match="zero_division"):
        ufl.mae(df, ["m"], zero_division=0.0)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="zero_division"):
        MAPE(zero_division=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_evaluate_with_loss_classes_partials_and_custom_subclass(engine):
    df = generate_series(4, n_models=2, level=[80], engine=engine)

    class MaxAbsLikeCustom(PointLoss):
        name = "custom_mae"

        def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
            return (y - pred).abs()

    def plain_metric(df, models, id_col="unique_id", target_col="y"):
        return (
            nw.from_native(df)
            .group_by(id_col)
            .agg(
                *[
                    (nw.col(target_col) - nw.col(m)).abs().mean().alias(m)
                    for m in models
                ]
            )
            .to_native()
        )

    res_classes = evaluate(
        df,
        metrics=[
            MAE(),
            MASE(seasonality=3),
            QuantileLoss(),
            MQLoss(),
            Coverage(),
            RMAE(baseline="model0"),
            MaxAbsLikeCustom(),
            plain_metric,
        ],
        models=["model0", "model1"],
        train_df=df,
        level=[80],
    )
    res_funcs = evaluate(
        df,
        metrics=[
            ufl.mae,
            partial(ufl.mase, seasonality=3),
            ufl.quantile_loss,
            ufl.mqloss,
            ufl.coverage,
            partial(ufl.rmae, baseline="model0"),
            ufl.mae,
            plain_metric,
        ],
        models=["model0", "model1"],
        train_df=df,
        level=[80],
    )
    res_funcs = nw.from_native(res_funcs).with_columns(
        nw.when(nw.col("metric") == "mae")
        .then(nw.col("metric"))
        .otherwise(nw.col("metric"))
    )
    df_c = nw.from_native(res_classes).sort("unique_id", "metric")
    df_f = res_funcs.sort("unique_id", "metric")
    assert set(df_c["metric"].to_list()) == {
        "mae",
        "mase",
        "quantile_loss_q0.1",
        "quantile_loss_q0.9",
        "mqloss",
        "coverage_level80",
        "rmae_model0",
        "custom_mae",
        "plain_metric",
    }
    mae_c = df_c.filter(nw.col("metric") == "mae")
    custom_c = df_c.filter(nw.col("metric") == "custom_mae")
    np.testing.assert_allclose(
        mae_c["model0"].to_numpy(), custom_c["model0"].to_numpy()
    )
    # Fixed IntervalLoss works even without `level=` passed to evaluate()
    fixed_cov = evaluate(df, metrics=[Coverage(level=80)], models=["model0", "model1"])
    assert set(nw.from_native(fixed_cov)["metric"].to_list()) == {"coverage_level80"}

    # Missing train_df error names BaseLoss metrics
    with pytest.raises(ValueError, match="mase"):
        evaluate(df, metrics=[MASE(seasonality=3)], models=["model0"])

    # Picklability for distributed execution
    restored = pickle.loads(
        pickle.dumps(MASE(seasonality=7, skipna=False, zero_division=0.0))
    )
    assert restored.seasonality == 7
    assert restored.skipna is False
    assert restored.zero_division == 0.0
    assert isinstance(df_f, nw.DataFrame)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_integer_inputs_and_sorted_output_parity(engine):
    df_pd = pd.DataFrame(
        {
            "unique_id": ["b", "b", "a", "a", "b", "a"],
            "cutoff": [2, 2, 2, 2, 1, 1],
            "ds": [3, 4, 3, 4, 2, 2],
            "y": [10, 12, 5, 7, 9, 4],
            "model": [11, 12, 6, 7, 8, 5],
        }
    )
    df = _to_engine(df_pd, engine)
    res = nw.from_native(ufl.mae(df, ["model"]))
    assert res["cutoff"].to_list() == [1, 1, 2, 2]
    assert res["unique_id"].to_list() == ["a", "b", "a", "b"]
    assert res.collect_schema()["model"].is_float()
