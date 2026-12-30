import inspect
import math
import warnings
from functools import partial

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.metrics import mean_tweedie_deviance

import utilsforecast.losses as ufl
from utilsforecast.data import generate_series
from utilsforecast.evaluation import evaluate

warnings.filterwarnings("ignore", message="Unknown section References")


def pd_vs_pl(pd_df, pl_df, models):
    """Compare pandas and polars results for narwhals-based loss functions."""
    pd.testing.assert_frame_equal(
        pd_df[models].reset_index(drop=True),
        pl_df[models].to_pandas().reset_index(drop=True),
    )


def _assert_null(value, engine):
    """A missing loss value: NaN on pandas, null on polars."""
    if engine == "polars":
        assert value is None
    else:
        assert np.isnan(value)


# @pytest.fixture(scope="module")
def setup_series(engine):
    models = ["model0", "model1"]
    series = generate_series(10, n_models=2, level=[80], engine=engine)
    return series, models


@pytest.fixture
def quantile_test_data():
    df = pd.DataFrame(
        {
            "unique_id": [0, 1, 2],
            "y": [1.0, 2.0, 3.0],
            "overestimation": [2.0, 3.0, 4.0],  # y + 1
            "underestimation": [0.0, 1.0, 2.0],  # y - 1
        }
    )
    df["unique_id"] = df["unique_id"].astype("category")
    df = pd.concat([df, df.assign(unique_id=2)]).reset_index(drop=True)

    ql_models_test = ["overestimation", "underestimation"]
    quantiles = np.array([0.1, 0.9])

    return df, ql_models_test, quantiles


@pytest.fixture
def quantile_models():
    return {
        0.1: {
            "model0": "model0-lo-80",
            "model1": "model1-lo-80",
        },
        0.9: {
            "model0": "model0-hi-80",
            "model1": "model1-hi-80",
        },
    }


@pytest.fixture
def multi_quantile_models():
    return {
        "model0": ["model0-lo-80", "model0-hi-80"],
        "model1": ["model1-lo-80", "model1-hi-80"],
    }


def manual_loop(df, models, loss_fn, seasonality=None, baseline=None):
    df = nw.from_native(df)
    results = []
    requires_train = "y_train" in inspect.signature(loss_fn).parameters
    for uid, uid_df in df.group_by("unique_id"):
        uid_res = {"unique_id": uid}
        y_true = uid_df["y"].to_numpy()
        kwargs = {}
        if requires_train:
            kwargs["y_train"] = y_true
        if seasonality is not None:
            kwargs["seasonality"] = seasonality
        if baseline is not None:
            kwargs["y_pred_baseline"] = uid_df[baseline].to_numpy()
        for model in models:
            y_pred = uid_df[model].to_numpy()
            uid_res[model] = loss_fn(y_true, y_pred, **kwargs)
        results.append(uid_res)
    return pd.DataFrame(results)


def mae_single(y_true, y_pred, **kwargs):
    return np.abs(y_true - y_pred).mean()


def mse_single(y_true, y_pred, **kwargs):
    return np.square(y_true - y_pred).mean()


def rmse_single(y_true, y_pred, **kwargs):
    return np.sqrt(np.square(y_true - y_pred).mean())


def bias_single(y_true, y_pred, **kwargs):
    return np.mean(y_pred - y_true)


def cfe_single(y_true, y_pred, **kwargs):
    return np.sum(y_pred - y_true)


def pis_single(y_true, y_pred, signed=False, **kwargs):
    res = np.cumsum(y_pred - y_true).sum()
    return res if signed else np.abs(res)


def spis_single(y_true, y_pred, signed=False, **kwargs):
    return pis_single(y_true, y_pred, signed=signed) / np.mean(y_true)


def mape_single(y_true, y_pred, **kwargs):
    return np.mean(np.abs(y_true - y_pred) / y_true)


def smape_single(y_true, y_pred, **kwargs):
    return np.mean(np.abs(y_true - y_pred) / (y_true + y_pred))


def mase_single(y_true, y_pred, y_train, seasonality, **kwargs):
    scale = np.abs(y_train[:-seasonality] - y_train[seasonality:]).mean()
    return np.abs(y_true - y_pred).mean() / scale


def rmae_single(y_true, y_pred, baseline, **kwargs):
    num = np.abs(y_true - y_pred).mean()
    den = np.abs(y_true - baseline).mean()
    return num / den


def msse_single(y_true, y_pred, seasonality, y_train, **kwargs):
    num = np.square(y_true - y_pred).mean()
    den = np.square(y_train[:-seasonality] - y_train[seasonality:]).mean()
    return num / den


def rmsse_single(y_true, y_pred, seasonality, y_train, **kwargs):
    num = np.square(y_true - y_pred).mean()
    den = np.square(y_train[:-seasonality] - y_train[seasonality:]).mean()
    return math.sqrt(num / den)


def nd_single(y_true, y_pred, **kwargs):
    return np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()


def coverage_single(y_true, y_pred_lo, y_pred_hi, **kwargs):
    return np.mean((y_true >= y_pred_lo) & (y_true <= y_pred_hi))


def winkler_score_single(y_true, y_pred_lo, y_pred_hi, level=80, **kwargs):
    alpha = (100 - level) / 100
    width = y_pred_hi - y_pred_lo
    penalty = np.where(
        y_true < y_pred_lo,
        (2 / alpha) * (y_pred_lo - y_true),
        np.where(y_true > y_pred_hi, (2 / alpha) * (y_true - y_pred_hi), 0.0),
    )
    return np.mean(width + penalty)


def tweedie_deviance_single(y_true, y_pred, power, **kwargs):
    if power == 0:
        return np.mean((y_true - y_pred) ** 2)
    elif power == 1:
        return np.mean(2 * (y_true * np.log(y_true / y_pred) - (y_true - y_pred)))
    elif power == 2:
        ratio = y_true / y_pred
        return np.mean(2 * (ratio - np.log(ratio) - 1))
    else:
        return np.mean(
            2
            * (
                (y_true ** (2 - power)) / ((1 - power) * (2 - power))
                + (y_pred ** (2 - power)) / (2 - power)
                - (y_true * (y_pred ** (1 - power))) / (1 - power)
            )
        )


def linex_single(y_true, y_pred, a=1.0, **kwargs):
    error = y_true - y_pred
    return np.mean(np.exp(a * error) - a * error - 1)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "utils_fn,single_fn",
    [
        (ufl.mae, mae_single),
        (ufl.mse, mse_single),
        (ufl.rmse, rmse_single),
        (ufl.bias, bias_single),
        (ufl.cfe, cfe_single),
        (ufl.pis, pis_single),
        (ufl.spis, spis_single),
        (
            partial(ufl.pis, signed=True),
            partial(pis_single, signed=True),
        ),
        (
            partial(ufl.spis, signed=True),
            partial(spis_single, signed=True),
        ),
        (ufl.mape, mape_single),
        (ufl.smape, smape_single),
        (ufl.mase, mase_single),
        (ufl.rmae, rmae_single),
        (ufl.msse, msse_single),
        (ufl.rmsse, rmsse_single),
        (ufl.nd, nd_single),
        (ufl.wape, nd_single),
        (ufl.coverage, coverage_single),
        (ufl.winkler_score, winkler_score_single),
        (ufl.linex, linex_single),
        (
            partial(ufl.linex, a=2.0),
            partial(linex_single, a=2.0),
        ),
        (
            partial(ufl.linex, a=-1.5),
            partial(linex_single, a=-1.5),
        ),
        (
            partial(ufl.tweedie_deviance, power=0),
            partial(tweedie_deviance_single, power=0),
        ),
        (
            partial(ufl.tweedie_deviance, power=1),
            partial(tweedie_deviance_single, power=1),
        ),
        (
            partial(ufl.tweedie_deviance, power=2),
            partial(tweedie_deviance_single, power=2),
        ),
    ],
)
def test_loss(engine, utils_fn, single_fn):
    series, models = setup_series(engine)
    seasonality = 7
    level = 80
    baseline = models[0]
    loss_params = inspect.signature(utils_fn).parameters
    kwargs = {}
    if "seasonality" in loss_params:
        kwargs["seasonality"] = seasonality
    if "train_df" in loss_params:
        kwargs["train_df"] = series
    if "baseline" in loss_params:
        kwargs["baseline"] = baseline
    if "level" in loss_params:
        kwargs["level"] = level
    if "a" in loss_params:
        # Get the default value or use 1.0
        kwargs["a"] = (
            loss_params["a"].default
            if loss_params["a"].default != inspect.Parameter.empty
            else 1.0
        )
    actual = utils_fn(series, models, **kwargs)

    df = nw.from_native(series)
    results = []
    for (uid,), uid_df in df.group_by("unique_id"):
        uid_res = {"unique_id": uid}
        y_true = uid_df["y"].to_numpy()
        for model in models:
            single_kwargs = {}
            if "level" in loss_params:
                single_kwargs["y_pred_lo"] = uid_df[f"{model}-lo-{level}"].to_numpy()
                single_kwargs["y_pred_hi"] = uid_df[f"{model}-hi-{level}"].to_numpy()
            y_pred = uid_df[model].to_numpy()
            uid_res[model] = single_fn(
                y_true,
                y_pred=y_pred,
                y_train=y_true,
                seasonality=seasonality,
                baseline=uid_df[baseline].to_numpy(),
                **single_kwargs,
            )
        results.append(uid_res)

    expected = nw.from_native(type(series)(results)).sort("unique_id")
    actual = nw.from_native(actual).sort("unique_id")
    np.testing.assert_allclose(actual[models], expected[models])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_wape_equals_nd(engine):
    """WAPE is an alias of ND; both must produce identical results."""
    series, models = setup_series(engine)
    wape_res = nw.from_native(ufl.wape(series, models)).sort("unique_id")
    nd_res = nw.from_native(ufl.nd(series, models)).sort("unique_id")
    np.testing.assert_allclose(wape_res[models], nd_res[models])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smape_handles_zero_and_missing_forecasts(engine):
    """SMAPE scores 0/0 rows as 0 and skips missing forecasts."""
    data = {
        "unique_id": ["partial"] * 4 + ["zero"] * 2 + ["missing"] * 2,
        "y": [10.0, 20.0, 30.0, 40.0, 0.0, 10.0, 10.0, 20.0],
        "model": [11.0, 18.0, 33.0, None, 0.0, 11.0, None, None],
    }
    if engine == "pandas":
        data["model"] = [
            float("nan") if value is None else value for value in data["model"]
        ]
        df = pd.DataFrame(data)
    else:
        import polars as pl

        df = pl.DataFrame(
            {
                **data,
                "model": pl.Series(data["model"], dtype=pl.Float64),
            }
        )

    result = nw.from_native(ufl.smape(df, ["model"]))
    values = dict(zip(result["unique_id"].to_list(), result["model"].to_list()))
    expected_partial = np.mean([1 / 21, 2 / 38, 3 / 63])

    np.testing.assert_allclose(values["partial"], expected_partial)
    np.testing.assert_allclose(values["zero"], 1 / 42)
    _assert_null(values["missing"], engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_linex_loss_numerical(engine):
    """Test linex loss with known numerical values."""
    a = 0.2

    # Create test data using narwhals-agnostic approach
    data = {
        "unique_id": [0, 0, 0],
        "y": [1.0, 2.0, 3.0],
        "model": [1.0, 2.5, 2.0],
    }

    if engine == "pandas":
        df = pd.DataFrame(data)
    else:
        import polars as pl

        df = pl.DataFrame(data)

    # Calculate expected value
    # errors: y - model = [0.0, -0.5, 1.0]
    # linex: exp(a*e) - a*e - 1
    errors = np.array([0.0, -0.5, 1.0])
    expected_values = np.exp(a * errors) - a * errors - 1
    expected_mean = expected_values.mean()

    # Calculate actual using narwhals
    result = ufl.linex(df, ["model"], a=a)
    actual_value = nw.from_native(result)["model"].item()

    # Assert
    np.testing.assert_allclose(actual_value, expected_mean, rtol=1e-10)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_spis(engine):
    """Test scaled PIS (sPIS)."""
    series, models = setup_series(engine)
    result = ufl.spis(df=series, train_df=series, models=models)

    # Check that result has correct shape
    assert result.shape[0] > 0
    df_nw = nw.from_native(result)

    # Check that all model columns exist
    for col in models:
        assert col in df_nw.columns
        # Check no nulls - narwhals series uses null_count()
        assert df_nw[col].null_count() == 0


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "column,value",
    [
        ("m", None),
        ("m", np.nan),
        ("m", np.inf),
        ("m", -np.inf),
        ("y", None),
        ("y", np.inf),
    ],
)
def test_pis_leaves_out_missing_periods_and_warns(engine, column, value):
    data = {
        "unique_id": ["a"] * 4 + ["b"] * 4,
        "ds": [1, 2, 3, 4] * 2,
        "y": [0.0] * 8,
        "gaps": [1.0] * 8,
        "full": [1.0] * 8,
    }
    if column == "y":
        data["y"][1] = value
        affected = "['gaps', 'full']"
    else:
        data["gaps"][1] = value
        data["gaps"][5] = value
        affected = "['gaps']"
    df = _frame(data, engine)
    train_df = _frame({"unique_id": ["a", "b"], "ds": [0, 0], "y": [2.0, 2.0]}, engine)
    models = ["gaps", "full"]
    for loss, scale in [(ufl.pis, 1.0), (partial(ufl.spis, train_df=train_df), 2.0)]:
        with pytest.warns(UserWarning, match="missing or infinite") as record:
            res = nw.from_native(loss(df, models))
        assert len(record) == 1
        assert affected in str(record[0].message)
        assert record[0].filename == __file__
        # periods 1, 3 and 4 accumulate 1, 2 and 3
        assert res["gaps"].to_list()[0] == 6.0 / scale
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            strict = nw.from_native(loss(df, models, skipna=False))
        assert strict.to_pandas()["gaps"].isna().iloc[0]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_pis_does_not_warn_without_partial_gaps(engine):
    # "m" has no forecasts for "b": its score is null, not understated
    df = _frame(
        {
            "unique_id": ["a", "a", "b", "b"],
            "ds": [1, 2] * 2,
            "y": [0.0] * 4,
            "m": [1.0, 1.0, None, None],
        },
        engine,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = nw.from_native(ufl.pis(df, ["m"]))
    assert res.to_pandas()["m"].isna().tolist() == [False, True]


def test_pis_warning_names_the_metric_and_points_at_the_caller():
    df = pd.DataFrame(
        {"unique_id": ["a"] * 3, "ds": [1, 2, 3], "y": [0.0, None, 0.0], "m": 1.0}
    )
    calls = {
        "pis": [
            lambda: ufl.pis(df, ["m"]),
            lambda: evaluate(df, [ufl.pis]),
            lambda: evaluate(df, [ufl.pis], agg_fn="mean"),
        ],
        "spis": [lambda: partial(ufl.spis, signed=True)(df, ["m"], train_df=df)],
    }
    for name, fns in calls.items():
        for fn in fns:
            with pytest.warns(UserWarning, match="missing or infinite") as record:
                fn()
            assert len(record) == 1
            assert str(record[0].message).startswith(
                f"`{name}`: missing or infinite target or forecast values"
            )
            assert record[0].filename == __file__


def test_pis_does_not_warn_on_lazy_frames():
    df = pl.LazyFrame(
        {"unique_id": ["a"] * 3, "ds": [1, 2, 3], "y": [0.0] * 3, "m": [1.0, None, 1.0]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = ufl.pis(df, ["m"])
    assert res.collect()["m"].to_list() == [3.0]


def quantile_loss_single(y_true, y_pred, q, **kwargs):
    delta_y = y_true - y_pred
    return np.maximum(q * delta_y, (q - 1) * delta_y).mean()


def scaled_quantile_loss_single(y_true, y_pred, q, y_train, seasonality, **kwargs):
    qloss = quantile_loss_single(y_true, y_pred, q)
    scale = mae_single(y_train[seasonality:], y_train[:-seasonality])
    return qloss / scale


def calibration_single(y_true, y_pred, **kwargs):
    return np.mean(y_true < y_pred)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("q", [0.1, 0.9])
@pytest.mark.parametrize(
    "utils_fn,single_fn",
    [
        (ufl.quantile_loss, quantile_loss_single),
        (ufl.scaled_quantile_loss, scaled_quantile_loss_single),
        (ufl.calibration, calibration_single),
    ],
)
def test_single_quantile_losses(engine, utils_fn, single_fn, q):
    series, models = setup_series(engine)
    q_models = {
        0.1: {
            "model0": "model0-lo-80",
            "model1": "model1-lo-80",
        },
        0.9: {
            "model0": "model0-hi-80",
            "model1": "model1-hi-80",
        },
    }
    seasonality = 7
    loss_params = inspect.signature(utils_fn).parameters
    kwargs = {}
    if "seasonality" in loss_params:
        kwargs["seasonality"] = seasonality
    if "train_df" in loss_params:
        kwargs["train_df"] = series
    if "q" in loss_params:
        kwargs["q"] = q
    actual = utils_fn(series, q_models[q], **kwargs)

    df = nw.from_native(series)
    results = []
    for (uid,), uid_df in df.group_by("unique_id"):
        uid_res = {"unique_id": uid}
        y_true = uid_df["y"].to_numpy()
        for model, pred_col in q_models[q].items():
            y_pred = uid_df[pred_col].to_numpy()
            uid_res[model] = single_fn(
                y_true,
                y_pred,
                y_train=y_true,
                seasonality=seasonality,
                q=q,
            )
        results.append(uid_res)

    expected = nw.from_native(type(series)(results)).sort("unique_id")
    actual = nw.from_native(actual).sort("unique_id")
    np.testing.assert_allclose(actual[models], expected[models])


class TestQuantileLoss:
    def test_quantile_loss_basic(self, quantile_test_data):
        df, ql_models_test, quantiles = quantile_test_data

        for q in quantiles:
            ql_df = ufl.quantile_loss(
                df, models=dict(zip(ql_models_test, ql_models_test)), q=q
            )
            # For overestimation, delta_y = y - y_hat = -1 so ql = max(-q, -(q-1))
            expected_over = max(-q, -(q - 1))
            assert all(expected_over == ql for ql in ql_df["overestimation"])
            # For underestimation, delta_y = y - y_hat = 1, so ql = max(q, q-1)
            expected_under = max(q, q - 1)
            assert all(expected_under == ql for ql in ql_df["underestimation"])

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    @pytest.mark.parametrize("q", [0.1, 0.9])
    def test_quantile_loss_engines(self, engine, q, quantile_models):
        series, models = setup_series(engine)
        result = ufl.quantile_loss(series, quantile_models[q], q=q)
        assert result.shape[0] > 0  # Has results
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    @pytest.mark.parametrize("q", [0.1, 0.9])
    def test_scaled_quantile_loss_engines(self, engine, q, quantile_models):
        series, models = setup_series(engine)
        result = ufl.scaled_quantile_loss(
            series, quantile_models[q], seasonality=1, train_df=series, q=q
        )
        assert result.shape[0] > 0  # Has results
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns


class TestMultiQuantileLoss:
    def test_multi_quantile_loss_calculation(
        self, multi_quantile_models, quantile_models
    ):
        series, models = setup_series("pandas")
        quantiles = np.array([0.1, 0.9])

        expected = (
            pd.concat(
                [
                    ufl.quantile_loss(series, models=quantile_models[q], q=q)
                    for q in quantiles
                ]
            )
            .groupby("unique_id", observed=True, as_index=False)
            .mean()
        )

        actual = ufl.mqloss(series, models=multi_quantile_models, quantiles=quantiles)
        pd.testing.assert_frame_equal(actual, expected)

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_multi_quantile_loss_engines(self, engine, multi_quantile_models):
        series, models = setup_series(engine)
        quantiles = np.array([0.1, 0.9])

        result = ufl.mqloss(series, multi_quantile_models, quantiles=quantiles)
        assert result.shape[0] > 0
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_multi_quantile_loss_output_shape(self, engine, multi_quantile_models):
        series, models = setup_series(engine)
        quantiles = np.array([0.1, 0.9])

        df_nw = nw.from_native(series)
        df_test = df_nw.with_columns(nw.col("unique_id").cast(nw.String))

        mql_df = ufl.mqloss(
            df_test.to_native(), multi_quantile_models, quantiles=quantiles
        )

        # Check shape
        expected_shape = (df_nw["unique_id"].n_unique(), 1 + len(models))
        assert mql_df.shape == expected_shape

        # Check for null values
        mql_nw = nw.from_native(mql_df)
        for col in models:
            assert mql_nw[col].null_count() == 0

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_scaled_multi_quantile_loss_engines(self, engine, multi_quantile_models):
        series, models = setup_series(engine)
        quantiles = np.array([0.1, 0.9])

        result = ufl.scaled_mqloss(
            series,
            multi_quantile_models,
            quantiles=quantiles,
            seasonality=1,
            train_df=series,
        )
        assert result.shape[0] > 0
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns


class TestProbabilisticMetrics:
    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_coverage(self, engine):
        series, models = setup_series(engine)
        result = ufl.coverage(series, models, 80)
        assert result.shape[0] > 0
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_calibration(self, engine, quantile_models):
        series, models = setup_series(engine)
        result = ufl.calibration(series, quantile_models[0.1])
        assert result.shape[0] > 0
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_scaled_crps(self, engine, multi_quantile_models):
        series, models = setup_series(engine)
        quantiles = np.array([0.1, 0.9])

        result = ufl.scaled_crps(series, multi_quantile_models, quantiles)
        assert result.shape[0] > 0
        df_nw = nw.from_native(result)
        for col in models:
            assert col in df_nw.columns

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    def test_scaled_crps_negative_target(self, engine):
        # the normalizer is sum(|y|), so negative targets must not flip the sign
        y = np.array([-2.0, 1.5, -1.0, 3.0, -0.5, -2.5])
        quantiles = np.array([0.1, 0.5, 0.9])
        y_hat = np.column_stack([y - 1.0, y + 0.3, y + 1.2])
        cols = ["model-q10", "model-q50", "model-q90"]
        df = pd.DataFrame({"unique_id": 0, "ds": np.arange(y.size), "y": y})
        df[cols] = y_hat
        if engine == "polars":
            import polars as pl

            df = pl.from_pandas(df)
        error = y[:, None] - y_hat
        ql = np.maximum(quantiles * error, (quantiles - 1) * error).mean(axis=1)
        expected = 2 * ql.sum() / np.abs(y).sum()

        result = ufl.scaled_crps(df, {"model": cols}, quantiles)
        np.testing.assert_allclose(nw.from_native(result)["model"].to_numpy(), expected)


class TestTweedieDeviance:
    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    @pytest.mark.parametrize("power", [0, 1, 1.5, 2, 3])
    def test_non_zero_handling(self, engine, power):
        series, models = setup_series(engine)
        # Test Tweedie deviance
        td = ufl.tweedie_deviance(series, models, target_col="y", power=power)
        td_nw = nw.from_native(td)

        # Test for NaNs and infinites
        for col in models:
            assert td_nw[col].null_count() == 0, (
                f"NaNs found in {engine} DataFrame for power {power}"
            )

    @pytest.mark.parametrize("engine", ["pandas", "polars"])
    @pytest.mark.parametrize("power", [0, 1, 1.5])
    def test_zero_handling(self, engine, power):
        series, models = setup_series(engine)
        # Test zero handling (skip power >=2 since it requires all y > 0)
        # Set first unique_id's y values to 0 using narwhals
        series_nw = nw.from_native(series)
        first_id = series_nw["unique_id"].head(1).item()
        series_nw = series_nw.with_columns(
            nw.when(nw.col("unique_id") == first_id)
            .then(0.0)
            .otherwise(nw.col("y"))
            .alias("y")
        )
        series = series_nw.to_native()

        # Test Tweedie deviance
        td = ufl.tweedie_deviance(series, models, target_col="y", power=power)
        td_nw = nw.from_native(td)

        # Test for NaNs
        for col in models:
            assert td_nw[col].null_count() == 0, (
                f"NaNs found in {engine} DataFrame for power {power}"
            )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_scaled_metric_with_cutoffs_respects_id_col(engine):
    # Cross-validation output carries a `cutoff` column. The scaled metrics
    # must honour a non-default `id_col` there, and give the same numbers as
    # they do for the default one.
    def frames(id_col):
        df = pd.DataFrame(
            {
                id_col: ["a", "a", "b", "b"],
                "ds": pd.to_datetime(["2024-01-03", "2024-01-04"] * 2),
                "cutoff": pd.to_datetime(["2024-01-02"] * 4),
                "y": [10.0, 11.0, 20.0, 21.0],
                "model": [10.5, 11.5, 20.5, 21.5],
            }
        )
        train_df = pd.DataFrame(
            {
                id_col: ["a", "a", "b", "b"],
                "ds": pd.to_datetime(["2024-01-01", "2024-01-02"] * 2),
                "y": [8.0, 9.0, 18.0, 19.0],
            }
        )
        if engine == "polars":
            import polars as pl

            df = pl.from_pandas(df)
            train_df = pl.from_pandas(train_df)
        return df, train_df

    default_df, default_train = frames("unique_id")
    renamed_df, renamed_train = frames("item_id")

    expected = ufl.mase(
        default_df, models=["model"], seasonality=1, train_df=default_train
    )
    actual = ufl.mase(
        renamed_df,
        models=["model"],
        seasonality=1,
        train_df=renamed_train,
        id_col="item_id",
    )

    np.testing.assert_allclose(actual["model"].to_numpy(), expected["model"].to_numpy())


@pytest.mark.parametrize(
    "engine, dtype",
    [
        ("pandas", "float16"),
        ("pandas", "halffloat[pyarrow]"),
        pytest.param(
            "polars",
            "Float16",
            marks=pytest.mark.skipif(
                not hasattr(pl, "Float16"), reason="needs polars>=1.36"
            ),
        ),
    ],
)
def test_float16_inputs_are_widened(engine, dtype):
    # 400**2 overflows float16 (max 65504); the inf row was skipped (#391).
    df = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "ds": [1, 2],
            "y": [0, 400],
            "bad": [0, 0],
            "near": [1, 399],
        }
    )
    cols = ["y", "bad", "near"]
    if engine == "polars":
        df = pl.from_pandas(df).cast({c: pl.Float16 for c in cols})
    else:
        df = df.astype({c: dtype for c in cols})
    models = ["bad", "near"]
    res = nw.from_native(ufl.mse(df, models, skipna=False))
    assert res.row(0)[1:] == pytest.approx((80000, 1))
    # train_df goes through the seasonal scale: (400 - 0) ** 2
    res = nw.from_native(ufl.msse(df, models, seasonality=1, train_df=df))
    assert res.row(0)[1:] == pytest.approx((0.5, 1 / 160000))


TWEEDIE_POWERS = [0.0, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]


def tweedie_sample():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.5, 10, size=40)
    pred = rng.uniform(0.5, 10, size=40)
    return y, pred


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("power", TWEEDIE_POWERS)
def test_tweedie_deviance_powers(engine, power):
    y, pred = tweedie_sample()
    data = {"unique_id": ["id0"] * y.size, "y": y, "model": pred, "perfect": y}
    if engine == "pandas":
        df = pd.DataFrame(data)
    else:
        import polars as pl

        df = pl.DataFrame(data)
    res = ufl.tweedie_deviance(df, ["model", "perfect"], power=power)
    res = res if engine == "pandas" else res.to_pandas()
    expected = tweedie_deviance_single(y, pred, power=power)
    np.testing.assert_allclose(res["model"].iloc[0], expected)
    # a deviance vanishes for a perfect forecast
    np.testing.assert_allclose(res["perfect"].iloc[0], 0.0, atol=1e-12)


def _tweedie_frame(y, pred, engine):
    return _frame({"unique_id": ["id0"] * len(y), "y": y, "model": pred}, engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_tweedie_deviance_power_zero_allows_any_value(engine):
    # power=0 is the squared error, so non-positive targets and predictions are valid
    y, pred = np.array([1.0, -2.0, 0.5]), np.array([0.5, -1.0, 0.0])
    res = ufl.tweedie_deviance(_tweedie_frame(y, pred, engine), ["model"], power=0)
    res = res if engine == "pandas" else res.to_pandas()
    np.testing.assert_allclose(res["model"].iloc[0], np.mean((y - pred) ** 2))


# each row sits just outside the domain of its power: (power, y, pred, error)
TWEEDIE_OUT_OF_DOMAIN = [
    (0.5, [1.0], [1.0], "must be 0 or >= 1"),
    (-1, [1.0], [1.0], "must be 0 or >= 1"),
    (1, [1.0, -2.0], [1.0, 1.0], "non-negative"),
    (1.5, [1.0, -2.0], [1.0, 1.0], "non-negative"),
    (2, [1.0, 0.0], [1.0, 1.0], "target values to be strictly positive"),
    (3, [1.0, 0.0], [1.0, 1.0], "target values to be strictly positive"),
    (1, [1.0, 1.0], [1.0, 0.0], "predictions must be strictly positive"),
    (1.5, [1.0, 1.0], [1.0, 0.0], "predictions must be strictly positive"),
    (2, [1.0, 1.0], [1.0, 0.0], "predictions must be strictly positive"),
    (3, [1.0, 1.0], [1.0, 0.0], "predictions must be strictly positive"),
]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("power, y, pred, match", TWEEDIE_OUT_OF_DOMAIN)
def test_tweedie_deviance_rejects_out_of_domain(engine, power, y, pred, match):
    with pytest.raises(ValueError, match=match):
        ufl.tweedie_deviance(_tweedie_frame(y, pred, engine), ["model"], power=power)


def test_tweedie_deviance_lazy_input_is_not_validated():
    # the domain checks need the data, so lazy frames are not checked (current contract)
    df = _tweedie_frame([1.0, -2.0, 0.5], [0.5, -1.0, 2.0], "polars").lazy()
    res = ufl.tweedie_deviance(df, ["model"], power=1.5)
    assert res.collect().height == 1


@pytest.mark.parametrize("power", TWEEDIE_POWERS)
def test_tweedie_deviance_vs_sklearn(power):
    y, pred = tweedie_sample()
    if power == 0:
        # any target and prediction is in the domain of the squared error
        y = np.concatenate([y, [-3.0, 0.0, 2.0]])
        pred = np.concatenate([pred, [-1.0, -2.0, 0.0]])
    elif power < 2:
        # y == 0 is in the domain for these powers
        y = np.concatenate([y, [0.0, 0.0]])
        pred = np.concatenate([pred, [1.0, 2.0]])
    df = pd.DataFrame({"unique_id": "id0", "y": y, "model": pred})
    np.testing.assert_allclose(
        ufl.tweedie_deviance(df, ["model"], power=power)["model"].iloc[0],
        mean_tweedie_deviance(y, pred, power=power),
    )


def _frame(data, engine):
    """None is null on both engines, np.nan stays NaN on polars."""
    import polars as pl

    return pl.DataFrame(data) if engine == "polars" else pd.DataFrame(data)


# fmt: off
NULL, A3, A4 = None, {"unique_id": ["a"] * 3}, {"unique_id": ["a"] * 4}
CFE = {"unique_id": ["a", "a", "b"], "y": [1.0, 2.0, 3.0], "m": [None, None, 4.0]}
BOUNDS = {**A4, "y": [1.0, np.nan, 3.0, 1.0], "m-lo-80": [0.0, 0.0, 0.0, np.nan], "m-hi-80": [2.0] * 4}
SPIS = {"unique_id": ["a", "a", "b", "b"], "ds": [4, 5, 4, 5], "y": [1.0, 2.0, 3.0, 4.0], "m": [None, None, 2.0, 2.0]}
SPIS_TRAIN = {"unique_id": ["a"] * 4 + ["b"] * 4, "ds": list(range(4)) * 2, "y": [1.0, 2.0, 4.0, 7.0] * 2}
# a: one unit per period and no demand, stored for 3, 2 and 1 periods
# b: one unit too many, sold in the next period
# c: perfect forecast
PIS_ORDER = {"unique_id": ["a"] * 3 + ["b"] * 3 + ["c"] * 3, "ds": [3, 1, 2, 1, 2, 3, 1, 2, 3],
             "y": [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0], "m": [1.0] * 9}
PIS_ORDER_TRAIN = {"unique_id": ["a", "b", "c"], "ds": [0] * 3, "y": [2.0, 4.0, 5.0]}
# over-forecasting leaves stock (positive), under-forecasting is a stock-out (negative)
SIGNED = {"unique_id": ["over"] * 3 + ["under"] * 3, "ds": [1, 2, 3] * 2, "y": [1.0] * 6, "m": [2.0] * 3 + [0.0] * 3}
SIGNED_TRAIN = {"unique_id": ["over", "under"], "ds": [0, 0], "y": [2.0, 4.0]}
# case -> (loss, input, models, kwargs, expected): one value per output row, NULL
# being null on polars and NaN on pandas, or an (exception, match) pair
LOSS_CASES = {
    # min-count 1: a group with no valid rows is null, not 0.0
    "cfe_all_missing": ("cfe", CFE, ["m"], {}, [NULL, 1.0]),
    "pis_all_missing": ("pis", {**CFE, "ds": [1, 2, 1]}, ["m"], {}, [NULL, 1.0]),
    "pis_time_order": ("pis", PIS_ORDER, ["m"], {}, [6.0, 1.0, 0.0]),
    "spis_time_order": ("spis", PIS_ORDER, ["m"], {"train_df": PIS_ORDER_TRAIN}, [3.0, 0.25, 0.0]),
    # the running sum restarts at each cutoff
    "pis_cutoff": ("pis", {**A4, "cutoff": [0, 0, 1, 1], "ds": [1, 2, 2, 3], "y": [0.0] * 4, "m": [1.0, 1.0, 2.0, 2.0]},
                   ["m"], {}, [3.0, 6.0]),
    # in time order the running sums are 1, 3, 6
    "pis_time_col": ("pis", {**A3, "t": [3, 1, 2], "y": [0.0] * 3, "m": [3.0, 1.0, 2.0]}, ["m"], {"time_col": "t"}, [10.0]),
    "pis_signed": ("pis", SIGNED, ["m"], {"signed": True}, [6.0, -6.0]),
    "spis_signed": ("spis", SIGNED, ["m"], {"train_df": SIGNED_TRAIN, "signed": True}, [3.0, -1.5]),
    "pis_signed_not_bool": ("pis", SIGNED, ["m"], {"signed": 1}, (TypeError, "signed must be a bool")),
    "spis_signed_not_bool": ("spis", SIGNED, ["m"], {"train_df": SIGNED_TRAIN, "signed": 1},
                             (TypeError, "signed must be a bool")),
    # b: |-1 + (-1 - 2)| / mean(1, 2, 4, 7)
    "spis_all_missing": ("spis", SPIS, ["m"], {"train_df": SPIS_TRAIN}, [NULL, 4 / 3.5]),
    # #342: a zero target is a missing row on both engines, then skipped
    "mape_zero_target": ("mape", {**A3, "y": [0.0, 2.0, 4.0], "m": [1.0] * 3}, ["m"], {}, [(1 / 2 + 3 / 4) / 2]),
    # sum|y| skips the row where the model is missing: 1 / (1 + 1)
    **{f"{name}_denominator": (name, {**A3, "y": [1.0, 1.0, 2.0], "m": [2.0, 1.0, None]}, ["m"], {}, [0.5])
       for name in ("nd", "wape")},
    # #333: a missing y or bound is not a miss. Rows 1 and 3 excluded: [in, out]
    "coverage_missing": ("coverage", BOUNDS, ["m"], {"level": 80}, [0.5]),
    # widths 2 and 2 + (2 / 0.2) * (3 - 2)
    "winkler_missing": ("winkler_score", BOUNDS, ["m"], {"level": 80}, [7.0]),
    # crossed bounds (lo > hi): y=19.5 lies both below lo=20 and above hi=10,
    # so both penalties apply: (10 - 20) + 10*(20 - 19.5) + 10*(19.5 - 10) = 90.0
    "winkler_crossed": (
        "winkler_score",
        {
            "unique_id": ["a", "b", "c", "d"],
            "y": [19.5, 11.0, 5.0, 15.0],
            "m-lo-80": [20.0, 12.0, 12.0, 12.0],
            "m-hi-80": [10.0, 10.0, 10.0, 10.0],
        },
        ["m"],
        {"level": 80},
        [90.0, 18.0, 68.0, 48.0],
    ),
    **{
        f"winkler_level_{level}": (
            "winkler_score",
            BOUNDS,
            ["m"],
            {"level": level},
            (ValueError, f"0 < level < 100, but got {level}"),
        )
        for level in (0, 100, math.nan)
    },
    # only row 1 (y missing) is excluded: [1 <= 2, 3 <= 2, 1 <= 2]
    "calibration_missing": ("calibration", BOUNDS, {"m": "m-hi-80"}, {}, [2 / 3]),
    # q=0.1 over its one valid row: 0.9; q=0.9 over both rows: (0.9 + 0) / 2
    "mqloss_per_quantile_mean": ("mqloss", {"unique_id": ["a", "a"], "y": [1.0, 1.0], "lo": [2.0, np.nan], "hi": [0.0, 1.0]},
                                 {"m": ["lo", "hi"]}, {"quantiles": [0.1, 0.9]}, [(0.9 + 0.45) / 2]),
    # rows 1 (q90 missing) and 2 (y missing) are excluded from both sums.
    # row 0: q10 loss 0.1 * 1, q90 loss 0.1 * 1 -> mean 0.1
    # row 3: q10 loss 0.9 * 1, q90 loss 0.1 * 1 -> mean 0.5
    "scaled_crps_missing": ("scaled_crps", {**A4, "y": [1.0, 2.0, np.nan, 4.0], "q10": [0.0, 1.0, 1.0, 5.0], "q90": [2.0, np.nan, 3.0, 5.0]},
                            {"m": ["q10", "q90"]}, {"quantiles": [0.1, 0.9]}, [2 * (0.1 + 0.5) / (1.0 + 4.0)]),
    # #348: polars keeps NaN as a value; the check must still see it
    "rmae_nan_baseline": ("rmae", {"unique_id": ["a", "a"], "y": [1.0, 2.0], "m": [1.0, 2.0], "b": [1.0, np.nan]},
                          ["m"], {"baseline": "b"}, (ValueError, "contains NaNs")),
    **{f"{name}_quantiles_mismatch": (name, {**A3, "y": [1.0] * 3, "m": [1.0] * 3}, {"m1": ["m"] * 3},
                                      {"quantiles": np.array([0.1, 0.9])}, (ValueError, "Got 2 quantiles, but model 'm1' has 3"))
       for name in ("scaled_crps", "mqloss")},
}
# fmt: on


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("case", LOSS_CASES)
def test_loss_cases(case, engine):
    name, data, models, kwargs, expected = LOSS_CASES[case]
    df = _frame(data, engine)
    kwargs = {k: _frame(v, engine) if k == "train_df" else v for k, v in kwargs.items()}
    loss = getattr(ufl, name)
    if isinstance(expected, tuple):
        with pytest.raises(expected[0], match=expected[1]):
            loss(df, models, **kwargs)
        return
    res = nw.from_native(loss(df, models, **kwargs))
    keys = [c for c in ("cutoff", "unique_id") if c in data]
    assert res[keys].rows() == nw.from_native(df)[keys].unique().sort(keys).rows()
    for value, exp in zip(res["m"].to_list(), expected, strict=True):
        if exp is NULL:
            _assert_null(value, engine)
        else:
            np.testing.assert_allclose(value, exp)


def test_compat_private_imports():
    from utilsforecast.losses import _get_group_cols, _zero_to_nan  # noqa: F401


@pytest.mark.parametrize("engine", ["pandas", "polars", "polars_lazy"])
@pytest.mark.parametrize("level", [20, 50, 80, 95])
def test_winkler_score_matches_mqloss_including_crossed_bounds(engine, level):
    # Gneiting & Raftery (2007) eq. 43: S_alpha(lo, hi; y) = (4 / alpha) * MQL([alpha/2, 1-alpha/2])
    # holds for all real (y, lo, hi), including crossed intervals (lo > hi) and negative values.
    alpha = (100 - level) / 100
    data = {
        "unique_id": ["normal", "normal", "crossed", "crossed", "crossed", "neg"],
        "y": [10.0, 15.0, 5.0, 19.5, 25.0, -15.0],
        f"m-lo-{level}": [8.0, 12.0, 20.0, 20.0, 20.0, -10.0],
        f"m-hi-{level}": [12.0, 14.0, 10.0, 10.0, 10.0, -20.0],
    }
    if engine == "polars_lazy":
        import polars as pl

        df = pl.DataFrame(data).lazy()
    else:
        df = _frame(data, engine)

    winkler = ufl.winkler_score(df, ["m"], level=level)
    mql = ufl.mqloss(
        df,
        {"m": [f"m-lo-{level}", f"m-hi-{level}"]},
        quantiles=np.array([alpha / 2, 1 - alpha / 2]),
    )
    if engine == "polars_lazy":
        winkler = winkler.collect()
        mql = mql.collect()

    w_vals = nw.from_native(winkler)["m"].to_numpy()
    expected = (4 / alpha) * nw.from_native(mql)["m"].to_numpy()
    assert (w_vals >= 0).all()
    np.testing.assert_allclose(w_vals, expected)
