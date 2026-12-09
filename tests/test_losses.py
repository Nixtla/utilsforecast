import inspect
import math
import warnings
from functools import partial

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest

import utilsforecast.losses as ufl
from utilsforecast.data import generate_series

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


def pis_single(y_true, y_pred, **kwargs):
    return np.sum(np.abs(y_pred - y_true))


def spis_single(y_true, y_pred, **kwargs):
    return np.sum(np.abs(y_pred - y_true)) / np.mean(y_true)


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
    """SMAPE skips 0/0 rows and missing forecasts."""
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
    np.testing.assert_allclose(values["zero"], 1 / 21)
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


@pytest.mark.parametrize("power", TWEEDIE_POWERS)
def test_tweedie_deviance_vs_sklearn(power):
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    y, pred = tweedie_sample()
    if power <= 1:
        # y == 0 is in the domain for these powers
        y = np.concatenate([y, [0.0, 0.0]])
        pred = np.concatenate([pred, [1.0, 2.0]])
    df = pd.DataFrame({"unique_id": "id0", "y": y, "model": pred})
    np.testing.assert_allclose(
        ufl.tweedie_deviance(df, ["model"], power=power)["model"].iloc[0],
        sklearn_metrics.mean_tweedie_deviance(y, pred, power=power),
    )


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
    df = pd.DataFrame(rows)
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    return df


def volatility_to_pandas(res, engine):
    return res if engine == "pandas" else res.to_pandas()


def revised(res, engine, model="model"):
    """Scores of the revisions, after checking each serie's first cutoff is empty."""
    res = volatility_to_pandas(res, engine)
    first = res.groupby("unique_id")["cutoff"].transform("min") == res["cutoff"]
    assert res.loc[first, model].isna().all()
    return res.loc[~first, model]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_is_zero_for_stable_forecasts(engine):
    # a rolling forecast that never revises a date, and a constant one
    pattern = np.arange(1, 11, dtype=float)
    rolling = [pattern[t : t + 5] for t in range(5)]
    constant = [np.ones(5)] * 5
    for forecasts in [rolling, constant]:
        df = volatility_df(engine, forecasts, h=5)
        ev = ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
        fpc = ufl.forecast_percentage_change(df, ["model"])
        assert (revised(ev, engine) == 0.0).all()
        assert (revised(fpc, engine) == 0.0).all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_forecast_percentage_change_hand_computed(engine):
    # one revised date, from 10 to 20 -> 200 * 10 / 30
    df = volatility_df(engine, [[10.0, 10.0], [20.0, 20.0]], h=2)
    res = ufl.forecast_percentage_change(df, ["model"])
    assert revised(res, engine).item() == pytest.approx(200 / 3)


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
    res = ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    assert revised(res, engine).item() == pytest.approx(expected / y)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_is_null_when_scale_is_zero(engine):
    # all-zero y with a real revision has no scale to divide by
    zero = volatility_df("pandas", [[10.0, 10.0], [20.0, 20.0]], h=2, y=0.0)
    live = volatility_df("pandas", [[10.0, 10.0], [20.0, 20.0]], h=2, y=10.0)
    df = pd.concat([zero, live.assign(unique_id="id1")], ignore_index=True)
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    res = ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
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
    res = ufl.excess_volatility(df, {"model": ["q10", "q50", "q90"]}, quantiles)
    # allow rounding error where EV is exactly zero
    assert (revised(res, "pandas") >= -1e-12).all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_pairs_dates_across_step_sizes(engine):
    # with step_size=2 and h=3 only the last date of a window is revised
    df = volatility_df(engine, [[1.0, 1.0, 10.0], [20.0, 1.0, 1.0]], h=3, step_size=2)
    res = ufl.forecast_percentage_change(df, ["model"])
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
    pd_ev = ufl.excess_volatility(df, models, quantiles)
    pd_fpc = ufl.forecast_percentage_change(df, ["model0"])
    if engine == "polars":
        import polars as pl

        pl_df = pl.from_pandas(df)
        pd_vs_pl(pd_ev, ufl.excess_volatility(pl_df, models, quantiles), ["model0"])
        pd_vs_pl(pd_fpc, ufl.forecast_percentage_change(pl_df, ["model0"]), ["model0"])
    assert pd_ev.shape[0] == pd_fpc.shape[0] == 9
    revised(pd_ev, "pandas", "model0")
    revised(pd_fpc, "pandas", "model0")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_scores_each_cutoff(engine):
    # c1 -> c2 revises d2 from 10 to 20, c2 -> c3 leaves d3 at 10
    forecasts = [[10.0, 10.0], [20.0, 10.0], [10.0, 10.0]]
    df = volatility_df(engine, forecasts, h=2, y=10.0)
    res = ufl.forecast_percentage_change(df, ["model"])
    mae = volatility_to_pandas(ufl.mae(df, ["model"]), engine)
    res = volatility_to_pandas(res, engine)
    # same layout as the per-cutoff metrics
    assert res.columns.tolist() == mae.columns.tolist()
    assert res["cutoff"].tolist() == mae["cutoff"].tolist() == [0, 1, 2]
    np.testing.assert_allclose(res["model"], [np.nan, 200 / 3, 0.0])
    ev = ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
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
    df = pd_df
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(pd_df)
    res = ufl.excess_volatility(df, {"model": ["q50"]}, quantiles=np.array([0.5]))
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
        import polars as pl

        df = pl.from_pandas(df, nan_to_null=missing == "polars-null")
    ev = ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    fpc = ufl.forecast_percentage_change(df, ["model"])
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
    df = df[df["cutoff"] != 2]
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    with pytest.warns(UserWarning, match=r"not evenly spaced for 1 series .*'id0'"):
        fpc = ufl.forecast_percentage_change(df, ["model"])
    with pytest.warns(UserWarning, match="not evenly spaced"):
        ev = ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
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
    df = pd.concat([full, gap], ignore_index=True)
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    with pytest.warns(UserWarning, match=r"not evenly spaced for 1 series .*'id1'"):
        ufl.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("n_series", [1, 2])
def test_volatility_warns_when_all_series_miss_a_cutoff(engine, n_series):
    # 4 windows minus cutoff 2: steps are 1, 2, 1 for every serie
    full = volatility_df("pandas", [[10.0, 10.0]] * 4, h=2, y=10.0)
    full = full[full["cutoff"] != 2]
    df = pd.concat(
        [full.assign(unique_id=f"id{i}") for i in range(n_series)], ignore_index=True
    )
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    with pytest.warns(UserWarning, match=rf"not evenly spaced for {n_series} series"):
        ufl.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_dropped_row_does_not_warn_for_every_series(engine):
    # step_size 2, h 4: dropping one row shrinks a single window, not the spacing
    full = volatility_df("pandas", [[10.0] * 4] * 4, h=4, step_size=2, y=10.0)
    df = pd.concat(
        [full.assign(unique_id=f"id{i}") for i in range(3)], ignore_index=True
    )
    df = df[~((df["unique_id"] == "id0") & (df["cutoff"] == 2) & (df["ds"] == 3))]
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ufl.forecast_percentage_change(df, ["model"])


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
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ufl.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_volatility_series_with_fewer_cutoffs(engine):
    # id1 only has the last two cutoffs of id0, and neither changes the other
    # revisions: d2 10 -> 20 at cutoff 1, d3 10 -> 10 at 2, d4 30 -> 15 at 3
    forecasts = [[10.0, 10.0], [20.0, 10.0], [10.0, 30.0], [15.0, 10.0]]
    full = volatility_df("pandas", forecasts, h=2, y=10.0)
    short = full[full["cutoff"] >= 2].assign(unique_id="id1")
    df = pd.concat([full, short], ignore_index=True)
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    # starting later is not a gap, so there is nothing to warn about
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fpc = ufl.forecast_percentage_change(df, ["model"])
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
        ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
    with pytest.raises(ValueError, match=match):
        ufl.forecast_percentage_change(df, ["model"])


def test_volatility_requires_cutoff_column():
    df = volatility_df("pandas", [[1.0, 2.0], [3.0, 4.0]], h=2).drop(columns="cutoff")
    with pytest.raises(ValueError, match="cutoff"):
        ufl.forecast_percentage_change(df, ["model"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_fpc_zero_division_default_null(engine):
    # cutoff 1 revises d2 from 0 to 0 (0/0) and d3 from 0 to 10 (200)
    df = volatility_df(engine, [[5.0, 0.0, 0.0], [0.0, 10.0, 0.0]], h=3)
    default = revised(ufl.forecast_percentage_change(df, ["model"]), engine)
    assert default.item() == pytest.approx(200.0)
    filled = ufl.forecast_percentage_change(df, ["model"], zero_division=0.0)
    assert revised(filled, engine).item() == pytest.approx(100.0)
    strict = ufl.forecast_percentage_change(df, ["model"], skipna=False)
    assert revised(strict, engine).isna().all()


def test_volatility_warning_points_at_caller():
    from utilsforecast.evaluation import evaluate

    df = volatility_df("pandas", [[10.0, 10.0]] * 4, h=2, y=10.0)
    df = df[df["cutoff"] != 2]
    df = df.assign(**{"model-lo-80": df["model"], "model-hi-80": df["model"]})
    with pytest.warns(UserWarning, match="not evenly spaced") as record:
        ufl.forecast_percentage_change(df, ["model"])
        ufl.excess_volatility(df, {"model": ["model"]}, quantiles=np.array([0.5]))
        evaluate(df, [ufl.forecast_percentage_change])
        evaluate(df, [ufl.excess_volatility], level=[80])
    uneven = [w for w in record if "not evenly spaced" in str(w.message)]
    assert len(uneven) == 4
    assert {w.filename for w in uneven} == {__file__}


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_smape_zero_division(engine):
    # 0/0 is a missing row by default; zero_division sets its value
    df = pd.DataFrame({"unique_id": ["a"], "y": [0.0], "model": [0.0]})
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    default = nw.from_native(ufl.smape(df, ["model"]))["model"].item()
    _assert_null(default, engine)
    filled = nw.from_native(ufl.smape(df, ["model"], zero_division=0.0))
    assert filled["model"].item() == 0.0


def test_mape_zero_target_pandas_equals_polars():
    # #342: a zero target is a missing row on both engines, then skipped
    import polars as pl

    df = pd.DataFrame({"unique_id": ["a"] * 3, "y": [0.0, 2.0, 4.0], "model": 1.0})
    expected = np.mean([1 / 2, 3 / 4])
    pd_res = ufl.mape(df, ["model"])["model"].item()
    pl_res = ufl.mape(pl.from_pandas(df), ["model"])["model"].item()
    np.testing.assert_allclose([pd_res, pl_res], expected)


SUM_RATIO_ROOT_LOSSES = ["cfe", "pis", "nd", "wape", "rmse"]


@pytest.mark.parametrize("name", SUM_RATIO_ROOT_LOSSES)
def test_sum_ratio_root_docstring_has_shared_args(name):
    # the old functions were all wrapped by _base_docstring
    doc = getattr(ufl, name).__doc__
    assert "Args:" in doc
    assert "Returns:" in doc


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("loss", [ufl.cfe, ufl.pis])
def test_cfe_all_missing_is_null(engine, loss):
    # min-count 1: a group with no valid rows is null, not 0.0
    df = pd.DataFrame(
        {"unique_id": ["a", "a", "b"], "y": [1.0, 2.0, 3.0], "model": [None, None, 4.0]}
    )
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    res = nw.from_native(loss(df, ["model"]))["model"].to_list()
    if engine == "polars":
        assert res[0] is None
    else:
        assert np.isnan(res[0])
    assert abs(res[1]) == 1.0


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("loss", [ufl.nd, ufl.wape])
def test_nd_denominator_only_rows_with_model(engine, loss):
    # sum|y| skips the row where the model is missing: 1 / (1 + 1)
    df = pd.DataFrame(
        {"unique_id": ["a"] * 3, "y": [1.0, 1.0, 2.0], "m1": [2.0, 1.0, np.nan]}
    )
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    res = nw.from_native(loss(df, ["m1"]))["m1"].item()
    np.testing.assert_allclose(res, 0.5)


@pytest.mark.parametrize(
    "loss,models,kwargs,expected",
    [
        # rows 1 (y missing) and 3 (lo missing) are excluded: [in, out]
        (ufl.coverage, ["m"], {"level": 80}, 0.5),
        # widths 2 and 2 + (2 / 0.2) * (3 - 2)
        (ufl.winkler_score, ["m"], {"level": 80}, 7.0),
        # only row 1 (y missing) is excluded: [1 <= 2, 3 <= 2, 1 <= 2]
        (ufl.calibration, {"m": "m-hi-80"}, {}, 2 / 3),
    ],
)
def test_coverage_missing_y_excluded(loss, models, kwargs, expected):
    # #333: a missing y or bound no longer counts as a miss on pandas
    import polars as pl

    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 4,
            "y": [1.0, np.nan, 3.0, 1.0],
            "m-lo-80": [0.0, 0.0, 0.0, np.nan],
            "m-hi-80": [2.0, 2.0, 2.0, 2.0],
        }
    )
    pd_res = loss(df, models, **kwargs)["m"].item()
    pl_res = loss(pl.from_pandas(df, nan_to_null=False), models, **kwargs)["m"].item()
    np.testing.assert_allclose([pd_res, pl_res], expected)


def test_mqloss_polars_sorted(multi_quantile_models):
    series, models = setup_series("polars")
    res = ufl.mqloss(series, multi_quantile_models, quantiles=np.array([0.1, 0.9]))
    assert res["unique_id"].to_list() == sorted(res["unique_id"].to_list())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_mqloss_accepts_list_quantiles(engine, multi_quantile_models):
    series, models = setup_series(engine)
    expected = ufl.mqloss(series, multi_quantile_models, np.array([0.1, 0.9]))
    actual = ufl.mqloss(series, multi_quantile_models, [0.1, 0.9])
    np.testing.assert_allclose(
        nw.from_native(actual)[models].to_numpy(),
        nw.from_native(expected)[models].to_numpy(),
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_mqloss_mean_of_per_quantile_means(engine):
    # q=0.1 over its one valid row: 0.9; q=0.9 over both rows: (0.9 + 0) / 2
    df = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "y": [1.0, 1.0],
            "lo": [2.0, np.nan],
            "hi": [0.0, 1.0],
        }
    )
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df, nan_to_null=False)
    res = ufl.mqloss(df, {"m": ["lo", "hi"]}, [0.1, 0.9])["m"].item()
    np.testing.assert_allclose(res, (0.9 + 0.45) / 2)


def _maybe_pl(df, engine):
    if engine == "polars":
        import polars as pl

        return pl.from_pandas(df, nan_to_null=False)
    return df


def test_rmae_polars_nan_baseline_raises():
    # #348: polars keeps NaN as a value; the check must still see it
    import polars as pl

    df = pd.DataFrame(
        {"unique_id": ["a", "a"], "y": [1.0, 2.0], "m": [1.0, 2.0], "b": [1.0, np.nan]}
    )
    with pytest.raises(ValueError, match="contains NaNs"):
        ufl.rmae(pl.from_pandas(df, nan_to_null=False), ["m"], "b")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_scaled_crps_missing_values(engine):
    # rows 1 (q90 missing) and 2 (y missing) are excluded from both sums.
    # row 0: q10 loss 0.1 * 1, q90 loss 0.1 * 1 -> mean 0.1
    # row 3: q10 loss 0.9 * 1, q90 loss 0.1 * 1 -> mean 0.5
    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 4,
            "y": [1.0, 2.0, np.nan, 4.0],
            "q10": [0.0, 1.0, 1.0, 5.0],
            "q90": [2.0, np.nan, 3.0, 5.0],
        }
    )
    expected = 2 * (0.1 + 0.5) / (1.0 + 4.0)
    res = ufl.scaled_crps(_maybe_pl(df, engine), {"m": ["q10", "q90"]}, [0.1, 0.9])
    np.testing.assert_allclose(nw.from_native(res)["m"].item(), expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_scaled_crps_zero_division(engine):
    # sum|y| == 0: null by default (no eps), zero_division sets the value
    df = pd.DataFrame({"unique_id": ["a"] * 2, "y": [0.0, 0.0], "q10": 0.0, "q90": 1.0})
    df = _maybe_pl(df, engine)
    models = {"m": ["q10", "q90"]}
    res = nw.from_native(ufl.scaled_crps(df, models, [0.1, 0.9]))["m"].item()
    _assert_null(res, engine)
    res = ufl.scaled_crps(df, models, [0.1, 0.9], zero_division=0.0)
    assert nw.from_native(res)["m"].item() == 0.0


def _scaled_frames(engine, train_y):
    df = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b", "b"],
            "ds": [4, 5, 4, 5],
            "y": [1.0, 2.0, 3.0, 4.0],
            "m": [2.0, 2.0, 2.0, 2.0],
            "m-lo-80": [0.0, 1.0, 2.0, 3.0],
            "m-hi-80": [2.0, 3.0, 4.0, 5.0],
        }
    )
    train = pd.DataFrame(
        {"unique_id": ["a"] * 4 + ["b"] * 4, "ds": list(range(4)) * 2, "y": train_y}
    )
    return _maybe_pl(df, engine), _maybe_pl(train, engine)


TRAIN_LOSSES = [
    partial(ufl.mase, models=["m"], seasonality=1),
    partial(ufl.msse, models=["m"], seasonality=1),
    partial(ufl.rmsse, models=["m"], seasonality=1),
    partial(ufl.spis, models=["m"]),
    partial(ufl.scaled_quantile_loss, models={"m": "m-lo-80"}, seasonality=1, q=0.1),
    partial(
        ufl.scaled_mqloss,
        models={"m": ["m-lo-80", "m-hi-80"]},
        quantiles=[0.1, 0.9],
        seasonality=1,
    ),
]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("loss", TRAIN_LOSSES)
def test_mase_missing_train_series_raises(engine, loss):
    # series missing from train_df raise instead of being dropped by a join
    df, train = _scaled_frames(engine, [1.0, 2.0, 4.0, 7.0] * 2)
    train = nw.from_native(train).filter(nw.col("unique_id") == "a").to_native()
    with pytest.raises(ValueError, match="missing from the train_df: {'b'}"):
        loss(df=df, train_df=train)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("loss", TRAIN_LOSSES[:3] + TRAIN_LOSSES[4:])
def test_mase_zero_scale_is_null(engine, loss):
    # a constant train series has a zero seasonal naive error: null, was inf
    df, train = _scaled_frames(engine, [3.0] * 8)
    res = nw.from_native(loss(df=df, train_df=train))["m"].to_list()
    for v in res:
        _assert_null(v, engine)
    res = nw.from_native(loss(df=df, train_df=train, zero_division=0.0))
    assert res["m"].to_list() == [0.0, 0.0]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_spis_zero_scale_is_null(engine):
    df, train = _scaled_frames(engine, [0.0] * 8)
    res = nw.from_native(ufl.spis(df, ["m"], train))["m"].to_list()
    for v in res:
        _assert_null(v, engine)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_spis_all_missing_is_null(engine):
    # min-count 1: series a has no valid rows. b: (1 + 2) / mean(1, 2, 4, 7)
    df, train = _scaled_frames(engine, [1.0, 2.0, 4.0, 7.0] * 2)
    df = nw.from_native(df)
    df = df.with_columns(
        m=nw.when(nw.col("unique_id") == "a").then(None).otherwise(nw.col("m"))
    ).to_native()
    res = nw.from_native(ufl.spis(df, ["m"], train))["m"].to_list()
    _assert_null(res[0], engine)
    np.testing.assert_allclose(res[1], 3 / 3.5)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("loss", [ufl.msse, ufl.rmsse])
def test_zero_scale_fill_is_used_as_is(engine, loss):
    # spec 6.5: a float zero_division is the result, rmsse does not sqrt it
    df, train = _scaled_frames(engine, [3.0] * 8)
    res = loss(df, ["m"], 1, train, zero_division=4.0)
    assert nw.from_native(res)["m"].to_list() == [4.0, 4.0]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("loss", ["mqloss", "scaled_mqloss"])
def test_mqloss_quantiles_must_match_columns(engine, loss):
    df, train = _scaled_frames(engine, [1.0, 2.0, 4.0, 7.0] * 2)
    df = nw.from_native(df).with_columns(q10=nw.col("m"), q90=nw.col("m")).to_native()
    kwargs = {"seasonality": 1, "train_df": train} if loss == "scaled_mqloss" else {}
    with pytest.raises(ValueError, match="2 quantiles.*'m' has 3 columns"):
        getattr(ufl, loss)(
            df, {"m": ["q10", "m", "q90"]}, quantiles=np.array([0.1, 0.9]), **kwargs
        )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_models_sharing_columns(engine):
    # the old code raised DuplicateError when two models shared a column
    forecasts = [[10.0, 12.0, 9.0], [11.0, 8.0, 10.0], [9.0, 13.0, 10.0]]
    df = volatility_df("pandas", forecasts, h=3, y=10.0)
    df = df.assign(lo=df["model"] - 1, hi=df["model"] + 2)
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    quantiles = np.array([0.25, 0.75])
    models = {"a": ["lo", "model"], "b": ["model", "hi"]}
    together = nw.from_native(ufl.excess_volatility(df, models, quantiles))
    for name, cols in models.items():
        alone = nw.from_native(ufl.excess_volatility(df, {name: cols}, quantiles))
        np.testing.assert_allclose(
            together[name].to_numpy(), alone[name].to_numpy(), equal_nan=True
        )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_skipna_false(engine):
    # y at d4 is missing: only cutoff 2 revises a forecast of d4
    forecasts = [[10.0, 12.0, 9.0], [11.0, 8.0, 10.0], [9.0, 13.0, 10.0]]
    df = volatility_df("pandas", forecasts, h=3, y=10.0)
    df.loc[df["ds"] == 4, "y"] = np.nan
    if engine == "polars":
        import polars as pl

        df = pl.from_pandas(df)
    models, quantiles = {"model": ["model"]}, np.array([0.5])
    default = nw.from_native(ufl.excess_volatility(df, models, quantiles))
    strict = nw.from_native(ufl.excess_volatility(df, models, quantiles, skipna=False))
    assert default["cutoff"].to_list() == strict["cutoff"].to_list() == [0, 1, 2]
    _assert_null(default["model"][0], engine)
    _assert_null(strict["model"][0], engine)
    assert strict["model"][1] == pytest.approx(default["model"][1])
    assert not np.isnan(default["model"][2])
    _assert_null(strict["model"][2], engine)
