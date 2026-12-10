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
# cutoff 1 revises d2 from 0 to 0 (0/0) and d3 from 0 to 10 (200)
FPC = {"unique_id": ["id0"] * 6, "ds": [1, 2, 3, 2, 3, 4], "cutoff": [0, 0, 0, 1, 1, 1],
       "y": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0], "m": [5.0, 0.0, 0.0, 0.0, 10.0, 0.0]}
# y at d4 is missing: only cutoff 2 revises a forecast of d4
EV = {"unique_id": ["id0"] * 9, "ds": [1, 2, 3, 2, 3, 4, 3, 4, 5], "cutoff": [0, 0, 0, 1, 1, 1, 2, 2, 2],
      "y": [10.0] * 5 + [None, 10.0, None, 10.0], "m": [10.0, 12.0, 9.0, 11.0, 8.0, 10.0, 9.0, 13.0, 10.0]}
FPC_ARGS = ("forecast_percentage_change", FPC, ["m"])
EV_ARGS = ("excess_volatility", EV, {"m": ["m"]})

# case -> (loss, input, models, kwargs, expected): one value per output row, NULL
# being null on polars and NaN on pandas, or an (exception, match) pair
LOSS_CASES = {
    # min-count 1: a group with no valid rows is null, not 0.0
    "cfe_all_missing": ("cfe", CFE, ["m"], {}, [NULL, 1.0]),
    "pis_all_missing": ("pis", CFE, ["m"], {}, [NULL, 1.0]),
    # b: (1 + 2) / mean(1, 2, 4, 7)
    "spis_all_missing": ("spis", SPIS, ["m"], {"train_df": SPIS_TRAIN}, [NULL, 3 / 3.5]),
    # #342: a zero target is a missing row on both engines, then skipped
    "mape_zero_target": ("mape", {**A3, "y": [0.0, 2.0, 4.0], "m": [1.0] * 3}, ["m"], {}, [(1 / 2 + 3 / 4) / 2]),
    # sum|y| skips the row where the model is missing: 1 / (1 + 1)
    **{f"{name}_denominator": (name, {**A3, "y": [1.0, 1.0, 2.0], "m": [2.0, 1.0, None]}, ["m"], {}, [0.5])
       for name in ("nd", "wape")},
    # #333: a missing y or bound is not a miss. Rows 1 and 3 excluded: [in, out]
    "coverage_missing": ("coverage", BOUNDS, ["m"], {"level": 80}, [0.5]),
    # widths 2 and 2 + (2 / 0.2) * (3 - 2)
    "winkler_missing": ("winkler_score", BOUNDS, ["m"], {"level": 80}, [7.0]),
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
    # the first cutoff has no revision; 0/0 is skipped, filled or propagated
    "fpc_0/0_zero": (*FPC_ARGS, {}, [NULL, 100.0]),
    "fpc_0/0_skipped": (*FPC_ARGS, {"zero_division": None}, [NULL, 200.0]),
    "fpc_0/0_filled": (*FPC_ARGS, {"zero_division": 7.0}, [NULL, 103.5]),
    "fpc_skipna_false": (*FPC_ARGS, {"skipna": False, "zero_division": None}, [NULL, NULL]),
    "ev_skipna": (*EV_ARGS, {"quantiles": [0.5]}, [NULL, 1 / 15, 0.0]),
    "ev_skipna_false": (*EV_ARGS, {"quantiles": [0.5], "skipna": False}, [NULL, 1 / 15, NULL]),
    **{f"{name}_quantiles_mismatch": (name, EV, {"m1": ["m"] * 3}, {"quantiles": np.array([0.1, 0.9])},
                                      (ValueError, "Got 2 quantiles, but model 'm1' has 3"))
       for name in ("scaled_crps", "excess_volatility", "mqloss")},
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


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_excess_volatility_models_sharing_columns(engine):
    # the old code raised DuplicateError when two models shared a column
    m = EV["m"]
    data = {**EV, "y": [10.0] * 9, "lo": [v - 1 for v in m], "hi": [v + 2 for v in m]}
    df, quantiles = _frame(data, engine), np.array([0.25, 0.75])
    models = {"a": ["lo", "m"], "b": ["m", "hi"]}
    together = nw.from_native(ufl.excess_volatility(df, models, quantiles))
    for name, cols in models.items():
        alone = nw.from_native(ufl.excess_volatility(df, {name: cols}, quantiles))
        np.testing.assert_allclose(together[name], alone[name], equal_nan=True)


# MASC / RMSSC. Serie "a" has cutoffs 3 and 4 (h=3): cutoff 4 revises d5 from 1 to 3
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


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("per_cutoff_train", [False, True])
@pytest.mark.parametrize("seasonality, origin", list(SC_EXPECTED))
def test_scaled_change_hand_computed(engine, per_cutoff_train, seasonality, origin):
    train = pd.DataFrame(SC_TRAIN)
    if per_cutoff_train:
        # one training window per cutoff, as cross-validation would give
        train = pd.concat(
            [train[train["ds"] <= c].assign(cutoff=c) for c in (3, 4)]
        ).reset_index(drop=True)
    train, df = _frame(train.to_dict("list"), engine), _frame(SC_DF, engine)
    for name, expected in zip(["masc", "rmssc"], SC_EXPECTED[seasonality, origin]):
        loss = getattr(ufl, name)
        res = nw.from_native(loss(df, ["m"], seasonality, train, scale_origin=origin))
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
    for loss in (ufl.masc, ufl.rmssc):
        res = nw.from_native(loss(df, ["m"], 1, train, zero_division=7.0))
        assert res.filter(nw.col("unique_id") == "b", nw.col("cutoff") == 4)[
            "m"
        ].to_list() == [7.0]


def test_scaled_change_scale_origin_is_validated():
    df, train = pd.DataFrame(SC_DF), pd.DataFrame(SC_TRAIN)
    with pytest.raises(ValueError, match="origin must be"):
        ufl.masc(df, ["m"], 1, train, scale_origin="older")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_evaluate_scaled_change(engine):
    from utilsforecast.evaluation import evaluate

    df = _frame({**SC_DF, "y": [1.0] * 18}, engine)
    train = _frame({**SC_TRAIN, "unique_id": ["a"] * 6 + ["c"] * 6}, engine)
    df = nw.from_native(df).filter(nw.col("unique_id") != "b").to_native()
    metrics = [partial(ufl.masc, seasonality=2), partial(ufl.rmssc, seasonality=1)]
    res = nw.from_native(evaluate(df, metrics, train_df=train))
    assert sorted(set(res["metric"].to_list())) == ["masc", "rmssc"]
    masc = res.filter(nw.col("metric") == "masc", nw.col("unique_id") == "a")
    np.testing.assert_allclose(masc["m"].to_list()[1], SC_EXPECTED[2, "previous"][0])
