# ruff: noqa: ARG001
"""Loss functions for model evaluation."""

import warnings
from typing import Any, Callable, Dict, List, Optional

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

from ._spec import (
    ScaleContext,
    Spec,
    _clean,
    _external_stacklevel,
    _get_group_cols,
    in_sample_mean,
    loss,
    safe_div,
    seasonal_naive,
)


def _zero_to_nan(series):
    """Kept importable from this module for backward compatibility."""
    return nw.when(series == 0).then(float("nan")).otherwise(series)


def _base_docstring(*args, **kwargs) -> Callable:
    base_docstring = """

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actual values and predictions.
        models (list of str): Columns that identify the models' predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.
    """

    def docstring_decorator(f: Callable):
        if f.__doc__ is not None:
            f.__doc__ += base_docstring
        return f

    return docstring_decorator(*args, **kwargs)


def _eager(df: Any) -> Optional[nw.DataFrame]:
    """`df` as a narwhals DataFrame, or None when lazy (its data is not checked)."""
    frame = nw.from_native(df)
    return frame if isinstance(frame, nw.DataFrame) else None


def _pinball(target: nw.Expr, pred: nw.Expr, q: float) -> nw.Expr:
    error = target - pred
    return nw.max_horizontal((q * error).alias("a"), ((q - 1) * error).alias("b"))


def _abs_error(y: nw.Expr, pred: nw.Expr) -> nw.Expr:
    return (y - pred).abs()


def _squared_error(y: nw.Expr, pred: nw.Expr) -> nw.Expr:
    return (y - pred) ** 2


def _cumulative_error(df: Any, id_col: str, cutoff_col: str, time_col: str) -> Callable:
    """Row of the running sum of `pred - y` over each group, in time order.

    A non-finite error is missing: it must not poison the later periods.
    """
    over = _get_group_cols(nw.from_native(df), id_col, cutoff_col)

    def row(y: nw.Expr, pred: nw.Expr) -> nw.Expr:
        error = pred - y
        finite = nw.when(error.is_finite()).then(error)
        return finite.cum_sum().over(*over, order_by=time_col)

    return row


def _warn_left_out(
    name: str,
    df: Any,
    models: List[str],
    id_col: str,
    target_col: str,
    cutoff_col: str,
) -> None:
    """Warn about models scored on only part of the periods of some series."""
    frame = _eager(df)
    if frame is None:
        return
    y_ok = nw.col(target_col).is_finite()
    ok = _clean(frame, [target_col, *models]).with_columns(
        (y_ok & nw.col(m).is_finite()).fill_null(False).alias(m) for m in models
    )
    gaps = [m for m in models if not ok[m].all()]
    if not gaps:
        return
    # a series with no valid period scores null, which already shows that it's
    # missing, so it isn't reported here
    counts = ok.group_by(_get_group_cols(ok, id_col, cutoff_col)).agg(
        nw.len().alias("__ufl_rows"), nw.col(*gaps).sum()
    )
    affected = [
        m for m in gaps if ((counts[m] > 0) & (counts[m] < counts["__ufl_rows"])).any()
    ]
    if affected:
        warnings.warn(
            f"`{name}`: missing or infinite target or forecast values for model(s) "
            f"{affected}. The score covers only the remaining periods and can be "
            "higher or lower than the full one.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _scaled(zero_division: Optional[float]) -> Callable:
    """`combine` that divides the single component by the scale."""
    return lambda g: safe_div(g["value"], g.scale, zero_division)


@loss.point()
@_base_docstring
def mae(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Mean Absolute Error (MAE)

    MAE measures the relative prediction
    accuracy of a forecasting method by calculating the
    deviation of the prediction and the true
    value at a given time and averages these deviations
    over the length of the series.

    ```math
    \mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|
    ```
    """
    return Spec(rows=_abs_error)


@loss.point()
@_base_docstring
def mse(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Mean Squared Error (MSE)

    MSE measures the relative prediction
    accuracy of a forecasting method by calculating the
    squared deviation of the prediction and the true
    value at a given time, and averages these deviations
    over the length of the series.

    ```math
    \mathrm{MSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} (y_{\tau} - \hat{y}_{\tau})^{2}
    ```
    """
    return Spec(rows=_squared_error)


@loss.point()
@_base_docstring
def rmse(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Root Mean Squared Error (RMSE)

    RMSE measures the relative prediction
    accuracy of a forecasting method by calculating the squared deviation
    of the prediction and the observed value at a given time and
    averages these deviations over the length of the series.
    Finally the RMSE will be in the same scale
    as the original time series so its comparison with other
    series is possible only if they share a common scale.
    RMSE has a direct connection to the L2 norm.

    ```math
    \mathrm{RMSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sqrt{\frac{1}{H} \sum^{t+H}_{\tau=t+1} (y_{\tau} - \hat{y}_{\tau})^{2}}
    ```
    """
    return Spec(rows=_squared_error, combine=lambda g: g["value"].sqrt())


@loss.point()
@_base_docstring
def bias(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Forecast estimator bias.

    Mean signed error. Positive values mean over-forecast, negative ones under-forecast.

    ```math
    \mathrm{Bias}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} (\hat{y}_{\tau} - y_{\tau})
    ```
    """
    return Spec(rows=lambda y, pred: pred - y)


@loss.point()
@_base_docstring
def cfe(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""
    Cumulative Forecast Error (CFE)

    Sum of the signed forecast errors of each series. A positive total means the series
    was over-forecast, a negative one that it was under-forecast.

    ```math
    \mathrm{CFE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sum^{t+H}_{\tau=t+1} (\hat{y}_{\tau} - y_{\tau})
    ```
    """
    return Spec(rows=lambda y, pred: pred - y, agg="sum")


@loss.point()
def pis(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    signed: bool = False,
) -> Spec:
    r"""Absolute Periods In Stock (PIS)

    Accumulates the forecast error over time, as the stock left over (or missing) if
    the forecasts had been ordered, and sums it over the horizon:

    ```math
    \mathrm{|PIS|}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \left| \sum^{H}_{h=1} \sum^{h}_{j=1} (y_{t+j} - \hat{y}_{t+j}) \right|
    ```

    With `signed=True` it returns PIS (eq. 8 of [1]),
    $\mathrm{PIS} = -\sum^{H}_{h=1} \sum^{h}_{j=1} (y_{t+j} - \hat{y}_{t+j})$: positive
    values imply that stock is left over (over-forecast), negative ones refer to
    stock-outs (under-forecast). By default it is the absolute value, a
    scale-dependent measure of the size of the bias. An early error counts for every
    later period, and errors that cancel out only count until they do.

    With `skipna=True` a period whose target or prediction is null, NaN or infinite
    is left out: its error isn't accumulated and its stock isn't counted. The score
    covers only the remaining periods and can be higher or lower than the full one.
    A `UserWarning` is emitted (not for lazy frames, which aren't collected to
    check). Rows absent from `df` can't be detected, since the
    frequency is unknown.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actual values and predictions.
        models (list of str): Columns that identify the models' predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        signed (bool, optional): Return the signed PIS instead of its absolute value. Defaults to False.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] Petropoulos & Kourentzes (2015), "Forecast combinations for intermittent
        demand", eq. 8. https://doi.org/10.1057/jors.2014.62

        [2] Wallstrom & Segerstedt (2010), "Evaluation of forecasting error measurements
        and techniques for intermittent demand", International Journal of Production
        Economics 128(2), 625-636.
    """
    if not isinstance(signed, bool):
        raise TypeError(f"signed must be a bool, got {signed!r}")
    if skipna:
        _warn_left_out("pis", df, models, id_col, target_col, cutoff_col)
    return Spec(
        rows=_cumulative_error(df, id_col, cutoff_col, time_col),
        agg="sum",
        combine=lambda g: g["value"] if signed else g["value"].abs(),
    )


@loss.point(needs_train=True)
def spis(
    df: IntoDataFrameT,
    models: List[str],
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
    signed: bool = False,
) -> Spec:
    r"""Scaled Absolute Periods In Stock (sAPIS)

    `pis` divided by the mean in-sample demand, yielding a scale-independent measure
    of the size of the bias that can be aggregated across series (eq. 10 of [1]):

    ```math
    \mathrm{sAPIS}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\left| \sum^{H}_{h=1} \sum^{h}_{j=1} (y_{t+j} - \hat{y}_{t+j}) \right|}{\bar{y}}
    ```

    where $\bar{y}=\frac{1}{t}\sum^{t}_{\tau=1} y_{\tau}$ is the mean in-sample (training) demand,
    taken over `train_df` up to the cutoff (all of `train_df` when `df` has no cutoff
    column). When both have a cutoff column, each cutoff uses its own `train_df` rows
    as given.

    With `signed=True` it returns $\mathrm{sPIS} = \mathrm{PIS} / \bar{y}$ (eq. 9),
    keeping the sign of $\mathrm{PIS}$: positive when stock is left over
    (over-forecast) and negative for stock-outs (under-forecast).

    With `skipna=True` a period whose target or prediction is null, NaN or infinite
    is left out: its error isn't accumulated and its stock isn't counted. The score
    covers only the remaining periods and can be higher or lower than the full one.
    A `UserWarning` is emitted (not for lazy frames, which aren't collected to
    check). Rows absent from `df` can't be detected, since the
    frequency is unknown.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        signed (bool, optional): Return the signed sPIS instead of sAPIS. Defaults to False.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] Petropoulos & Kourentzes (2015), "Forecast combinations for intermittent
        demand", eq. 9-10. https://doi.org/10.1057/jors.2014.62
    """
    if not isinstance(signed, bool):
        raise TypeError(f"signed must be a bool, got {signed!r}")
    if skipna:
        _warn_left_out("spis", df, models, id_col, target_col, cutoff_col)
    return Spec(
        rows=_cumulative_error(df, id_col, cutoff_col, time_col),
        agg="sum",
        scale=in_sample_mean(),
        combine=lambda g: safe_div(
            g["value"] if signed else g["value"].abs(), g.scale, zero_division
        ),
    )


@loss.point()
@_base_docstring
def mape(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Mean Absolute Percentage Error (MAPE)

    MAPE measures the relative prediction
    accuracy of a forecasting method by calculating the percentual deviation
    of the prediction and the observed value at a given time and
    averages these deviations over the length of the series.
    The closer to zero an observed value is, the higher penalty MAPE loss
    assigns to the corresponding error.

    ```math
    \mathrm{MAPE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{|y_{\tau}|}
    ```

    A period with $y_{\tau} = 0$ takes the value of `zero_division`. By default it has
    none: with `skipna=True` it is left out of the mean, with `skipna=False` the score
    is null.
    """
    return Spec(rows=lambda y, pred: safe_div((y - pred).abs(), y.abs(), zero_division))


@loss.point()
@_base_docstring
def smape(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = 0.0,  # 0/0: prediction equals target
) -> Spec:
    r"""Symmetric Mean Absolute Percentage Error (SMAPE)

    SMAPE measures the relative prediction
    accuracy of a forecasting method by calculating the relative deviation
    of the prediction and the observed value scaled by the sum of the
    absolute values for the prediction and observed value at a
    given time, then averages these deviations over the length
    of the series. This allows the SMAPE to have bounds between
    0 and 1, which is desirable compared to normal MAPE that
    may be undetermined when the target is zero.

    ```math
    \mathrm{SMAPE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{|y_{\tau}|+|\hat{y}_{\tau}|}
    ```
    """
    return Spec(
        rows=lambda y, pred: safe_div(
            (pred - y).abs(), pred.abs() + y.abs(), zero_division
        )
    )


@loss.point(needs_train=True)
def mase(
    df: IntoDataFrameT,
    models: List[str],
    seasonality: int,
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Mean Absolute Scaled Error (MASE)

    MASE measures the relative prediction
    accuracy of a forecasting method by comparing the mean absolute errors
    of the prediction and the observed value against the mean
    absolute errors of the seasonal naive model.
    The MASE partially composed the Overall Weighted Average (OWA),
    used in the M4 Competition.

    ```math
    \mathrm{MASE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\frac{1}{H} \sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|}{\frac{1}{t-m} \sum^{t}_{\tau=m+1} |y_{\tau} - y_{\tau-m}|}
    ```

    where $m$ is `seasonality` and the denominator is computed on `train_df` up to
    the cutoff $t$ (all of `train_df` when `df` has no cutoff column).
    When both have a cutoff column, each cutoff uses its own `train_df` rows as given.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://robjhyndman.com/papers/mase.pdf
    """
    return Spec(
        rows=_abs_error,
        scale=seasonal_naive(_abs_error, seasonality),
        combine=_scaled(zero_division),
    )


def _baseline_mae(baseline: str, cutoff_col: str) -> Callable[[ScaleContext], Any]:
    """Scale: MAE of the `baseline` column over each group, on its own valid rows."""

    def scale(ctx: ScaleContext):
        frame = ctx.df.select(*ctx.group_cols, ctx.target_col, baseline)
        res = mae(
            frame.to_native(),
            [baseline],
            id_col=ctx.id_col,
            target_col=ctx.target_col,
            cutoff_col=cutoff_col,
        )
        return nw.from_native(res).rename({baseline: "scale"}).to_native()

    return scale


@loss.point()
def rmae(
    df: IntoDataFrameT,
    models: List[str],
    baseline: str,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Relative Mean Absolute Error (RMAE)

    Calculates the RMAE between two sets of forecasts (from two different forecasting methods).
    A number smaller than one implies that the forecast in the
    numerator is better than the forecast in the denominator.

    ```math
    \mathrm{RMAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}, \mathbf{\hat{y}}^{base}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{\mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{base}_{\tau})}
    ```

    where $\mathbf{\hat{y}}^{base}_{\tau}$ are the forecasts of the `baseline` column.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        baseline (str): Column that identifies the baseline model predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.
    """
    frame = _eager(df)
    if frame is not None:
        col = frame[baseline]
        nan = col.dtype.is_float() and col.is_nan().any()
        if col.is_null().any() or nan:
            raise ValueError(f"baseline model ({baseline}) contains NaNs.")
    return Spec(
        rows=_abs_error,
        scale=_baseline_mae(baseline, cutoff_col),
        combine=_scaled(zero_division),
    )


def _sum_ratio(zero_division: Optional[float]) -> Spec:
    """sum |y - pred| / sum |y| over the rows where the model is present."""
    return Spec(
        rows={"num": _abs_error, "den": lambda y, _: y.abs()},
        agg="sum",
        combine=lambda g: safe_div(g["num"], g["den"], zero_division),
    )


@loss.point()
@_base_docstring
def nd(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Normalized Deviation (ND)

    ND measures the relative prediction
    accuracy of a forecasting method by calculating the
    sum of the absolute deviation of the prediction and the true
    value at a given time and dividing it by the sum of the absolute
    value of the ground truth.

    ```math
    \mathrm{ND}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|}{\sum^{t+H}_{\tau=t+1} | y_{\tau} |}
    ```
    """
    return _sum_ratio(zero_division)


@loss.point()
@_base_docstring
def wape(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Weighted Absolute Percentage Error (WAPE)

    ```math
    \mathrm{WAPE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|}{\sum^{t+H}_{\tau=t+1} | y_{\tau} |}
    ```

    Unlike MAPE, which averages per-point percentage errors, WAPE normalizes
    the total absolute error by the total absolute value of the actuals. This
    makes it robust to zero actuals and gives more weight to higher-volume
    points.

    WAPE is mathematically identical to the Normalized Deviation (`nd`); it is
    also known as wMAPE or the MAD/Mean ratio. It is exposed under the WAPE
    name, the most common name for this metric in business forecasting."""
    return _sum_ratio(zero_division)


@loss.point(needs_train=True)
def msse(
    df: IntoDataFrameT,
    models: List[str],
    seasonality: int,
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Mean Squared Scaled Error (MSSE)

    MSSE measures the relative prediction
    accuracy of a forecasting method by comparing the mean squared errors
    of the prediction and the observed value against the mean
    squared errors of the seasonal naive model.

    ```math
    \mathrm{MSSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\frac{1}{H} \sum^{t+H}_{\tau=t+1} (y_{\tau} - \hat{y}_{\tau})^2}{\frac{1}{t-m} \sum^{t}_{\tau=m+1} (y_{\tau} - y_{\tau-m})^2}
    ```

    where $m$ is `seasonality` and the denominator is computed on `train_df` up to
    the cutoff $t$ (all of `train_df` when `df` has no cutoff column).
    When both have a cutoff column, each cutoff uses its own `train_df` rows as given.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpp3/accuracy.html
    """
    return Spec(
        rows=_squared_error,
        scale=seasonal_naive(_squared_error, seasonality),
        combine=_scaled(zero_division),
    )


@loss.point(needs_train=True)
def rmsse(
    df: IntoDataFrameT,
    models: List[str],
    seasonality: int,
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Root Mean Squared Scaled Error (RMSSE)

    RMSSE, the square root of `msse`, measures the relative prediction
    accuracy of a forecasting method by comparing the mean squared errors
    of the prediction and the observed value against the mean
    squared errors of the seasonal naive model.

    ```math
    \mathrm{RMSSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sqrt{\frac{\frac{1}{H} \sum^{t+H}_{\tau=t+1} (y_{\tau} - \hat{y}_{\tau})^2}{\frac{1}{t-m} \sum^{t}_{\tau=m+1} (y_{\tau} - y_{\tau-m})^2}}
    ```

    where $m$ is `seasonality` and the denominator is computed on `train_df` up to
    the cutoff $t$ (all of `train_df` when `df` has no cutoff column).
    When both have a cutoff column, each cutoff uses its own `train_df` rows as given.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpp3/accuracy.html
    """
    return Spec(
        rows=_squared_error,
        scale=seasonal_naive(_squared_error, seasonality),
        # sqrt the ratio, not the zero_division fill: that is used as-is
        combine=lambda g: safe_div(g["value"].sqrt(), g.scale.sqrt(), zero_division),
    )


@loss.quantile()
def quantile_loss(
    df: IntoDataFrameT,
    models: Dict[str, str],
    q: float = 0.5,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Quantile Loss (QL)

    QL measures the deviation of a quantile forecast.
    By weighting the absolute deviation in a non symmetric way, the
    loss pays more attention to under or over estimation.
    A common value for q is 0.5 for the deviation from the median.

    ```math
    \mathrm{QL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q)}_{\tau}) =
    \frac{1}{H} \sum^{t+H}_{\tau=t+1}
    \Big( (1-q)\,( \hat{y}^{(q)}_{\tau} - y_{\tau} )_{+}
    + q\,( y_{\tau} - \hat{y}^{(q)}_{\tau} )_{+} \Big)
    ```

    where $(x)_{+} = \max(x, 0)$.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to str): Mapping from model name to the model predictions for the specified quantile.
        q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.
    """
    return Spec(rows=lambda y, pred: _pinball(y, pred, q))


@loss.quantile(needs_train=True)
def scaled_quantile_loss(
    df: IntoDataFrameT,
    models: Dict[str, str],
    seasonality: int,
    train_df: IntoDataFrameT,
    q: float = 0.5,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Scaled Quantile Loss (SQL)

    SQL measures the deviation of a quantile forecast scaled by
    the mean absolute errors of the seasonal naive model.
    By weighting the absolute deviation in a non symmetric way, the
    loss pays more attention to under or over estimation.
    A common value for q is 0.5 for the deviation from the median.
    This was the official measure used in the M5 Uncertainty competition
    with seasonality = 1.

    ```math
    \mathrm{SQL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q)}_{\tau}) =
    \frac{\frac{1}{H} \sum^{t+H}_{\tau=t+1} \Big( (1-q)\,( \hat{y}^{(q)}_{\tau} - y_{\tau} )_{+} + q\,( y_{\tau} - \hat{y}^{(q)}_{\tau} )_{+} \Big)}{\frac{1}{t-m} \sum^{t}_{\tau=m+1} |y_{\tau} - y_{\tau-m}|}
    ```

    where $m$ is `seasonality` and the denominator is computed on `train_df` up to
    the cutoff $t$ (all of `train_df` when `df` has no cutoff column).
    When both have a cutoff column, each cutoff uses its own `train_df` rows as given.
    $(x)_{+} = \max(x, 0)$.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to str): Mapping from model name to the model predictions for the specified quantile.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://www.sciencedirect.com/science/article/pii/S0169207021001722
    """
    return Spec(
        rows=lambda y, pred: _pinball(y, pred, q),
        scale=seasonal_naive(_abs_error, seasonality),
        combine=_scaled(zero_division),
    )


def _per_quantile(quantiles: np.ndarray) -> Dict[str, Callable]:
    """One pinball component per quantile, so each averages over its own valid rows."""
    return {
        f"q{i}": (lambda y, pred, i=i, q=q: _pinball(y, pred[i], q))
        for i, q in enumerate(np.asarray(quantiles))
    }


def _mean_of_quantiles(g, quantiles: np.ndarray) -> nw.Expr:
    return nw.mean_horizontal(*(g[f"q{i}"] for i in range(len(quantiles))))


@loss.quantiles()
def mqloss(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Multi-Quantile loss (MQL)

    MQL calculates the average multi-quantile loss for
    a given set of quantiles, based on the absolute
    difference between predicted quantiles and observed values.

    The limit behavior of MQL allows measuring the accuracy
    of a full predictive distribution with
    the continuous ranked probability score (CRPS). This can be achieved
    through a numerical integration technique, that discretizes the quantiles
    and treats the CRPS integral with a left Riemann approximation, averaging over
    uniformly distanced quantiles.

    ```math
    \mathrm{MQL}(\mathbf{y}_{\tau},
    [\mathbf{\hat{y}}^{(q_{1})}_{\tau}, ... ,\hat{y}^{(q_{n})}_{\tau}]) =
    \frac{1}{n} \sum_{q_{i}} \mathrm{QL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q_{i})}_{\tau})
    ```

    where QL is the `quantile_loss` of one quantile.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://www.jstor.org/stable/2629907
    """
    return Spec(
        rows=_per_quantile(quantiles),
        combine=lambda g: _mean_of_quantiles(g, quantiles),
        mask="component",
    )


@loss.quantiles(needs_train=True)
def scaled_mqloss(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    seasonality: int,
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Scaled Multi-Quantile loss (SMQL)

    SMQL calculates the average multi-quantile loss for
    a given set of quantiles, based on the absolute
    difference between predicted quantiles and observed values
    scaled by the mean absolute errors of the seasonal naive model.
    The limit behavior of MQL allows measuring the accuracy
    of a full predictive distribution with
    the continuous ranked probability score (CRPS). This can be achieved
    through a numerical integration technique, that discretizes the quantiles
    and treats the CRPS integral with a left Riemann approximation, averaging over
    uniformly distanced quantiles.
    This was the official measure used in the M5 Uncertainty competition
    with seasonality = 1.

    ```math
    \mathrm{SMQL}(\mathbf{y}_{\tau},
    [\mathbf{\hat{y}}^{(q_{1})}_{\tau}, ... ,\hat{y}^{(q_{n})}_{\tau}]) =
    \frac{\frac{1}{n} \sum_{q_{i}} \mathrm{QL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q_{i})}_{\tau})}{\frac{1}{t-m} \sum^{t}_{\tau=m+1} |y_{\tau} - y_{\tau-m}|}
    ```

    where QL is the `quantile_loss` of one quantile, $m$ is `seasonality` and the
    denominator is computed on `train_df` up to the cutoff $t$ (all of `train_df`
    when `df` has no cutoff column).
    When both have a cutoff column, each cutoff uses its own `train_df` rows as given.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://www.sciencedirect.com/science/article/pii/S0169207021001722
    """
    return Spec(
        rows=_per_quantile(quantiles),
        scale=seasonal_naive(_abs_error, seasonality),
        combine=lambda g: safe_div(
            _mean_of_quantiles(g, quantiles), g.scale, zero_division
        ),
        mask="component",
    )


@loss.interval()
def coverage(
    df: IntoDataFrameT,
    models: List[str],
    level: int,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    """Coverage of y with y_hat_lo and y_hat_hi.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        level (int): Confidence level used for intervals.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://www.jstor.org/stable/2629907
    """
    return Spec(rows=lambda y, pred: y.is_between(*pred).cast(nw.Float64))


@loss.interval()
def winkler_score(
    df: IntoDataFrameT,
    models: List[str],
    level: int,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""Winkler Score

    The Winkler score evaluates a prediction interval by rewarding narrow
    intervals and penalizing observations that fall outside them:

    ```math
    \mathrm{Winkler}_{\alpha}(\mathbf{y}_{\tau}, \boldsymbol{\ell}_{\alpha,\tau}, \mathbf{u}_{\alpha,\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} W_{\alpha,\tau}
    ```

    where

    ```math
    W_{\alpha,\tau} =
    \begin{cases}
    (u_{\alpha,\tau} - \ell_{\alpha,\tau}) + \frac{2}{\alpha} (\ell_{\alpha,\tau} - y_{\tau}) & \text{if } y_{\tau} < \ell_{\alpha,\tau} \\
    (u_{\alpha,\tau} - \ell_{\alpha,\tau}) & \text{if } \ell_{\alpha,\tau} \le y_{\tau} \le u_{\alpha,\tau} \\
    (u_{\alpha,\tau} - \ell_{\alpha,\tau}) + \frac{2}{\alpha} (y_{\tau} - u_{\alpha,\tau}) & \text{if } y_{\tau} > u_{\alpha,\tau}
    \end{cases}
    ```

    where $[\ell_{\alpha,\tau}, u_{\alpha,\tau}]$ is the $100(1-\alpha)\%$ prediction interval and $\alpha = 1 - \text{level}/100$.

    Lower scores are better. Intervals that are both narrow and well calibrated
    are rewarded, while observations outside the interval incur a penalty.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        level (int): Confidence level used for intervals. Must satisfy 0 < level < 100.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpppy/05-toolbox.html#winkler-score
        [2] Winkler, R. L. (1972). A decision-theoretic approach to interval estimation.
    """
    if not 0 < level < 100:
        raise ValueError(f"`level` must satisfy 0 < level < 100, but got {level}.")
    alpha = (100 - level) / 100

    def score(y, pred):
        lo, hi = pred
        penalty = (
            nw.when(y < lo)
            .then((2 / alpha) * (lo - y))
            .otherwise(nw.when(y > hi).then((2 / alpha) * (y - hi)).otherwise(0.0))
        )
        return hi - lo + penalty

    return Spec(rows=score)


@loss.quantile()
def calibration(
    df: IntoDataFrameT,
    models: Dict[str, str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    """
    Fraction of y that is lower than or equal to the model's predictions.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to str): Mapping from model name to the model predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://www.jstor.org/stable/2629907
    """
    return Spec(rows=lambda y, pred: (y <= pred).cast(nw.Float64))


@loss.quantiles()
def scaled_crps(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    r"""Scaled Continuous Ranked Probability Score

    Calculates a scaled variation of the CRPS, as proposed by Rangapuram (2021),
    to measure the accuracy of predicted quantiles `y_hat` compared to the observation `y`.
    This metric averages percentual weighted absolute deviations as
    defined by the quantile losses.

    ```math
    \mathrm{sCRPS}(\mathbf{y}_{\tau}, [\mathbf{\hat{y}}^{(q_{1})}_{\tau}, ... ,\mathbf{\hat{y}}^{(q_{n})}_{\tau}]) =
    \frac{2 \sum^{t+H}_{\tau=t+1} \frac{1}{n} \sum_{q_{i}} \mathrm{QL}_{q_{i}}(y_{\tau}, \hat{y}^{(q_{i})}_{\tau})}{\sum^{t+H}_{\tau=t+1} | y_{\tau} |}
    ```

    where $\mathrm{QL}_{q}(y, \hat{y}) = (1-q)\,( \hat{y} - y )_{+} + q\,( y - \hat{y} )_{+}$
    is the quantile loss of one period and $(x)_{+} = \max(x, 0)$. The average over the
    quantiles approximates the CRPS integral. The score is computed per series (and
    cutoff), with no average across series.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.

    References:
        [1] https://proceedings.mlr.press/v139/rangapuram21a.html
    """
    qs = np.asarray(quantiles)
    return Spec(
        rows={
            "ql": lambda y, pred: nw.mean_horizontal(
                *(_pinball(y, p, q) for p, q in zip(pred, qs))
            ),
            "y": lambda y, _: y.abs(),
        },
        agg="sum",
        combine=lambda g: safe_div(2 * g["ql"], g["y"], zero_division),
    )


@loss.point()
def tweedie_deviance(
    df: IntoDataFrameT,
    models: List[str],
    power: float = 1.5,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    r"""
    Compute the Tweedie deviance loss for one or multiple models, grouped by an identifier.

    Each group's deviance is the mean of the unit deviance below, which
    measures the deviation between actual and predicted values under the Tweedie distribution.

    For a set of forecasts $\{\mu_i\}_{i=1}^N$ and observations
    $\{y_i\}_{i=1}^N$, the mean Tweedie deviance with power $p$ is

    ```math
    \mathrm{TD}_{p}(\boldsymbol{\mu}, \mathbf{y})
    = \frac{1}{N} \sum_{i=1}^{N} d_{p}(y_i, \mu_i)
    ```

    where the unit-scaled deviance for each pair $(y,\mu)$ is

    ```math
    d_{p}(y,\mu)
    =
    2
    \begin{cases}
    \displaystyle
    \frac{y^{2-p}}{(1-p)(2-p)}
    \;-\;
    \frac{y\,\mu^{1-p}}{1-p}
    \;+\;
    \frac{\mu^{2-p}}{2-p},
    & p \notin\{1,2\},\\[1em]
    \displaystyle
    y\,\ln\!\frac{y}{\mu}\;-\;(y-\mu),
    & p = 1\quad(\text{Poisson deviance}),\\[0.5em]
    \displaystyle
    \frac{y}{\mu}\;-\;\ln\!\frac{y}{\mu}\;-\;1,
    & p = 2\quad(\text{Gamma deviance}).
    \end{cases}
    ```

    - $y_i$ are the true values, $\mu_i$ the predicted means.
    - $p$ controls the variance relationship
      $\mathrm{Var}(Y)\propto\mu^{p}$.
    - When $1<p<2$, this smoothly interpolates between Poisson ($p=1$) and
      Gamma ($p=2$) deviance.
    - $y \ln(y/\mu)$ is taken as 0 when $y = 0$.

    The `power` parameter defines the specific compound distribution and the valid domain:
      - p = 0: Normal (squared error), any target and predictions
      - p = 1: Poisson, target >= 0 and predictions > 0
      - 1 < p < 2: Compound Poisson-Gamma, target >= 0 and predictions > 0
      - p = 2: Gamma, target > 0 and predictions > 0
      - p > 2: Positive stable (3 is Inverse Gaussian), target > 0 and predictions > 0

    Powers in (0, 1) and negative powers are rejected. The domain is only checked
    for eager dataframes; lazy frames are not validated.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models' predictions.
        power (float, optional): Tweedie power parameter. Determines the compound distribution. Defaults to 1.5.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): DataFrame with one row per id and one column per model, containing the mean Tweedie deviance.

    References:
        [1] https://en.wikipedia.org/wiki/Tweedie_distribution

    """
    if power < 0 or 0 < power < 1:
        raise ValueError(f"Tweedie power must be 0 or >= 1, got {power}.")
    frame = _eager(df)
    if frame is not None and power > 0:
        if power >= 2 and (frame[target_col] <= 0).any():
            raise ValueError(
                f"Power {power} requires all target values to be strictly positive."
            )
        if 1 <= power < 2 and (frame[target_col] < 0).any():
            raise ValueError(
                f"Power {power} requires all target values to be non-negative."
            )
        if any((frame[m] <= 0).any() for m in models):
            raise ValueError(
                "All predictions must be strictly positive for Tweedie deviance."
            )

    def deviance(y, pred):
        if power == 0:
            return (y - pred) ** 2
        if power == 1:
            # y * log(y / mu) is taken as 0 at y == 0, its limit there
            return 2 * (
                nw.when(y > 0).then(y * (y / pred).log()).otherwise(0.0) - y + pred
            )
        if power == 1.5:
            # Rationalize sqrt(y) - sqrt(pred) to avoid cancellation near a perfect fit.
            root = pred**0.5
            diff = (y - pred) / (y**0.5 + root)
            return 4 * (diff / root) * diff
        if power == 2:
            ratio = y / pred
            return 2 * (ratio - ratio.log() - 1)
        if power == 3:
            # Inverse Gaussian: (y - pred)^2 / (y * pred^2).
            relative_error = (y - pred) / pred
            return relative_error * (relative_error / y)
        # every term of the unit deviance carries the factor of 2
        return 2 * (
            y ** (2 - power) / ((1 - power) * (2 - power))
            + pred ** (2 - power) / (2 - power)
            - y * pred ** (1 - power) / (1 - power)
        )

    return Spec(rows=deviance)


@loss.point()
def linex(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    a: float = 1.0,
    *,
    skipna: bool = True,
) -> Spec:
    r"""Linex Loss (Linear Exponential)

    The Linex loss penalizes over- and under-forecasting
    asymmetrically depending on the parameter a.

    ```math
    \mathrm{Linex}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} (e^{a(y_{\tau} - \hat{y}_{\tau})} - a(y_{\tau} - \hat{y}_{\tau}) - 1)
    ```

    - If a > 0, under-forecasting ($y > \hat{y}$) is penalized more.
    - If a < 0, over-forecasting ($\hat{y} > y$) is penalized more.
    - $a\neq0$ is required.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actual values and predictions.
        models (list of str): Columns that identify the models' predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        a (float, optional): Asymmetry parameter. Must be non-zero. Defaults to 1.0.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and one column per model.
    """
    if np.isclose(a, 0.0):
        raise ValueError("Parameter a in Linex loss must be non-zero.")

    def row(y, pred):
        error = (y - pred) * a
        return error.exp() - error - 1

    return Spec(rows=row)
