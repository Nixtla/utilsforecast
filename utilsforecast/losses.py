# ruff: noqa: ARG001
"""Loss functions for model evaluation."""

__all__ = [
    "loss",
    "Spec",
    "ScaleContext",
    "LossMeta",
    "loss_meta",
    "safe_div",
    "seasonal_naive",
    "in_sample_mean",
    "mae",
    "mse",
    "rmse",
    "bias",
    "cfe",
    "pis",
    "spis",
    "mape",
    "wape",
    "smape",
    "mase",
    "rmae",
    "nd",
    "msse",
    "rmsse",
    "masc",
    "rmssc",
    "quantile_loss",
    "scaled_quantile_loss",
    "mqloss",
    "scaled_mqloss",
    "coverage",
    "winkler_score",
    "calibration",
    "scaled_crps",
    "tweedie_deviance",
    "linex",
    "excess_volatility",
    "forecast_percentage_change",
]

from typing import Any, Callable, Dict, List, Literal, Optional

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

from ._loss_spec import (
    LossMeta,
    ScaleContext,
    Spec,
    _get_group_cols,  # noqa: F401  # kept importable from this module
    in_sample_mean,
    loss,
    loss_meta,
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
        models (list of str): Columns that identify the models predictions.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.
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
    """Mean Absolute Error (MAE)

    MAE measures the relative prediction
    accuracy of a forecasting method by calculating the
    deviation of the prediction and the true
    value at a given time and averages these devations
    over the length of the series."""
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
    """Mean Squared Error (MSE)

    MSE measures the relative prediction
    accuracy of a forecasting method by calculating the
    squared deviation of the prediction and the true
    value at a given time, and averages these devations
    over the length of the series."""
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
    """Root Mean Squared Error (RMSE)

    RMSE measures the relative prediction
    accuracy of a forecasting method by calculating the squared deviation
    of the prediction and the observed value at a given time and
    averages these devations over the length of the series.
    Finally the RMSE will be in the same scale
    as the original time series so its comparison with other
    series is possible only if they share a common scale.
    RMSE has a direct connection to the L2 norm."""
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
    """Forecast estimator bias.

    Defined as prediction - actual"""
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
    """
    Cumulative Forecast Error (CFE)

    Total signed forecast error per series. Positive values mean under forecast; negative mean over forecast.
    """
    return Spec(rows=lambda y, pred: pred - y, agg="sum")


@loss.point()
@_base_docstring
def pis(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    """
    Compute the raw Absolute Periods In Stock (PIS) for one or multiple models.

    The PIS metric sums the absolute forecast errors per series without any scaling,
    yielding a scale-dependent measure of bias.
    """
    return Spec(rows=_abs_error, agg="sum")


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
) -> Spec:
    """
    Compute the scaled Absolute Periods In Stock (sAPIS) for one or multiple models.

    The sPIS metric scales the sum of absolute forecast errors by the mean in-sample demand,
    yielding a scale-independent bias measure that can be aggregated across series.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.
    """
    return Spec(
        rows=_abs_error,
        agg="sum",
        scale=in_sample_mean(),
        combine=_scaled(zero_division),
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
    """Mean Absolute Percentage Error (MAPE)

    MAPE measures the relative prediction
    accuracy of a forecasting method by calculating the percentual deviation
    of the prediction and the observed value at a given time and
    averages these devations over the length of the series.
    The closer to zero an observed value is, the higher penalty MAPE loss
    assigns to the corresponding error."""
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
    """Symmetric Mean Absolute Percentage Error (SMAPE)

    SMAPE measures the relative prediction
    accuracy of a forecasting method by calculating the relative deviation
    of the prediction and the observed value scaled by the sum of the
    absolute values for the prediction and observed value at a
    given time, then averages these devations over the length
    of the series. This allows the SMAPE to have bounds between
    0% and 100% which is desirable compared to normal MAPE that
    may be undetermined when the target is zero."""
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
    """Mean Absolute Scaled Error (MASE)

    MASE measures the relative prediction
    accuracy of a forecasting method by comparinng the mean absolute errors
    of the prediction and the observed value against the mean
    absolute errors of the seasonal naive model.
    The MASE partially composed the Overall Weighted Average (OWA),
    used in the M4 Competition.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """Relative Mean Absolute Error (RMAE)

    Calculates the RAME between two sets of forecasts (from two different forecasting methods).
    A number smaller than one implies that the forecast in the
    numerator is better than the forecast in the denominator.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        baseline (str): Column that identifies the baseline model predictions.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.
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
    """Normalized Deviation (ND)

    ND measures the relative prediction
    accuracy of a forecasting method by calculating the
    sum of the absolute deviation of the prediction and the true
    value at a given time and dividing it by the sum of the absolute
    value of the ground truth."""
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
    """Weighted Absolute Percentage Error (WAPE)

    WAPE = sum(|y - ŷ|) / sum(|y|)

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
    """Mean Squared Scaled Error (MSSE)

    MSSE measures the relative prediction
    accuracy of a forecasting method by comparinng the mean squared errors
    of the prediction and the observed value against the mean
    squared errors of the seasonal naive model.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """Root Mean Squared Scaled Error (RMSSE)

    MSSE measures the relative prediction
    accuracy of a forecasting method by comparinng the mean squared errors
    of the prediction and the observed value against the mean
    squared errors of the seasonal naive model.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpp3/accuracy.html
    """
    return Spec(
        rows=_squared_error,
        scale=seasonal_naive(_squared_error, seasonality),
        # sqrt the ratio, not the zero_division fill: that is used as-is
        combine=lambda g: safe_div(g["value"].sqrt(), g.scale.sqrt(), zero_division),
    )


@loss.volatility(needs_train=True, uses_target=False)
def masc(
    df: IntoDataFrameT,
    models: List[str],
    seasonality: int,
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    scale_origin: Literal["previous", "current"] = "previous",
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    """Mean Absolute Scaled Change (MASC)

    Compares the forecasts for the same dates from consecutive cutoffs: for a
    forecast $\\hat{y}_{t+i|t-1}$ and its revision $\\hat{y}_{t+i|t}$ from the
    next cutoff, over the dates both forecast ($h-1$ with a step size of one),

    $MASC = \\frac{\\frac{1}{h-1} \\sum_{i=1}^{h-1} |\\hat{y}_{t+i|t} - \\hat{y}_{t+i|t-1}|}{\\frac{1}{T-m} \\sum_{j=m+1}^{T} |y_j - y_{j-m}|}$,

    where the denominator is the in-sample mean absolute error of the seasonal naive forecast
    on the history up to the cutoff picked by `scale_origin`, with $T$ its last
    time and $m$ = `seasonality`. The two papers that define it differ in the scale:

    - Godahewa et al. [1]: `seasonality=m` and `scale_origin="previous"`
      (history up to $t-1$, the cutoff of the forecast being revised).
    - The same with `scale_origin="current"` scales by the history up to
      $t$, the convention of the RMSSC of Van Belle et al. (see `rmssc`).

    Each row scores the revisions made at one cutoff, so the first cutoff of each
    serie is null and averaging a serie's rows gives the mean over its pairs of
    origins, as in [1]. A zero scale or a serie missing from `train_df` gives null.
    A missing cutoff is skipped, comparing with the next one on the same dates,
    with a warning.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns that identify the models predictions.
        seasonality (int): Lag of the naive forecast in the scale;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id, times and actual values,
            holding the history up to every cutoff: the whole series, or one window per cutoff
            with a `cutoff_col` column.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        scale_origin (str, optional): Which history defines the scale: "previous" (up to the
            cutoff of the forecast being revised) or "current" (up to the cutoff of the revision).
            Defaults to "previous".
        zero_division (float, optional): Value for a zero scale. Defaults to None (null).

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each serie is null.

    References:
        [1] Godahewa et al. (2025), "On forecast stability", International Journal of
        Forecasting 41(4), eqs. 10-11. https://doi.org/10.1016/j.ijforecast.2025.01.006
    """
    return Spec(
        rows=lambda _, pred: _abs_error(*pred),
        scale=seasonal_naive(_abs_error, seasonality, origin=scale_origin),
        combine=_scaled(zero_division),
    )


@loss.volatility(needs_train=True, uses_target=False)
def rmssc(
    df: IntoDataFrameT,
    models: List[str],
    seasonality: int,
    train_df: IntoDataFrameT,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    time_col: str = "ds",
    *,
    scale_origin: Literal["previous", "current"] = "previous",
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> Spec:
    """Root Mean Squared Scaled Change (RMSSC)

    Compares the forecasts for the same dates from consecutive cutoffs: for a
    forecast $\\hat{y}_{t+i|t-1}$ and its revision $\\hat{y}_{t+i|t}$ from the
    next cutoff, over the dates both forecast ($h-1$ with a step size of one),

    $RMSSC = \\sqrt{\\frac{\\frac{1}{h-1} \\sum_{i=1}^{h-1} (\\hat{y}_{t+i|t} - \\hat{y}_{t+i|t-1})^2}{\\frac{1}{T-m} \\sum_{j=m+1}^{T} (y_j - y_{j-m})^2}}$,

    where the denominator is the in-sample mean squared error of the seasonal naive forecast
    on the history up to the cutoff picked by `scale_origin`, with $T$ its last
    time and $m$ = `seasonality`. The two papers that define it differ in the scale:

    - Godahewa et al. [1]: `seasonality=m` and `scale_origin="previous"`
      (history up to $t-1$, the cutoff of the forecast being revised).
    - Van Belle et al. [2], as restated by Caljon et al. [3]: `seasonality=1` and
      `scale_origin="current"` (history up to $t$, the cutoff of the revision).

    Each row scores the revisions made at one cutoff, so the first cutoff of each
    serie is null and averaging a serie's rows gives the mean over its pairs of
    origins, as in [1]. A zero scale or a serie missing from `train_df` gives null.
    A missing cutoff is skipped, comparing with the next one on the same dates,
    with a warning.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns that identify the models predictions.
        seasonality (int): Lag of the naive forecast in the scale;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id, times and actual values,
            holding the history up to every cutoff: the whole series, or one window per cutoff
            with a `cutoff_col` column.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        scale_origin (str, optional): Which history defines the scale: "previous" (up to the
            cutoff of the forecast being revised) or "current" (up to the cutoff of the revision).
            Defaults to "previous".
        zero_division (float, optional): Value for a zero scale. Defaults to None (null).

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each serie is null.

    References:
        [1] Godahewa et al. (2025), "On forecast stability", International Journal of
        Forecasting 41(4), eqs. 10-11. https://doi.org/10.1016/j.ijforecast.2025.01.006
        [2] Van Belle, Crevits & Verbeke (2023), "Improving forecast stability using
        deep learning", International Journal of Forecasting 39(3).
        https://doi.org/10.1016/j.ijforecast.2022.06.007
        [3] Caljon et al. (2025), eq. RMSSC with $T=t$. https://arxiv.org/abs/2409.18267
    """
    return Spec(
        rows=lambda _, pred: _squared_error(*pred),
        scale=seasonal_naive(_squared_error, seasonality, origin=scale_origin),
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
    """Quantile Loss (QL)

    QL measures the deviation of a quantile forecast.
    By weighting the absolute deviation in a non symmetric way, the
    loss pays more attention to under or over estimation.
    A common value for q is 0.5 for the deviation from the median.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to str): Mapping from model name to the model predictions for the specified quantile.
        q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.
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
    """Scaled Quantile Loss (SQL)

    SQL measures the deviation of a quantile forecast scaled by
    the mean absolute errors of the seasonal naive model.
    By weighting the absolute deviation in a non symmetric way, the
    loss pays more attention to under or over estimation.
    A common value for q is 0.5 for the deviation from the median.
    This was the official measure used in the M5 Uncertainty competition
    with seasonality = 1.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to str): Mapping from model name to the model predictions for the specified quantile.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """Multi-Quantile loss (MQL)

    MQL calculates the average multi-quantile Loss for
    a given set of quantiles, based on the absolute
    difference between predicted quantiles and observed values.

    The limit behavior of MQL allows to measure the accuracy
    of a full predictive distribution with
    the continuous ranked probability score (CRPS). This can be achieved
    through a numerical integration technique, that discretizes the quantiles
    and treats the CRPS integral with a left Riemann approximation, averaging over
    uniformly distanced quantiles.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """Scaled Multi-Quantile loss (SMQL)

    SMQL calculates the average multi-quantile Loss for
    a given set of quantiles, based on the absolute
    difference between predicted quantiles and observed values
    scaled by the mean absolute errors of the seasonal naive model.
    The limit behavior of MQL allows to measure the accuracy
    of a full predictive distribution with
    the continuous ranked probability score (CRPS). This can be achieved
    through a numerical integration technique, that discretizes the quantiles
    and treats the CRPS integral with a left Riemann approximation, averaging over
    uniformly distanced quantiles.
    This was the official measure used in the M5 Uncertainty competition
    with seasonality = 1.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
        models (list of str): Columns that identify the models predictions.
        level (int): Confidence level used for intervals.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """Winkler Score

    The Winkler score evaluates a prediction interval by rewarding narrow
    intervals and penalizing observations that fall outside them. For a
    100(1-alpha)% prediction interval [lo, hi] and an observation y, with
    alpha = 1 - level/100, it is defined as:

    - The interval width (hi - lo), if the observation lies within the interval
      (between lo and hi, inclusive).
    - (hi - lo) + (2/alpha)(lo - y), if the observation lies below the interval.
    - (hi - lo) + (2/alpha)(y - hi), if the observation lies above the interval.

    Lower scores are better. Intervals that are both narrow and well calibrated
    are rewarded, while observations outside the interval incur on a penalty.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        level (int): Confidence level used for intervals. Must satisfy 0 < level < 100.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpppy/05-toolbox.html#winkler-score
        [2] Winkler, R. L. (1972). A decision-theoretic approach to interval estimation.
    """
    if level <= 0 or level >= 100:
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
    Fraction of y that is lower than the model's predictions.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to str): Mapping from model name to the model predictions.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """Scaled Continues Ranked Probability Score

    Calculates a scaled variation of the CRPS, as proposed by Rangapuram (2021),
    to measure the accuracy of predicted quantiles `y_hat` compared to the observation `y`.
    This metric averages percentual weighted absolute deviations as
    defined by the quantile losses.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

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
    """
    Compute the Tweedie deviance loss for one or multiple models, grouped by an identifier.

    Each group's deviance is calculated using the mean_tweedie_deviance function, which
    measures the deviation between actual and predicted values under the Tweedie distribution.

    The `power` parameter defines the specific compound distribution:
      - 1: Poisson
      - (1, 2): Compound Poisson-Gamma
      - 2: Gamma
      - >2: Inverse Gaussian

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        power (float, optional): Tweedie power parameter. Determines the compound distribution. Defaults to 1.5.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: DataFrame with one row per id and one column per model, containing the mean Tweedie deviance.

    References:
        [1] https://en.wikipedia.org/wiki/Tweedie_distribution

    """
    if power < 0:
        raise ValueError("Power must be non-negative.")
    frame = _eager(df)
    if frame is not None:
        if power >= 2 and (frame[target_col] <= 0).any():
            raise ValueError(
                f"Power {power} requires all target values to be strictly positive."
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
        if power == 2:
            ratio = y / pred
            return 2 * (ratio - ratio.log() - 1)
        # every term of the unit deviance carries the factor of 2
        return 2 * (
            y.clip(0) ** (2 - power) / ((1 - power) * (2 - power))
            + pred ** (2 - power) / (2 - power)
            - y * pred ** (1 - power) / (1 - power)
        )

    return Spec(rows=deviance)


@loss.point()
@_base_docstring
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

    - If a > 0, under-forecasting ($y > \hat{y}$) is penalized more.
    - If a < 0, over-forecasting ($\hat{y} > y$) is penalized more.
    - a must not be 0.

    Args:
        a (float, optional): Asymmetry parameter. Must be non-zero. Defaults to 1.0.
    """
    if np.isclose(a, 0.0):
        raise ValueError("Parameter a in Linex loss must be non-zero.")

    def row(y, pred):
        error = (y - pred) * a
        return error.exp() - error - 1

    return Spec(rows=row)


@loss(input_kind="quantiles", revision=True)
def excess_volatility(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> Spec:
    """Scaled Excess Volatility (sEV)

    Measures harmful forecast volatility across consecutive cutoffs. When forecast
    windows overlap, the same target date is forecasted from several cutoffs. Each
    revision is charged for how far it moves the forecast (revision cost) and credited
    for the accuracy it buys, so only revisions that move away from the truth, or
    overshoot it, are penalized.

    For a forecast $\\hat{y}_1$ and its revision $\\hat{y}_2$ from the next cutoff:
    $EV = QL(\\hat{y}_2, \\hat{y}_1) - (QL(y, \\hat{y}_1) - QL(y, \\hat{y}_2))$,
    averaged over `quantiles`. Values above 0 mean the revisions cost more than the
    accuracy they bought.

    Each row sums the EV of the revisions made at one cutoff and divides it by a
    per-serie scale, $\\sum |y|$ over the serie's pairs over its number of scored
    cutoffs, so a serie's rows average to its sEV, $\\sum EV / \\sum |y|$. The scale
    uses $|y|$ from all of the serie's scored cutoffs, later ones included, so a single
    row is not a standalone score. A serie whose $\\sum |y|$ is 0 is null. Averaging
    across series weights them equally, unlike the pooled sEV of [1]. A missing
    cutoff is skipped, comparing with the next one on the same dates, with a warning.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each serie is null.

    References:
        [1] https://openreview.net/forum?id=dXdycy7WCX
    """
    qs = np.asarray(quantiles)

    def ev(y, pred):
        before, update = pred
        return sum(
            _pinball(u, b, q) - _pinball(y, b, q) + _pinball(y, u, q)
            for b, u, q in zip(before, update, qs)
        ) / len(qs)

    def combine(g):
        # sum of |y| over the serie's pairs, split evenly across its scored cutoffs
        n_scored = (g.n > 0).cast(nw.Int64).sum().over(id_col)
        scale = g["abs_y"].sum().over(id_col) / n_scored
        # a serie with no |y| to scale by has no defined sEV
        return safe_div(g["ev"], scale, None)

    return Spec(
        rows={"ev": ev, "abs_y": lambda y, _: y.abs()},
        agg="sum",
        combine=combine,
    )


@loss.volatility(uses_target=False)
def forecast_percentage_change(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = 0.0,  # 0/0: prediction equals target
) -> Spec:
    """Symmetric Forecast Percentage Change (sFPC)

    Measures the relative change of the forecasts across consecutive cutoffs. When
    forecast windows overlap, the same target date is forecasted from several
    cutoffs. For a forecast $\\hat{y}_1$ and its revision $\\hat{y}_2$ from the next
    cutoff, sFPC averages $200 |\\hat{y}_2 - \\hat{y}_1| / (|\\hat{y}_1| + |\\hat{y}_2|)$
    over the pairs revised at each cutoff. Unlike `excess_volatility`, every revision
    is penalized, even the ones that improve accuracy, so the two are best read
    together. A missing cutoff is skipped, comparing with the next one on the same
    dates, with a warning.

    Each row is the mean over that cutoff's valid pairs, so averaging a serie's rows
    matches the paper's per-serie sFPC only when every cutoff has the same number of
    valid pairs, not when NaNs or missing cutoffs drop some.

    To evaluate a probabilistic forecast pass the median column, since the outer
    quantiles are expected to shift inward as the uncertainty shrinks.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each serie is null.

    References:
        [1] https://openreview.net/forum?id=dXdycy7WCX
    """

    def change(y, pred):
        before, update = pred
        den = update.abs() + before.abs()
        return safe_div(200 * (update - before).abs(), den, zero_division)

    return Spec(rows=change)
