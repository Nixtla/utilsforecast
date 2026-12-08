"""Loss functions for model evaluation."""

__all__ = [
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

import warnings
from typing import Callable, Dict, List, Optional

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

from ._loss_spec import (
    Spec,
    _external_stacklevel,
    in_sample_mean,
    loss,
    safe_div,
    seasonal_naive,
)


def _get_group_cols(df: IntoDataFrameT, id_col: str, cutoff_col: str) -> list[str]:
    if cutoff_col in df.columns:
        group_cols = [cutoff_col, id_col]
    else:
        group_cols = [id_col]
    return group_cols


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


@loss()
@_base_docstring
def mae(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
    """Mean Absolute Error (MAE)

    MAE measures the relative prediction
    accuracy of a forecasting method by calculating the
    deviation of the prediction and the true
    value at a given time and averages these devations
    over the length of the series."""
    return Spec(rows=lambda y, p: (y - p).abs())


@loss()
@_base_docstring
def mse(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
    """Mean Squared Error (MSE)

    MSE measures the relative prediction
    accuracy of a forecasting method by calculating the
    squared deviation of the prediction and the true
    value at a given time, and averages these devations
    over the length of the series."""
    return Spec(rows=lambda y, p: (y - p) ** 2)


@loss()
@_base_docstring
def rmse(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
    """Root Mean Squared Error (RMSE)

    RMSE measures the relative prediction
    accuracy of a forecasting method by calculating the squared deviation
    of the prediction and the observed value at a given time and
    averages these devations over the length of the series.
    Finally the RMSE will be in the same scale
    as the original time series so its comparison with other
    series is possible only if they share a common scale.
    RMSE has a direct connection to the L2 norm."""
    return Spec(rows=lambda y, p: (y - p) ** 2, combine=lambda g: g["value"].sqrt())


@loss()
@_base_docstring
def bias(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
    """Forecast estimator bias.

    Defined as prediction - actual"""
    return Spec(rows=lambda y, p: p - y)


@loss()
@_base_docstring
def cfe(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
    """
    Cumulative Forecast Error (CFE)

    Total signed forecast error per series. Positive values mean under forecast; negative mean over forecast.
    """
    return Spec(rows=lambda y, p: p - y, agg="sum")


@loss()
@_base_docstring
def pis(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
    """
    Compute the raw Absolute Periods In Stock (PIS) for one or multiple models.

    The PIS metric sums the absolute forecast errors per series without any scaling,
    yielding a scale-dependent measure of bias.
    """
    return Spec(rows=lambda y, p: (p - y).abs(), agg="sum")


@loss(needs_train=True)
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
) -> IntoDataFrameT:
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
        rows=lambda y, p: (p - y).abs(),
        agg="sum",
        scale=in_sample_mean(),
        combine=lambda g: safe_div(g["value"], g.scale, zero_division),
    )


@loss()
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
) -> IntoDataFrameT:
    """Mean Absolute Percentage Error (MAPE)

    MAPE measures the relative prediction
    accuracy of a forecasting method by calculating the percentual deviation
    of the prediction and the observed value at a given time and
    averages these devations over the length of the series.
    The closer to zero an observed value is, the higher penalty MAPE loss
    assigns to the corresponding error."""
    return Spec(rows=lambda y, p: safe_div((y - p).abs(), y.abs(), zero_division))


@loss()
@_base_docstring
def smape(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> IntoDataFrameT:
    """Symmetric Mean Absolute Percentage Error (SMAPE)

    SMAPE measures the relative prediction
    accuracy of a forecasting method by calculating the relative deviation
    of the prediction and the observed value scaled by the sum of the
    absolute values for the prediction and observed value at a
    given time, then averages these devations over the length
    of the series. This allows the SMAPE to have bounds between
    0% and 100% which is desirable compared to normal MAPE that
    may be undetermined when the target is zero."""

    def row(y, p):
        return safe_div((p - y).abs(), p.abs() + y.abs(), zero_division)

    return Spec(rows=row)


@loss(needs_train=True)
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
) -> IntoDataFrameT:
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
        rows=lambda y, p: (y - p).abs(),
        scale=seasonal_naive(lambda y, naive: (y - naive).abs()),
        combine=lambda g: safe_div(g["value"], g.scale, zero_division),
    )


@loss()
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
) -> IntoDataFrameT:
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
    base = nw.from_native(df)[baseline]
    if base.is_null().any() or (base.dtype.is_float() and base.is_nan().any()):
        raise ValueError(f"baseline model ({baseline}) contains NaNs.")
    return Spec(
        rows={
            "err": lambda y, p: (y - p).abs(),
            "base": lambda y, p: (y - nw.col(baseline)).abs(),
        },
        combine=lambda g: safe_div(g["err"], g["base"], zero_division),
    )


@loss()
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
) -> IntoDataFrameT:
    """Normalized Deviation (ND)

    ND measures the relative prediction
    accuracy of a forecasting method by calculating the
    sum of the absolute deviation of the prediction and the true
    value at a given time and dividing it by the sum of the absolute
    value of the ground truth."""
    return Spec(
        rows={"err": lambda y, p: (y - p).abs(), "scale": lambda y, p: y.abs()},
        agg="sum",
        combine=lambda g: safe_div(g["err"], g["scale"], zero_division),
    )


@loss()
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
) -> IntoDataFrameT:
    """Weighted Absolute Percentage Error (WAPE)

    WAPE = sum(|y - ŷ|) / sum(|y|)

    Unlike MAPE, which averages per-point percentage errors, WAPE normalizes
    the total absolute error by the total absolute value of the actuals. This
    makes it robust to zero actuals and gives more weight to higher-volume
    points.

    WAPE is mathematically identical to the Normalized Deviation (`nd`); it is
    also known as wMAPE or the MAD/Mean ratio. It is exposed under the WAPE
    name -- the most common name for this metric in business forecasting -- and
    delegates to `nd`."""
    return Spec(
        rows={"err": lambda y, p: (y - p).abs(), "scale": lambda y, p: y.abs()},
        agg="sum",
        combine=lambda g: safe_div(g["err"], g["scale"], zero_division),
    )


@loss(needs_train=True)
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
) -> IntoDataFrameT:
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
        rows=lambda y, p: (y - p) ** 2,
        scale=seasonal_naive(lambda y, naive: (y - naive) ** 2),
        combine=lambda g: safe_div(g["value"], g.scale, zero_division),
    )


@loss(needs_train=True)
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
) -> IntoDataFrameT:
    return Spec(
        rows=lambda y, p: (y - p) ** 2,
        scale=seasonal_naive(lambda y, naive: (y - naive) ** 2),
        combine=lambda g: safe_div(g["value"].sqrt(), g.scale.sqrt(), zero_division),
    )


rmsse.__doc__ = msse.__doc__.replace(  # type: ignore[union-attr]
    "Mean Squared Scaled Error (MSSE)", "Root Mean Squared Scaled Error (RMSSE)"
)


@loss(input_kind="quantile")
def quantile_loss(
    df: IntoDataFrameT,
    models: Dict[str, str],
    q: float = 0.5,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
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
    return Spec(rows=lambda y, p: _pinball_expr(y, p, q))


@loss(input_kind="quantile", needs_train=True)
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
) -> IntoDataFrameT:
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
        rows=lambda y, p: _pinball_expr(y, p, q),
        scale=seasonal_naive(lambda y, naive: (y - naive).abs()),
        combine=lambda g: safe_div(g["value"], g.scale, zero_division),
    )


@loss(input_kind="quantiles")
def mqloss(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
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


@loss(input_kind="quantiles", needs_train=True)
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
) -> IntoDataFrameT:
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
        scale=seasonal_naive(lambda y, naive: (y - naive).abs()),
        combine=lambda g: safe_div(
            _mean_of_quantiles(g, quantiles), g.scale, zero_division
        ),
        mask="component",
    )


@loss(input_kind="interval")
def coverage(
    df: IntoDataFrameT,
    models: List[str],
    level: int,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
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
    return Spec(rows=lambda y, p: y.is_between(*p))


@loss(input_kind="interval")
def winkler_score(
    df: IntoDataFrameT,
    models: List[str],
    level: int,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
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

    def row(y, p):
        lo, hi = p
        penalty = (
            nw.when(y < lo)
            .then((2 / alpha) * (lo - y))
            .otherwise(nw.when(y > hi).then((2 / alpha) * (y - hi)).otherwise(0.0))
        )
        return hi - lo + penalty

    return Spec(rows=row)


@loss(input_kind="quantile")
def calibration(
    df: IntoDataFrameT,
    models: Dict[str, str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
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
    return Spec(rows=lambda y, p: y <= p)


@loss(input_kind="quantiles")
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
) -> IntoDataFrameT:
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
    quantiles = np.asarray(quantiles)
    return Spec(
        rows={
            "ql": lambda y, p: nw.mean_horizontal(
                *(_pinball_expr(y, c, q) for c, q in zip(p, quantiles))
            ),
            "y": lambda y, p: y.abs(),
        },
        agg="sum",
        combine=lambda g: safe_div(2 * g["ql"], g["y"], zero_division),
    )


@loss()
def tweedie_deviance(
    df: IntoDataFrameT,
    models: List[str],
    power: float = 1.5,
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
) -> IntoDataFrameT:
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
    frame = nw.from_native(df)
    if power >= 2 and (frame[target_col] <= 0).any():
        raise ValueError(
            f"Power {power} requires all target values to be strictly positive."
        )
    if any((frame[m] <= 0).any() for m in models):
        raise ValueError(
            "All predictions must be strictly positive for Tweedie deviance."
        )

    def row(y, p):
        if power == 0:
            return (y - p) ** 2
        if power == 1:
            # y * log(y / mu) is taken as 0 at y == 0, its limit there
            return 2 * (nw.when(y > 0).then(y * (y / p).log()).otherwise(0.0) - y + p)
        if power == 2:
            ratio = y / p
            return 2 * (ratio - ratio.log() - 1)
        # every term of the unit deviance carries the factor of 2
        return 2 * (
            y.clip(0) ** (2 - power) / ((1 - power) * (2 - power))
            + p ** (2 - power) / (2 - power)
            - y * p ** (1 - power) / (1 - power)
        )

    return Spec(rows=row)


@loss()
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
) -> IntoDataFrameT:
    """Linex Loss (Linear Exponential)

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

    def row(y, p):
        error = y - p
        return (error * a).exp() - error * a - 1

    return Spec(rows=row)


def _consecutive_forecast_pairs(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
) -> tuple[nw.DataFrame, nw.DataFrame]:
    """Pair each forecast with its revision from the next cutoff, for the same date.

    For every model column `m`, the pairs hold `m` (the forecast issued at one cutoff)
    and `m_update` (the forecast issued at the next cutoff of the same serie), joined on
    `id_col` and `time_col`, with `cutoff_col` set to the cutoff of the revision. Dates
    covered by only one cutoff are dropped. Also returns every (id, cutoff) in `df`.
    """
    df = nw.from_native(df)
    if cutoff_col not in df.columns:
        raise ValueError(
            f"Forecast volatility compares forecasts across cutoffs, but `df` has no "
            f"'{cutoff_col}' column. Pass cross-validation output."
        )
    cutoffs = (
        df.select(id_col, cutoff_col)
        .unique()
        .with_columns(
            _fcd=nw.col(cutoff_col).rank(method="dense").over(id_col).cast(nw.Int64)
        )
    )
    df = df.join(cutoffs, on=[id_col, cutoff_col])
    _warn_uneven_cutoffs(df, cutoffs, id_col, time_col, cutoff_col)
    target = [target_col] if target_col in df.columns else []
    before = df.select(id_col, time_col, "_fcd", *target, *models)
    update = df.select(
        id_col,
        time_col,
        cutoff_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        *[nw.col(m).alias(f"{m}_update") for m in models],
    )
    pairs = before.join(update, on=[id_col, time_col, "_fcd"])
    if pairs.shape[0] == 0:
        raise ValueError(
            "No target date is forecasted from two consecutive cutoffs, so forecast "
            "volatility is undefined. Run cross-validation with more than one window "
            "and a `step_size` smaller than the horizon."
        )
    return pairs, cutoffs.select(cutoff_col, id_col)


def _warn_uneven_cutoffs(
    df: nw.DataFrame, cutoffs: nw.DataFrame, id_col: str, time_col: str, cutoff_col: str
) -> None:
    """Warn about series with a revision spanning more steps than the usual one in `df`.

    A step is the number of forecast periods between consecutive cutoffs of a serie.
    The usual step is the most common one (the smallest on ties), so a window that
    lost a row is not mistaken for the spacing. A single gap in a run where every
    serie shares it cannot be detected.
    """
    following = cutoffs.select(
        id_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        nw.col(cutoff_col).alias("_next_cutoff"),
    )
    steps = (
        cutoffs.join(following, on=[id_col, "_fcd"])
        .join(df.select(id_col, time_col, cutoff_col), on=[id_col, cutoff_col])
        .filter(nw.col(time_col) <= nw.col("_next_cutoff"))
        .group_by(id_col, "_fcd")
        .agg(nw.col(time_col).count().alias("_step"))
    )
    if steps.shape[0] == 0:
        return
    usual = (
        steps["_step"].value_counts().sort("count", "_step", descending=[True, False])
    )["_step"][0]
    gaps = steps.filter(nw.col("_step") > usual).select(id_col).unique().sort(id_col)
    if gaps.shape[0] > 0:
        uneven = gaps[id_col].to_list()
        warnings.warn(
            f"Cutoffs are not evenly spaced for {len(uneven)} series (e.g. "
            f"{uneven[:3]}), so some revisions span more than one step. Each forecast "
            "is compared with the next available cutoff on the dates both forecast.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _per_quantile(quantiles):
    """One pinball component per quantile, named q0, q1, ..."""
    return {
        f"q{i}": (lambda y, p, i=i, q=q: _pinball_expr(y, p[i], q))
        for i, q in enumerate(np.asarray(quantiles))
    }


def _mean_of_quantiles(g, quantiles):
    return nw.mean_horizontal(*(g[f"q{i}"] for i in range(len(quantiles))))


def _pinball_expr(target: nw.Expr, pred: nw.Expr, q: float) -> nw.Expr:
    error = target - pred
    return nw.max_horizontal((q * error).alias("a"), ((q - 1) * error).alias("b"))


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
) -> IntoDataFrameT:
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
    quantiles = np.asarray(quantiles)

    def ev(y, p):
        before, update = p
        return sum(
            _pinball_expr(u, b, q) - _pinball_expr(y, b, q) + _pinball_expr(y, u, q)
            for b, u, q in zip(before, update, quantiles)
        ) / len(quantiles)

    def combine(g):
        # sum of |y| over the serie's pairs, split evenly across its scored cutoffs
        n_scored = (g.n > 0).cast(nw.Int64).sum().over(id_col)
        return g["ev"] / (g["abs_y"].sum().over(id_col) / n_scored)

    return Spec(
        rows={"ev": ev, "abs_y": lambda y, p: y.abs()},
        agg="sum",
        combine=combine,
    )


@loss(revision=True, uses_target=False)
def forecast_percentage_change(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = None,
) -> IntoDataFrameT:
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

    def row(y, p):
        before, update = p
        den = update.abs() + before.abs()
        return safe_div(200 * (update - before).abs(), den, zero_division)

    return Spec(rows=row)
