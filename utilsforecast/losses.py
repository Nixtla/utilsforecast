"""Loss functions for model evaluation."""

__all__ = [
    "BaseLoss",
    "PointLoss",
    "SingleQuantileLoss",
    "MultiQuantileLoss",
    "IntervalLoss",
    "SeasonalNaiveScale",
    "InSampleMeanScale",
    "RevisionMixin",
    "safe_div",
    "MAE",
    "MSE",
    "RMSE",
    "Bias",
    "CFE",
    "PIS",
    "SPIS",
    "MAPE",
    "SMAPE",
    "MASE",
    "RMAE",
    "ND",
    "WAPE",
    "MSSE",
    "RMSSE",
    "QuantileLoss",
    "ScaledQuantileLoss",
    "MQLoss",
    "ScaledMQLoss",
    "Coverage",
    "WinklerScore",
    "Calibration",
    "ScaledCRPS",
    "TweedieDeviance",
    "Linex",
    "ExcessVolatility",
    "ForecastPercentageChange",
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

from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

from ._loss_base import (
    BaseLoss,
    InSampleMeanScale,
    IntervalLoss,
    MultiQuantileLoss,
    PointLoss,
    RevisionMixin,
    SeasonalNaiveScale,
    SingleQuantileLoss,
    _consecutive_forecast_pairs,  # noqa: F401
    _get_group_cols,  # noqa: F401
    safe_div,
)

_F = TypeVar("_F", bound=Callable[..., Any])


def _zero_to_nan(series):
    return nw.when(series == 0).then(float("nan")).otherwise(series)


def _for_loss(cls: type[BaseLoss]) -> Callable[[_F], _F]:
    """Tag a functional wrapper with its `BaseLoss` class for `evaluate()`."""

    def deco(fn: _F) -> _F:
        setattr(fn, "_loss_cls", cls)
        return fn

    return deco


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


def _pinball_expr(target: nw.Expr, pred: nw.Expr, q: float) -> nw.Expr:
    error = target - pred
    return nw.max_horizontal((q * error).alias("a"), ((q - 1) * error).alias("b"))


# ---------------------------------------------------------------------------
# Concrete Loss Classes
# ---------------------------------------------------------------------------


class MAE(PointLoss):
    name = "mae"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return (y - pred).abs()


class MSE(PointLoss):
    name = "mse"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return (y - pred) ** 2


class RMSE(MSE):
    name = "rmse"

    def _combine(self, g, *, zero_division, id_col):  # noqa: ARG002
        return g["value"].sqrt()


class Bias(PointLoss):
    name = "bias"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return pred - y


class CFE(PointLoss):
    name = "cfe"
    agg = "sum"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return pred - y


class PIS(PointLoss):
    name = "pis"
    agg = "sum"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return (pred - y).abs()


class SPIS(InSampleMeanScale, PIS):
    name = "spis"


class MAPE(PointLoss):
    name = "mape"
    supports_zero_division = True

    def _expr(self, y, pred, *, zero_division=None):
        return safe_div((y - pred).abs(), y.abs(), zero_division)


class SMAPE(PointLoss):
    name = "smape"
    supports_zero_division = True
    default_zero_division = 0.0

    def _expr(self, y, pred, *, zero_division=None):
        return safe_div((pred - y).abs(), pred.abs() + y.abs(), zero_division)


class MASE(SeasonalNaiveScale, MAE):
    name = "mase"


class MSSE(SeasonalNaiveScale, MSE):
    name = "msse"


class RMSSE(MSSE):
    name = "rmsse"

    def _combine(self, g, *, zero_division, id_col):  # noqa: ARG002
        # sqrt the ratio, not the zero_division fill: that is used as-is
        return safe_div(g["value"].sqrt(), g.scale.sqrt(), zero_division)


class RMAE(PointLoss):
    name = "rmae"
    supports_zero_division = True

    def __init__(self, baseline: str, **kwargs: Any) -> None:
        self.baseline = baseline
        super().__init__(**kwargs)

    @property
    def eval_name(self) -> str:
        return f"{self.name}_{self.baseline}"

    def _repr_params(self) -> dict[str, Any]:
        return {"baseline": self.baseline}

    def _extra_input_cols(self) -> list[str]:
        return [self.baseline]

    def _validate(self, frame, outputs, *, target_col):  # noqa: ARG002
        if frame[self.baseline].is_null().any():
            raise ValueError(f"baseline model ({self.baseline}) contains NaNs.")

    def _row_exprs(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return {
            "num": (y - pred).abs(),
            "den": (y - nw.col(self.baseline)).abs(),
        }

    def _combine(self, g, *, zero_division, id_col):  # noqa: ARG002
        return safe_div(g["num"], g["den"], zero_division)


class ND(PointLoss):
    name = "nd"
    agg = "sum"
    supports_zero_division = True

    def _row_exprs(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return {"num": (y - pred).abs(), "den": y.abs()}

    def _combine(self, g, *, zero_division, id_col):  # noqa: ARG002
        return safe_div(g["num"], g["den"], zero_division)


class WAPE(ND):
    name = "wape"


class QuantileLoss(SingleQuantileLoss):
    name = "quantile_loss"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return _pinball_expr(y, pred, self.q)


class ScaledQuantileLoss(SeasonalNaiveScale, QuantileLoss):
    name = "scaled_quantile_loss"

    def __init__(
        self,
        seasonality: int,
        q: float = 0.5,
        *,
        skipna: bool = True,
        zero_division: Any = None,
    ) -> None:
        super().__init__(
            seasonality=seasonality,
            q=q,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _scale_expr(self, y, naive):
        return (y - naive).abs()


class MQLoss(MultiQuantileLoss):
    name = "mqloss"
    mask_by_component = True

    def _row_exprs(self, y, pred, *, zero_division=None):  # noqa: ARG002
        assert self.quantiles is not None
        return {
            f"q{i}": _pinball_expr(y, p, q)
            for i, (p, q) in enumerate(zip(pred, self.quantiles))
        }

    def _combine(self, g, *, zero_division, id_col):  # noqa: ARG002
        assert self.quantiles is not None
        return nw.mean_horizontal(*(g[f"q{i}"] for i in range(len(self.quantiles))))


class ScaledMQLoss(SeasonalNaiveScale, MQLoss):
    name = "scaled_mqloss"

    def __init__(
        self,
        seasonality: int,
        quantiles: Optional[Sequence[float]] = None,
        *,
        skipna: bool = True,
        zero_division: Any = None,
    ) -> None:
        super().__init__(
            seasonality=seasonality,
            quantiles=quantiles,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _scale_expr(self, y, naive):
        return (y - naive).abs()

    def _combine(self, g, *, zero_division, id_col):
        mean_ql = MQLoss._combine(self, g, zero_division=zero_division, id_col=id_col)
        return safe_div(mean_ql, g.scale, zero_division)


class Coverage(IntervalLoss):
    name = "coverage"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        lo, hi = pred
        return y.is_between(lo, hi).cast(nw.Float64)


class WinklerScore(IntervalLoss):
    name = "winkler_score"

    def _validate_level(self, level: int) -> None:
        if level <= 0 or level >= 100:
            raise ValueError(f"`level` must satisfy 0 < level < 100, but got {level}.")

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        assert self.level is not None
        lo, hi = pred
        alpha = (100 - self.level) / 100
        penalty = (
            nw.when(y < lo)
            .then((2 / alpha) * (lo - y))
            .otherwise(nw.when(y > hi).then((2 / alpha) * (y - hi)).otherwise(0.0))
        )
        return hi - lo + penalty


class Calibration(SingleQuantileLoss):
    name = "calibration"

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        return (y <= pred).cast(nw.Float64)


class ScaledCRPS(MultiQuantileLoss):
    name = "scaled_crps"
    agg = "sum"
    supports_zero_division = True

    def _row_exprs(self, y, pred, *, zero_division=None):  # noqa: ARG002
        assert self.quantiles is not None
        losses = [_pinball_expr(y, p, q) for p, q in zip(pred, self.quantiles)]
        return {"ql": nw.mean_horizontal(*losses), "y": y.abs()}

    def _combine(self, g, *, zero_division, id_col):  # noqa: ARG002
        return safe_div(2 * g["ql"], g["y"], zero_division)


class TweedieDeviance(PointLoss):
    name = "tweedie_deviance"

    def __init__(self, power: float = 1.5, **kwargs: Any) -> None:
        if power < 0:
            raise ValueError("Power must be non-negative.")
        self.power = power
        super().__init__(**kwargs)

    def _repr_params(self) -> dict[str, Any]:
        return {"power": self.power} if self.power != 1.5 else {}

    def _validate(self, frame, outputs, *, target_col):
        if self.power >= 2 and (frame[target_col] <= 0).any():
            raise ValueError(
                f"Power {self.power} requires all target values to be strictly positive."
            )
        if any(
            (frame[c] <= 0).any() for pred_cols in outputs.values() for c in pred_cols
        ):
            raise ValueError(
                "All predictions must be strictly positive for Tweedie deviance."
            )

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        p = self.power
        if p == 0:
            return (y - pred) ** 2
        if p == 1:
            return 2 * (
                nw.when(y > 0).then(y * (y / pred).log()).otherwise(0.0) - y + pred
            )
        if p == 2:
            ratio = y / pred
            return 2 * (ratio - ratio.log() - 1)
        return 2 * (
            y.clip(0) ** (2 - p) / ((1 - p) * (2 - p))
            + pred ** (2 - p) / (2 - p)
            - y * pred ** (1 - p) / (1 - p)
        )


class Linex(PointLoss):
    name = "linex"

    def __init__(self, a: float = 1.0, **kwargs: Any) -> None:
        if np.isclose(a, 0.0):
            raise ValueError("Parameter a in Linex loss must be non-zero.")
        self.a = a
        super().__init__(**kwargs)

    def _repr_params(self) -> dict[str, Any]:
        return {"a": self.a} if self.a != 1.0 else {}

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        error = (y - pred) * self.a
        return error.exp() - error - 1


class ExcessVolatility(RevisionMixin, MultiQuantileLoss):
    name = "excess_volatility"
    agg = "sum"
    supports_zero_division = True

    def _row_exprs(self, y, pred, *, zero_division=None):  # noqa: ARG002
        assert self.quantiles is not None
        before, update = pred
        ev = sum(
            _pinball_expr(u, b, q) - _pinball_expr(y, b, q) + _pinball_expr(y, u, q)
            for b, u, q in zip(before, update, self.quantiles)
        ) / len(self.quantiles)
        return {"ev": ev, "abs_y": y.abs()}

    def _combine(self, g, *, zero_division, id_col):
        # sum of |y| over the serie's pairs, split evenly across its scored cutoffs
        n_scored = (g.n > 0).cast(nw.Int64).sum().over(id_col)
        scale = g["abs_y"].sum().over(id_col) / n_scored
        return safe_div(g["ev"], scale, zero_division)


class ForecastPercentageChange(RevisionMixin, PointLoss):
    name = "forecast_percentage_change"
    uses_target = False
    supports_zero_division = True
    default_zero_division = 0.0

    def _expr(self, y, pred, *, zero_division=None):  # noqa: ARG002
        before, update = pred
        return safe_div(
            200 * (update - before).abs(),
            update.abs() + before.abs(),
            zero_division,
        )


# ---------------------------------------------------------------------------
# Functional Wrappers (backward-compatible signatures)
# ---------------------------------------------------------------------------


@_for_loss(MAE)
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
    return MAE(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(MSE)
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
    return MSE(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(RMSE)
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
    return RMSE(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(Bias)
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
    return Bias(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(CFE)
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
    return CFE(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(PIS)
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
    return PIS(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(SPIS)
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
    return SPIS(skipna=skipna, zero_division=zero_division)(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
        train_df=train_df,
    )


@_for_loss(MAPE)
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
    return MAPE(skipna=skipna, zero_division=zero_division)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(SMAPE)
@_base_docstring
def smape(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = 0.0,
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
    return SMAPE(skipna=skipna, zero_division=zero_division)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(MASE)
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
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://robjhyndman.com/papers/mase.pdf
    """
    return MASE(seasonality=seasonality, skipna=skipna, zero_division=zero_division)(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
        train_df=train_df,
    )


@_for_loss(RMAE)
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
    return RMAE(baseline=baseline, skipna=skipna, zero_division=zero_division)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(ND)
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
    return ND(skipna=skipna, zero_division=zero_division)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(WAPE)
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
    name, the most common name for this metric in business forecasting."""
    return WAPE(skipna=skipna, zero_division=zero_division)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(MSSE)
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
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpp3/accuracy.html
    """
    return MSSE(seasonality=seasonality, skipna=skipna, zero_division=zero_division)(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
        train_df=train_df,
    )


@_for_loss(RMSSE)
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
    """Root Mean Squared Scaled Error (RMSSE)

    RMSSE measures the relative prediction
    accuracy of a forecasting method by comparinng the root mean squared errors
    of the prediction and the observed value against the root mean
    squared errors of the seasonal naive model.

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
        models (list of str): Columns that identify the models predictions.
        seasonality (int): Main frequency of the time series;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://otexts.com/fpp3/accuracy.html
    """
    return RMSSE(seasonality=seasonality, skipna=skipna, zero_division=zero_division)(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
        train_df=train_df,
    )


@_for_loss(QuantileLoss)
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
    return QuantileLoss(q=q, skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(ScaledQuantileLoss)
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
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values.
        q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://www.sciencedirect.com/science/article/pii/S0169207021001722
    """
    return ScaledQuantileLoss(
        seasonality=seasonality, q=q, skipna=skipna, zero_division=zero_division
    )(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
        train_df=train_df,
    )


@_for_loss(MQLoss)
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
    return MQLoss(quantiles=quantiles, skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(ScaledMQLoss)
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
        train_df (pandas or polars DataFrame): Training dataframe with id and actual values.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.

    References:
        [1] https://www.sciencedirect.com/science/article/pii/S0169207021001722
    """
    return ScaledMQLoss(
        seasonality=seasonality,
        quantiles=quantiles,
        skipna=skipna,
        zero_division=zero_division,
    )(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
        train_df=train_df,
    )


@_for_loss(Coverage)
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
    return Coverage(level=level, skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(WinklerScore)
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
    return WinklerScore(level=level, skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(Calibration)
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
    return Calibration(skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(ScaledCRPS)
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
    return ScaledCRPS(quantiles=quantiles, skipna=skipna, zero_division=zero_division)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(TweedieDeviance)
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
    return TweedieDeviance(power=power, skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(Linex)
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
    r"""Linex Loss (Linear Exponential)

    The Linex loss penalizes over- and under-forecasting
    asymmetrically depending on the parameter a.

    - If a > 0, under-forecasting ($y > \hat{y}$) is penalized more.
    - If a < 0, over-forecasting ($\hat{y} > y$) is penalized more.
    - a must not be 0.

    Args:
        a (float, optional): Asymmetry parameter. Must be non-zero. Defaults to 1.0.
    """
    return Linex(a=a, skipna=skipna)(
        df, models, id_col=id_col, target_col=target_col, cutoff_col=cutoff_col
    )


@_for_loss(ExcessVolatility)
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
    zero_division: Optional[float] = None,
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
    return ExcessVolatility(
        quantiles=quantiles, skipna=skipna, zero_division=zero_division
    )(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
    )


@_for_loss(ForecastPercentageChange)
def forecast_percentage_change(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    *,
    skipna: bool = True,
    zero_division: Optional[float] = 0.0,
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
    return ForecastPercentageChange(skipna=skipna, zero_division=zero_division)(
        df,
        models,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        time_col=time_col,
    )
