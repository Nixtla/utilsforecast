# ruff: noqa: ARG001
"""Forecast stability metrics."""

import warnings
from typing import Callable, Dict, List, Literal, Optional

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

from ..losses._metrics import _abs_error, _pinball, _scaled, _squared_error
from ..losses._spec import safe_div, seasonal_naive
from ._spec import (
    _PREV,
    Pair,
    StabilitySpec,
    _external_stacklevel,
    stability,
)


def _percentage_change(zero_division: Optional[float]) -> Callable:
    """Row of the symmetric percentage change between a forecast and the previous one."""

    def change(p: Pair) -> nw.Expr:
        den = p.current.abs() + p.previous.abs()
        return safe_div(200 * (p.current - p.previous).abs(), den, zero_division)

    return change


@stability.point()
def forecast_percentage_change(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    cutoff_col: str = "cutoff",
    *,
    zero_division: Optional[float] = 0.0,  # 0/0: both forecasts are 0
) -> StabilitySpec:
    r"""Symmetric Forecast Percentage Change (sFPC)

    Measures the relative change of the forecasts across consecutive cutoffs. When
    forecast windows overlap, the same target date is forecasted from several
    cutoffs. For a forecast $\hat{y}_{i,1}$ and its revision $\hat{y}_{i,2}$ from the
    next cutoff, over the $N$ pairs revised at one cutoff:

    ```math
    \mathrm{sFPC} = \frac{200}{N} \sum_{i} \frac{|\hat{y}_{i,2}-\hat{y}_{i,1}|}{|\hat{y}_{i,2}| + |\hat{y}_{i,1}|}
    ```

    Unlike `excess_volatility`, every revision
    is penalized, even the ones that improve accuracy, so the two are best read
    together. A missing cutoff is skipped, comparing with the next one on the same
    dates, with a warning. Also known as sMAPC [2], and available as `smapc`.

    Each row is the mean over that cutoff's valid pairs, so averaging a series' rows
    matches the paper's per-series sFPC only when every cutoff has the same number of
    valid pairs, not when NaNs or missing cutoffs drop some.

    Pass the median column to measure the stability of a probabilistic forecast's
    center. To measure the stability of its quantiles use `sqpc` or `smqpc`.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns that identify the models' predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        zero_division (float, optional): Value for a pair whose forecasts are both 0. Defaults to 0.0; None skips the pair.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] https://openreview.net/forum?id=dXdycy7WCX
        [2] https://doi.org/10.1016/j.ijforecast.2022.06.007
    """
    return StabilitySpec(rows=_percentage_change(zero_division))


@stability.point()
def smapc(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    cutoff_col: str = "cutoff",
    *,
    zero_division: Optional[float] = 0.0,  # 0/0: both forecasts are 0
) -> StabilitySpec:
    """Symmetric Mean Absolute Percentage Change (sMAPC)

    The name [1] gives to `forecast_percentage_change`, which it equals; see it
    for the details. Declared separately so `evaluate` reports it as `smapc`.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns that identify the models' predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        zero_division (float, optional): Value for a pair whose forecasts are both 0. Defaults to 0.0; None skips the pair.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] https://doi.org/10.1016/j.ijforecast.2022.06.007
    """
    return StabilitySpec(rows=_percentage_change(zero_division))


@stability.quantile()
def sqpc(
    df: IntoDataFrameT,
    models: Dict[str, str],
    id_col: str = "unique_id",
    time_col: str = "ds",
    cutoff_col: str = "cutoff",
    *,
    zero_division: Optional[float] = 0.0,  # 0/0: both quantiles are 0
) -> StabilitySpec:
    r"""Symmetric Quantile Percentage Change (sQPC)

    `forecast_percentage_change` applied to the forecasts of one quantile level
    $\alpha$, e.g. an interval bound, as in [1]. For a quantile forecast
    $\hat{q}^{(\alpha)}_{i,1}$ and its revision $\hat{q}^{(\alpha)}_{i,2}$ from the next
    cutoff, over the $N$ pairs revised at one cutoff:

    ```math
    \mathrm{sQPC}(\alpha) = \frac{200}{N} \sum_{i} \frac{|\hat{q}^{(\alpha)}_{i,2}-\hat{q}^{(\alpha)}_{i,1}|}{|\hat{q}^{(\alpha)}_{i,2}| + |\hat{q}^{(\alpha)}_{i,1}|}
    ```

    Use it to see how much a quantile, e.g. an
    interval bound, moves between cutoffs. A missing cutoff is skipped, comparing
    with the next one on the same dates, with a warning.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (dict from str to str): Mapping from model name to the model predictions for one quantile.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        zero_division (float, optional): Value for a pair whose quantiles are both 0. Defaults to 0.0; None skips the pair.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] Zanotti (2025). https://arxiv.org/abs/2506.05776
    """
    return StabilitySpec(rows=_percentage_change(zero_division))


@stability.quantiles()
def smqpc(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    id_col: str = "unique_id",
    time_col: str = "ds",
    cutoff_col: str = "cutoff",
    *,
    zero_division: Optional[float] = 0.0,  # 0/0: both quantiles are 0
) -> StabilitySpec:
    r"""Symmetric Multi-Quantile Percentage Change (sMQPC)

    The mean of `sqpc` over `quantiles`: each quantile's sQPC is the mean over its
    own valid pairs at each cutoff, and those are averaged with equal weight. A cutoff
    where some quantile has no valid pair averages the remaining ones, with a warning.

    ```math
    \mathrm{sMQPC} = \frac{1}{|Q|} \sum_{\alpha \in Q} \mathrm{sQPC}(\alpha)
    ```

    where $Q$ is the set of quantile levels, `quantiles`.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles of the predictions.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        zero_division (float, optional): Value for a pair whose quantiles are both 0. Defaults to 0.0; None skips the pair.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] Zanotti (2025). https://arxiv.org/abs/2506.05776
    """
    change, n = _percentage_change(zero_division), len(quantiles)

    def at(i: int) -> Callable:
        """sQPC row of the `i`-th quantile: one component per quantile."""
        return lambda p: change(Pair(p.previous[i], p.current[i], None))

    return StabilitySpec(
        rows={f"q{i}": at(i) for i in range(n)},
        combine=lambda g: nw.mean_horizontal(*(g[f"q{i}"] for i in range(n))),
        check=lambda pairs: _warn_dropped_quantiles(
            pairs, models, quantiles, at, id_col, cutoff_col
        ),
    )


def _warn_dropped_quantiles(
    frame: nw.DataFrame,
    models: Dict[str, List[str]],
    qs: np.ndarray,
    at: Callable,
    id_col: str,
    cutoff_col: str,
) -> None:
    """Warn, per model, about the cutoffs of `frame` that sMQPC scores without some of `qs`."""
    models = {m: list(cs) for m, cs in models.items() if len(cs) == len(qs)}
    exprs = []
    for i, cs in enumerate(models.values()):
        pair = Pair([nw.col(_PREV + c) for c in cs], [nw.col(c) for c in cs], None)
        exprs += [
            at(j)(pair).is_finite().fill_null(False).alias(f"{i}_q{j}")
            for j in range(len(cs))
        ]
    if not exprs:
        return
    # simple aggregations only: a compound group-by expression is slow on pandas
    names = [
        f"{i}_q{j}" for i, cs in enumerate(models.values()) for j in range(len(cs))
    ]
    has = (
        frame.select(id_col, cutoff_col, *exprs)
        .group_by(id_col, cutoff_col)
        .agg(*(nw.col(n).any() for n in names))
    )
    totals_exprs = []
    for i, cs in enumerate(models.values()):
        ok = [nw.col(f"{i}_q{j}") for j in range(len(cs))]
        partial = nw.any_horizontal(*ok, ignore_nulls=False) & ~nw.all_horizontal(
            *ok, ignore_nulls=False
        )
        totals_exprs.append(partial.cast(nw.Int64).sum().alias(f"{i}_cutoffs"))
        totals_exprs += [
            (partial & ~o).cast(nw.Int64).sum().alias(f"{i}_q{j}")
            for j, o in enumerate(ok)
        ]
    totals = has.select(*totals_exprs)
    counts = dict(zip(totals.columns, totals.row(0)))
    for i, model in enumerate(models):
        n = counts[f"{i}_cutoffs"]
        if n:
            dropped = [float(q) for j, q in enumerate(qs) if counts[f"{i}_q{j}"]]
            warnings.warn(
                f"smqpc: {n} cutoffs of model {model!r} were scored without "
                f"quantiles {dropped} because they had no valid pairs; their sMQPC "
                "averages the remaining quantiles.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )


def _warn_missing_quantiles(
    frame: nw.DataFrame,
    models: Dict[str, List[str]],
    qs: np.ndarray,
    target_col: str,
) -> None:
    """Warn, per model, about the pairs of `frame` sEV scores without some of `qs`."""
    models = {m: list(cs) for m, cs in models.items() if len(cs) == len(qs)}
    exprs = []
    for i, cs in enumerate(models.values()):
        present = [
            (nw.col(c).is_finite() & nw.col(_PREV + c).is_finite()).fill_null(False)
            for c in cs
        ]
        y_ok = nw.col(target_col).is_finite().fill_null(False)
        scored = y_ok & nw.any_horizontal(*present, ignore_nulls=False)
        partial = scored & ~nw.all_horizontal(*present, ignore_nulls=False)
        exprs.append(partial.cast(nw.Int64).sum().alias(f"{i}_pairs"))
        exprs += [
            (scored & ~ok).cast(nw.Int64).sum().alias(f"{i}_q{j}")
            for j, ok in enumerate(present)
        ]
    if not exprs:
        return
    totals = frame.select(*exprs)
    counts = dict(zip(totals.columns, totals.row(0)))
    for i, model in enumerate(models):
        n = counts[f"{i}_pairs"]
        if n:
            dropped = [float(q) for j, q in enumerate(qs) if counts[f"{i}_q{j}"]]
            warnings.warn(
                f"excess_volatility: {n} pairs of model {model!r} were scored without "
                f"quantiles {dropped} because their forecasts were missing; their EV "
                "averages the remaining quantiles.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )


@stability.quantiles(uses_target=True)
def excess_volatility(
    df: IntoDataFrameT,
    models: Dict[str, List[str]],
    quantiles: np.ndarray,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
) -> StabilitySpec:
    r"""Scaled Excess Volatility (sEV)

    Measures harmful forecast volatility across consecutive cutoffs. When forecast
    windows overlap, the same target date is forecasted from several cutoffs. Each
    revision is charged for how far it moves the forecast (revision cost) and credited
    for the accuracy it buys, so only revisions that move away from the truth, or
    overshoot it, are penalized.

    For the forecasts $\hat{y}_{i,1}$ and their revisions $\hat{y}_{i,2}$ from the next
    cutoff, over the pairs $i$ of a series:

    ```math
    \mathrm{sEV} = \frac{\sum_{i} \Big[ \mathrm{QL}(\hat{y}_{i,2},\hat{y}_{i,1}) - \big(\mathrm{QL}(y_i,\hat{y}_{i,1})-\mathrm{QL}(y_i,\hat{y}_{i,2})\big) \Big]}{\sum_{i} |y_i|}
    ```

    where $\mathrm{QL}(y, \hat{y})$ is the quantile loss of the forecast $\hat{y}$ against
    $y$, averaged over `quantiles`. The bracket is the excess volatility (EV) of a
    revision: a revision is penalized only by the part of its cost that it does not buy
    back in accuracy. Values above 0 mean the revisions cost more than the accuracy
    they bought.

    Each row sums the EV of the revisions made at one cutoff and divides it by a
    per-series scale, $\sum |y|$ over the series' pairs over its number of scored
    cutoffs, so a series' rows average to its sEV above. The scale
    uses $|y|$ from all of the series' scored cutoffs, later ones included, so a single
    row is not a standalone score. A series whose $\sum |y|$ is 0 is null. Averaging
    across series weights them equally, unlike the pooled sEV of [1]. A missing
    cutoff is skipped, comparing with the next one on the same dates, with a warning.
    A pair with a missing target, or with no quantile forecast at both cutoffs, is
    skipped. A pair missing some quantiles averages EV over the ones it has, with a
    warning; this can bias EV, as the outer quantiles have smaller pinball losses.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs, actuals and predictions.
        models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
        quantiles (numpy array): Quantiles to compare against.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] https://openreview.net/forum?id=dXdycy7WCX
    """
    qs = np.asarray(quantiles)

    def ev(p: Pair) -> nw.Expr:
        # mean of EV over the quantiles both forecasts of the pair have
        per_q = [
            _pinball(u, b, q) - _pinball(p.y, b, q) + _pinball(p.y, u, q)
            for b, u, q in zip(p.previous, p.current, qs)
        ]
        present = [e.is_finite().fill_null(False) for e in per_q]
        total = nw.sum_horizontal(
            *(nw.when(ok).then(e) for e, ok in zip(per_q, present))
        )
        n = nw.sum_horizontal(*(ok.cast(nw.Int64) for ok in present))
        return safe_div(total, n, None)

    def abs_y(p: Pair) -> nw.Expr:
        # null exactly where EV is, so an unscored pair drops out of the scale too
        assert p.y is not None
        # EV's per-quantile term is finite iff y, previous and current all are
        scored = nw.any_horizontal(
            *(
                (b.is_finite() & u.is_finite()).fill_null(False)
                for b, u in zip(p.previous, p.current)
            ),
            ignore_nulls=False,
        )
        return nw.when(p.y.is_finite().fill_null(False) & scored).then(p.y.abs())

    def combine(g):
        # sum of |y| over the serie's pairs, split evenly across its scored cutoffs
        n_scored = (g.n > 0).cast(nw.Int64).sum().over(id_col)
        scale = g["abs_y"].sum().over(id_col) / n_scored
        # a serie with no |y| to scale by has no defined sEV
        return safe_div(g["ev"], scale, None)

    return StabilitySpec(
        rows={"ev": ev, "abs_y": abs_y},
        agg="sum",
        combine=combine,
        check=lambda pairs: _warn_missing_quantiles(pairs, models, qs, target_col),
    )


@stability.point()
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
    zero_division: Optional[float] = None,
) -> StabilitySpec:
    r"""Mean Absolute Scaled Change (MASC)

    Compares the forecasts for the same dates from consecutive cutoffs: for a
    forecast $\hat{y}_{i,1}$ and its revision $\hat{y}_{i,2}$ from the
    next cutoff, over the $N$ pairs revised at one cutoff (the dates both forecast,
    $h-1$ of them with a horizon $h$ and a step size of one):

    ```math
    \mathrm{MASC} = \frac{\frac{1}{N} \sum_{i} |\hat{y}_{i,2}-\hat{y}_{i,1}|}{\frac{1}{T-m} \sum_{j=m+1}^{T} |y_j - y_{j-m}|}
    ```

    where the denominator is the in-sample mean absolute error of the seasonal naive forecast
    on the history up to the cutoff picked by `scale_origin`, with $T$ its last
    time and $m$ = `seasonality`. The two papers that define it differ in the scale:

    - Godahewa et al. [1]: `seasonality=m` and `scale_origin="previous"`
      (history up to the cutoff of the forecast being revised).
    - The same with `scale_origin="current"` scales by the history up to
      the cutoff of its revision, the convention of the RMSSC of Van Belle et al.
      (see `rmssc`).

    Each row scores the revisions made at one cutoff, so the first cutoff of each
    series is null and averaging a series' rows gives the mean over its pairs of
    origins, as in [1]. A zero scale or a series missing from `train_df` gives null.
    A missing cutoff is skipped, comparing with the next one on the same dates,
    with a warning.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns that identify the models' predictions.
        seasonality (int): Lag of the naive forecast in the scale;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id, times and actual values,
            holding the history up to every cutoff: the whole series, or one window per cutoff
            with a `cutoff_col` column.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column of `train_df` that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        scale_origin (str, optional): Which history defines the scale: "previous" (up to the
            cutoff of the forecast being revised) or "current" (up to the cutoff of the revision).
            Defaults to "previous".
        zero_division (float, optional): Value for a zero scale. Defaults to None (null).

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] Godahewa et al. (2025), "On forecast stability", International Journal of
        Forecasting 41(4), eqs. 10-11. https://doi.org/10.1016/j.ijforecast.2025.01.006
    """
    return StabilitySpec(
        rows=lambda p: _abs_error(p.current, p.previous),
        scale=seasonal_naive(_abs_error, seasonality),
        scale_origin=scale_origin,
        combine=_scaled(zero_division),
    )


@stability.point()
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
    zero_division: Optional[float] = None,
) -> StabilitySpec:
    r"""Root Mean Squared Scaled Change (RMSSC)

    Compares the forecasts for the same dates from consecutive cutoffs: for a
    forecast $\hat{y}_{i,1}$ and its revision $\hat{y}_{i,2}$ from the
    next cutoff, over the $N$ pairs revised at one cutoff (the dates both forecast,
    $h-1$ of them with a horizon $h$ and a step size of one):

    ```math
    \mathrm{RMSSC} = \sqrt{\frac{\frac{1}{N} \sum_{i} (\hat{y}_{i,2}-\hat{y}_{i,1})^2}{\frac{1}{T-m} \sum_{j=m+1}^{T} (y_j - y_{j-m})^2}}
    ```

    where the denominator is the in-sample mean squared error of the seasonal naive forecast
    on the history up to the cutoff picked by `scale_origin`, with $T$ its last
    time and $m$ = `seasonality`. The two papers that define it differ in the scale:

    - Godahewa et al. [1]: `seasonality=m` and `scale_origin="previous"`
      (history up to the cutoff of the forecast being revised).
    - Van Belle et al. [2], as restated by Caljon et al. [3]: `seasonality=1` and
      `scale_origin="current"` (history up to the cutoff of its revision).

    Each row scores the revisions made at one cutoff, so the first cutoff of each
    series is null and averaging a series' rows gives the mean over its pairs of
    origins, as in [1]. A zero scale or a series missing from `train_df` gives null.
    A missing cutoff is skipped, comparing with the next one on the same dates,
    with a warning.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns that identify the models' predictions.
        seasonality (int): Lag of the naive forecast in the scale;
            Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
        train_df (pandas or polars DataFrame): Training dataframe with id, times and actual values,
            holding the history up to every cutoff: the whole series, or one window per cutoff
            with a `cutoff_col` column.
        id_col (str, optional): Column that identifies each series. Defaults to 'unique_id'.
        target_col (str, optional): Column of `train_df` that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        scale_origin (str, optional): Which history defines the scale: "previous" (up to the
            cutoff of the forecast being revised) or "current" (up to the cutoff of the revision).
            Defaults to "previous".
        zero_division (float, optional): Value for a zero scale. Defaults to None (null).

    Returns:
        (pandas or polars DataFrame): dataframe with one row per id and cutoff and one column per model.
            A row scores the revisions made at that cutoff, so the first cutoff of each series is null.

    References:
        [1] Godahewa et al. (2025), "On forecast stability", International Journal of
        Forecasting 41(4), eqs. 10-11. https://doi.org/10.1016/j.ijforecast.2025.01.006
        [2] Van Belle, Crevits & Verbeke (2023), "Improving forecast stability using
        deep learning", International Journal of Forecasting 39(3).
        https://doi.org/10.1016/j.ijforecast.2022.06.007
        [3] Caljon et al. (2025), eq. RMSSC with $T=t$. https://arxiv.org/abs/2409.18267
    """
    return StabilitySpec(
        rows=lambda p: _squared_error(p.current, p.previous),
        scale=seasonal_naive(_squared_error, seasonality),
        scale_origin=scale_origin,
        combine=lambda g: safe_div(g["value"].sqrt(), g.scale.sqrt(), zero_division),
    )
