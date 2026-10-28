"""Causal ensembling of overlapping forecasts."""

__all__ = ["ensemble_forecast_windows"]


from typing import List, Optional

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrameT

_METHODS = ("mean", "median", "ewm", "identity")


def ensemble_forecast_windows(
    df: IntoDataFrameT,
    models: List[str],
    method: str = "mean",
    window_size: Optional[int] = None,
    alpha: float = 0.5,
    id_col: str = "unique_id",
    time_col: str = "ds",
    cutoff_col: str = "cutoff",
) -> IntoDataFrameT:
    r"""Causal Forecast Ensembling

    When cross-validation windows overlap, each target date is forecasted several
    times, once from every cutoff whose horizon reaches it. Forecast ensembling
    combines the overlapping forecasts that target the same date.

    The combination is **causal**: the forecast of a target date at a cutoff is
    replaced by a weighted mean of the forecasts of that date issued at the same or
    earlier cutoffs, never later ones, so it can be produced in real time. With
    $\hat{y}_{t-k}$ the forecast of the date issued $k$ cutoffs earlier,

    ```math
    \tilde{y}_{t} = \frac{\sum_{k=0}^{K} w_k \, \hat{y}_{t-k}}{\sum_{k=0}^{K} w_k}
    ```

    where $K$ is the number of earlier forecasts available, capped by the first
    cutoff, the horizon, and `window_size`. `'mean'` uses $w_k = 1$; `'ewm'` uses
    $w_k = (1-\alpha)^{k}$, the exponential smoothing weights of
    `pandas.DataFrame.ewm(alpha=alpha)`. As $\alpha \to 0$ this approaches the plain
    mean, and $\alpha = 1$ keeps only the latest forecast. `'median'` takes the median
    of the same pool.

    A missing (null or NaN) forecast is left out of the pools of the other cutoffs and
    stays missing in the output. A forecast that should not be pooled or scored can
    therefore be set to null, or its row dropped.

    Cutoffs are counted per serie, so $k$ is the number of cutoffs between the two
    forecasts, whatever the `step_size` of the cross-validation. The forecasts of the
    first cutoff have nothing to pool with and are returned unchanged; later cutoffs
    pool more and are smoothed more.

    Args:
        df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs and predictions.
        models (list of str): Columns to ensemble. Each one, including every quantile column of a probabilistic forecast, is ensembled independently.
        method (str, optional): One of 'mean', 'median', 'ewm' or 'identity'. 'mean' and 'median' weight every
            available cutoff equally; 'ewm' weights the most recent cutoff most heavily, which suits the fact that
            older forecasts of a date carry more uncertainty. 'identity' returns `df` unchanged, which is useful as
            a baseline. Defaults to 'mean'.
        window_size (int, optional): If given, pool only the forecasts from the `window_size` most recent cutoffs,
            including the current one. Defaults to None, which pools every earlier cutoff.
        alpha (float, optional): Smoothing factor in (0, 1] for `method='ewm'`. Larger values concentrate weight
            on the most recent cutoff. Defaults to 0.5.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: `df` with the `models` columns replaced by their ensembled forecasts,
            in the same row order. A lazy polars input gives a lazy result sorted by id, time and cutoff,
            since a lazy frame has no row order to keep.

    References:
        [1] https://openreview.net/forum?id=dXdycy7WCX
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}; got {method!r}.")
    if window_size is not None and window_size < 1:
        raise ValueError(f"window_size={window_size} must be a positive integer.")
    if method == "ewm" and not 0 < alpha <= 1:
        raise ValueError(f"alpha={alpha} must be in (0, 1].")
    nw_df = nw.from_native(df)
    missing = [
        c for c in [id_col, time_col, cutoff_col, *models] if c not in nw_df.columns
    ]
    if missing:
        raise ValueError(
            f"Columns {missing} are missing from `df`. Pass cross-validation output."
        )
    if method == "identity":
        return df

    keys = [id_col, time_col, cutoff_col]
    cutoffs = (
        nw_df.select(id_col, cutoff_col)
        .unique()
        .with_columns(
            _fcd=nw.col(cutoff_col).rank(method="dense").over(id_col).cast(nw.Int64)
        )
    )
    ranked = nw_df.select(*keys, *models).join(cutoffs, on=[id_col, cutoff_col])
    # pair every forecast with the forecasts of the same date from the same or earlier cutoffs
    pool = (
        ranked.select(*keys, "_fcd")
        .join(
            ranked.select(
                id_col,
                time_col,
                nw.col("_fcd").alias("_fcd_pool"),
                *[nw.col(m).cast(nw.Float64).fill_nan(None) for m in models],
            ),
            on=[id_col, time_col],
        )
        .with_columns(_lag=nw.col("_fcd") - nw.col("_fcd_pool"))
        .filter(nw.col("_lag") >= 0)
    )
    if window_size is not None:
        pool = pool.filter(nw.col("_lag") < window_size)

    if method == "mean":
        res = pool.group_by(*keys).agg(nw.col(m).mean() for m in models)
    elif method == "median":
        res = pool.group_by(*keys).agg(nw.col(m).median() for m in models)
    else:
        weight = nw.lit(1 - alpha) ** nw.col("_lag")
        pool = pool.with_columns(
            nw.when(~nw.col(m).is_null()).then(weight).alias(f"_{m}_w") for m in models
        ).with_columns(
            (nw.col(f"_{m}_w") * nw.col(m)).alias(f"_{m}_wx") for m in models
        )
        res = (
            pool.group_by(*keys)
            .agg(nw.col(f"_{m}_{s}").sum() for m in models for s in ("w", "wx"))
            .select(
                *keys,
                *[
                    nw.when(nw.col(f"_{m}_w") > 0)
                    .then(nw.col(f"_{m}_wx") / nw.col(f"_{m}_w"))
                    .alias(m)
                    for m in models
                ],
            )
        )

    res = res.rename({m: f"_{m}_ens" for m in models})
    if isinstance(nw_df, nw.LazyFrame):
        joined = nw_df.join(res, on=keys, how="left").sort(*keys)
    else:
        joined = (
            nw_df.with_row_index("_row").join(res, on=keys, how="left").sort("_row")
        )
    out = joined.with_columns(
        # a forecast missing at its own cutoff stays missing
        nw.when(~nw.col(m).cast(nw.Float64).fill_nan(None).is_null())
        .then(nw.col(f"_{m}_ens"))
        .alias(m)
        for m in models
    ).select(nw_df.columns)
    return out.to_native()
