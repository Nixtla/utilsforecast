"""Model performance evaluation"""

__all__ = ["evaluate"]


import inspect
import re
import reprlib
import warnings
from collections import Counter, defaultdict
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, get_origin

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd

import utilsforecast.processing as ufp

from .compat import AnyDFType, DFType, DistributedDFType, pl, pl_DataFrame
from .forecast_stability._spec import StabilityMeta, stability_meta
from .losses._spec import LossMeta, _clean, _get_group_cols, loss_meta

_WEIGHT_COL = "__utilsforecast_weight"
_N_ROWS = "__utilsforecast_n_rows"


def _function_name(f: Callable):
    if hasattr(f, "func"):
        # partial fn
        name = f.func.__name__
    else:
        name = f.__name__
    return name


def _infer_meta(sig: Any) -> LossMeta:
    """Read the `LossMeta` of a plain function from its signature."""
    if "quantiles" in sig:
        kind = "quantiles"
    elif "q" in sig or get_origin(sig["models"].annotation) is dict:
        kind = "quantile"
    elif "level" in sig:
        kind = "interval"
    else:
        kind = "point"
    return LossMeta(kind, needs_train="train_df" in sig)


def _as_loss(
    metric: Callable,
) -> Tuple[Callable, Union[LossMeta, StabilityMeta], Dict[str, Any], str]:
    """The function behind `metric` (unwrapping partials), its meta, params and name.

    A function without `@loss` has its meta read from its signature."""
    meta: Any = loss_meta(metric) or stability_meta(metric)
    has_args = False
    params: Dict[str, Any] = {}
    while isinstance(metric, partial):
        has_args = has_args or bool(metric.args)
        params = {**metric.keywords, **params}
        metric = metric.func
    name = metric.__name__
    if has_args:
        raise TypeError(f"{name}: pass loss parameters as keywords to `partial`.")
    sig = inspect.signature(metric).parameters
    if meta is None:
        meta = _infer_meta(sig)
    if "baseline" in sig and sig["baseline"].default is not inspect.Parameter.empty:
        params.setdefault("baseline", sig["baseline"].default)
    if "baseline" in params:
        name = f"{name}_{params['baseline']}"
    return metric, meta, params, name


def _metric_names(
    name: str,
    kind: str,
    params: Dict[str, Any],
    level: Optional[List[int]],
    models: List[str],
) -> List[Tuple[str, Dict[str, Any]]]:
    """(metric name, call kwargs) for every output of a loss, per `input_kind`."""
    if kind == "point":
        return [(name, {**params, "models": models})]
    if level is None:
        raise ValueError(f"{name} requires setting `level`")
    if kind == "quantiles":
        return [
            (
                name,
                {
                    **params,
                    "quantiles": _quantiles_from_levels(level),
                    "models": {m: _models_from_levels(m, level) for m in models},
                },
            )
        ]
    out = []
    for lvl in level:
        if kind == "interval":
            out.append(
                (f"{name}_level{lvl}", {**params, "level": lvl, "models": models})
            )
        elif kind == "quantile":
            quantiles = _quantiles_from_levels([lvl])
            for q, side in zip(quantiles, ["lo", "hi"]):
                q_models = {m: f"{m}-{side}-{lvl}" for m in models}
                out.append(
                    (f"{name}_q{_q_name(q)}", {**params, "q": q, "models": q_models})
                )
        else:
            raise ValueError(f"Unknown input_kind: {kind}")
    return out


def _resolve_outputs(
    specs: List[Tuple], level: Optional[List[int]], models: List[str]
) -> List[List[Tuple[str, Dict[str, Any]]]]:
    """`_metric_names` of every spec, with unique names across all of them.

    Outputs that share a name get the parameters that differ between them appended.
    """
    outputs = [
        _metric_names(name, meta.input_kind, params, level, models)
        for _, meta, params, name in specs
    ]
    clashes = defaultdict(list)
    for (fn, _, params, _), spec_outputs in zip(specs, outputs):
        for j, (name, _) in enumerate(spec_outputs):
            clashes[name].append((fn, params, spec_outputs, j))
    # `evaluate` sets these itself, so they can't tell two metrics apart
    fixed = set(
        "models quantiles q level train_df id_col time_col target_col cutoff_col".split()
    )
    scalars = (str, bool, int, float, type(None), np.generic)
    for name, group in clashes.items():
        if len(group) == 1:
            continue
        tags = [
            {k: f"_{k}{v}" for k, v in params.items() if k not in fixed}
            for _, params, _, _ in group
        ]
        sig = inspect.signature(group[0][0]).parameters
        keys = dict.fromkeys([*sig, *(k for t in tags for k in t)])  # signature order
        differing = [k for k in keys if len({t.get(k) for t in tags}) > 1]
        if any(
            not isinstance(p[k], scalars)
            for _, p, _, _ in group
            for k in differing
            if k in p
        ):
            continue  # can't go in a name: leave the check below to raise
        for (_, _, spec_outputs, j), tag in zip(group, tags):
            suffix = "".join(tag.get(k, "") for k in differing)
            spec_outputs[j] = (name + suffix, spec_outputs[j][1])
    counts = Counter(name for spec_outputs in outputs for name, _ in spec_outputs)
    if repeated := [name for name, n in counts.items() if n > 1]:
        raise ValueError(
            f"Metric names {repeated} are repeated. Pass each metric, and each value in "
            "`level`, only once. `evaluate` sets `q`, `level` and the column names "
            "itself, so they can't tell metrics apart. Use named functions for lambdas "
            "or for parameters that can't go in a name."
        )
    return outputs


def _q_name(q: float) -> str:
    """`q` without float noise: 0.535, not 0.5349999999999999."""
    return repr(round(float(q), 6))


def _check_weights_are_finite(weights: nw.DataFrame) -> None:
    if not weights[_WEIGHT_COL].is_finite().fill_null(False).all():
        raise ValueError("`weights` must contain only finite values.")


def _quantiles_from_levels(level: List[int]) -> np.ndarray:
    """Returns quantiles associated to `level` and the sorte columns of `model_name`"""
    level = sorted(level)
    alphas = [100 - lv for lv in level]
    quantiles = [alpha / 200 for alpha in reversed(alphas)]
    quantiles.extend([1 - alpha / 200 for alpha in alphas])
    return np.array(quantiles)


def _models_from_levels(model_name: str, level: List[int]) -> List[str]:
    level = sorted(level)
    cols = [f"{model_name}-lo-{lv}" for lv in reversed(level)]
    cols.extend([f"{model_name}-hi-{lv}" for lv in level])
    return cols


def _get_model_cols(
    cols: List[str],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
) -> List[str]:
    return [
        c
        for c in cols
        if c not in [id_col, time_col, target_col, cutoff_col]
        and not re.search(r"-(?:lo|hi)-\d+", c)
    ]


def _get_weights(
    df: DFType,
    weights: Union[str, DFType],
    id_col: str,
    target_col: str,
    cutoff_col: str,
) -> nw.DataFrame:
    if isinstance(weights, str):
        if weights != "auto":
            raise ValueError("`weights` must be 'auto', a dataframe or None.")
        group_cols = _get_group_cols(df=df, id_col=id_col, cutoff_col=cutoff_col)
        # NaN as null, so polars skips a missing target like pandas does
        weights_df = (
            nw.from_native(df)
            .select(
                *group_cols,
                nw.col(target_col).cast(nw.Float64).fill_nan(None).alias(_WEIGHT_COL),
            )
            .group_by(*group_cols)
            .agg(nw.col(_WEIGHT_COL).sum())
        )
        _check_weights_are_finite(weights_df)
        return weights_df

    weights_nw = nw.from_native(weights)
    if "weight" not in weights_nw.columns:
        raise ValueError("`weights` dataframe must contain a 'weight' column.")
    if cutoff_col in weights_nw.columns and cutoff_col not in df.columns:
        raise ValueError(
            f"`weights` contains '{cutoff_col}', but `df` does not. "
            "Remove the cutoff column from weights or provide cutoff-level forecasts."
        )
    join_cols = [id_col]
    if cutoff_col in df.columns and cutoff_col in weights_nw.columns:
        join_cols = [cutoff_col, id_col]
    missing_cols = set(join_cols) - set(weights_nw.columns)
    if missing_cols:
        raise ValueError(
            f"`weights` dataframe is missing required columns: {missing_cols}."
        )
    if weights_nw.select(*join_cols).unique().shape[0] != weights_nw.shape[0]:
        raise ValueError(
            "`weights` contains duplicated entries for the aggregation keys."
        )
    weights_df = weights_nw.select(
        *join_cols,
        nw.col("weight").alias(_WEIGHT_COL),
    )
    _check_weights_are_finite(weights_df)
    return weights_df


def _weighted_mean_agg(
    df: DFType,
    forecasts_df: DFType,
    weights: Union[str, DFType],
    id_col: str,
    target_col: str,
    cutoff_col: str,
    model_cols: List[str],
    skipna: bool,
) -> DFType:
    join_cols = [id_col]
    weights_df = _get_weights(
        df=forecasts_df,
        weights=weights,
        id_col=id_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
    )
    if cutoff_col in df.columns and cutoff_col in weights_df.columns:
        join_cols = [cutoff_col, id_col]

    group_cols = [cutoff_col, "metric"] if cutoff_col in df.columns else ["metric"]
    df_nw = nw.from_native(df).join(weights_df, on=join_cols, how="left")
    if df_nw[_WEIGHT_COL].is_null().any():
        raise ValueError("`weights` is missing entries for some evaluation rows.")

    weighted_cols = [f"__utilsforecast_weighted_{i}" for i, _ in enumerate(model_cols)]
    effective_weight_cols = [
        f"__utilsforecast_effective_weight_{i}" for i, _ in enumerate(model_cols)
    ]
    valid_count_cols = [
        f"__utilsforecast_valid_count_{i}" for i, _ in enumerate(model_cols)
    ]
    df_nw = df_nw.with_columns(
        *[
            nw.when(
                (~nw.col(model).is_null()) & (~nw.col(model).is_nan().fill_null(False))
            )
            .then(nw.col(model) * nw.col(_WEIGHT_COL))
            .otherwise(None)
            .alias(weighted_col)
            for model, weighted_col in zip(model_cols, weighted_cols)
        ],
        *[
            nw.when(
                (~nw.col(model).is_null()) & (~nw.col(model).is_nan().fill_null(False))
            )
            .then(nw.col(_WEIGHT_COL))
            .otherwise(None)
            .alias(effective_weight_col)
            for model, effective_weight_col in zip(model_cols, effective_weight_cols)
        ],
        *[
            nw.when(
                (~nw.col(model).is_null()) & (~nw.col(model).is_nan().fill_null(False))
            )
            .then(1)
            .otherwise(0)
            .alias(valid_count_col)
            for model, valid_count_col in zip(model_cols, valid_count_cols)
        ],
    )
    df_nw = df_nw.group_by(*group_cols).agg(
        *[
            nw.col(weighted_col).sum().alias(model)
            for model, weighted_col in zip(model_cols, weighted_cols)
        ],
        *[
            nw.col(effective_weight_col).sum().alias(effective_weight_col)
            for effective_weight_col in effective_weight_cols
        ],
        *[
            nw.col(valid_count_col).sum().alias(valid_count_col)
            for valid_count_col in valid_count_cols
        ],
        nw.len().alias(_N_ROWS),
    )
    for effective_weight_col, valid_count_col in zip(
        effective_weight_cols, valid_count_cols
    ):
        if ((df_nw[effective_weight_col] == 0) & (df_nw[valid_count_col] > 0)).any():
            raise ValueError(
                "The sum of weights for non-missing metric values must be "
                "different from zero."
            )

    return (
        df_nw.with_columns(
            *[
                nw.when(nw.col(effective_weight_col) != 0)
                .then(nw.col(effective_weight_col))
                .otherwise(float("nan"))
                .alias(effective_weight_col)
                for effective_weight_col in effective_weight_cols
            ]
        )
        .with_columns(
            *[
                nw.when(nw.lit(skipna) | (nw.col(valid_count_col) == nw.col(_N_ROWS)))
                .then(nw.col(model) / nw.col(effective_weight_col))
                .alias(model)
                for model, effective_weight_col, valid_count_col in zip(
                    model_cols, effective_weight_cols, valid_count_cols
                )
            ]
        )
        .select(*group_cols, *model_cols)
        .to_native()
    )


def _agg(
    df: DFType,
    agg_fn: str,
    model_cols: List[str],
    group_cols: List[str],
    skipna: bool,
) -> DFType:
    """`agg_fn` of every model per group; missing scores are skipped if `skipna`."""
    frame = nw.from_native(df)
    schema = frame.schema
    frame = frame.with_columns(
        nw.col(m).fill_nan(None) for m in model_cols if schema[m].is_float()
    )
    missing = []
    if not skipna:
        missing = [f"__utilsforecast_missing_{i}" for i, _ in enumerate(model_cols)]
        frame = frame.with_columns(
            nw.col(m).is_null().cast(nw.Int64).alias(c)
            for m, c in zip(model_cols, missing)
        )
    out = ufp.group_by_agg(
        frame.to_native(),
        by=group_cols,
        aggs={**{m: agg_fn for m in model_cols}, **{c: "sum" for c in missing}},
        maintain_order=True,
    )
    if skipna:
        return out
    return (
        nw.from_native(out)
        .select(
            *group_cols,
            *[
                nw.when(nw.col(c) == 0).then(nw.col(m)).alias(m)
                for m, c in zip(model_cols, missing)
            ],
        )
        .to_native()
    )


def _evaluate_wrapper(
    df: pd.DataFrame,
    metrics: List[Callable],
    models: Optional[List[str]],
    level: Optional[List[int]],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
    agg_fn: Optional[str],
    train_has_cutoff: bool = True,
) -> pd.DataFrame:
    if "_in_sample" in df:
        in_sample_mask = df["_in_sample"]
        train_group_cols = (
            _get_group_cols(df, id_col, cutoff_col) if train_has_cutoff else [id_col]
        )
        train_df = df.loc[in_sample_mask, [*train_group_cols, time_col, target_col]]
        df = df.loc[~in_sample_mask].drop(columns="_in_sample")
    else:
        train_df = None
    return evaluate(
        df=df,
        metrics=metrics,
        models=models,
        train_df=train_df,
        level=level,
        id_col=id_col,
        time_col=time_col,
        target_col=target_col,
        cutoff_col=cutoff_col,
        agg_fn=agg_fn,
    )


def _distributed_evaluate(
    df: DistributedDFType,
    metrics: List[Callable],
    models: Optional[List[str]],
    train_df: Optional[DFType],
    level: Optional[List[int]],
    weights: Optional[Union[str, DFType]],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
    agg_fn: Optional[str],
) -> DistributedDFType:
    import fugue.api as fa

    if any(stability_meta(m) is not None for m in metrics):
        # not supported yet: untested in distributed mode
        raise NotImplementedError(
            "Forecast stability metrics are not supported in distributed evaluation."
        )
    if agg_fn == "weighted_mean":
        raise NotImplementedError(
            "`agg_fn='weighted_mean'` is not supported in distributed evaluation."
        )
    if weights is not None:
        raise NotImplementedError(
            "`weights` is not supported in distributed evaluation."
        )
    if agg_fn is not None:
        raise ValueError("`agg_fn` is not supported in distributed")
    df_cols: list[str] = fa.get_column_names(df)
    group_cols: list[str] = _get_group_cols(df, id_col, cutoff_col)
    train_has_cutoff: bool = True
    if train_df is not None and any(_as_loss(m)[1].needs_train for m in metrics):
        # align columns in order to vstack them
        def assign_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
            return df.assign(**cols)

        train_has_cutoff = cutoff_col in fa.get_column_names(train_df)
        train_cols = [
            id_col,
            *([cutoff_col] if train_has_cutoff else []),
            time_col,
            target_col,
        ]
        extra_cols = [c for c in df_cols if c not in train_cols]
        train_df = fa.select_columns(train_df, train_cols)
        train_df = fa.transform(
            train_df,
            using=assign_cols,
            schema=(
                "*," + str(fa.get_schema(df).extract(extra_cols)) + ",_in_sample:bool"
            ),
            params={
                "cols": {
                    **{c: float("nan") for c in extra_cols},
                    "_in_sample": True,
                },
            },
        )
        df = fa.transform(
            df,
            using=assign_cols,
            schema="*,_in_sample:bool",
            params={"cols": {"_in_sample": False}},
        )
        train_df = fa.select_columns(train_df, [*df_cols, "_in_sample"])
        df = fa.union(train_df, df)

    if models is None:
        model_cols = _get_model_cols(df_cols, id_col, time_col, target_col, cutoff_col)
    else:
        model_cols = models
    # name clashes must raise here, not in the workers
    _resolve_outputs([_as_loss(m) for m in metrics], level, model_cols)
    models_schema = ",".join(f"{m}:double" for m in model_cols)
    # same key order as the local path: id first, then cutoff
    key_cols = [c for c in (id_col, cutoff_col) if c in group_cols]
    result_schema = fa.get_schema(df).extract(key_cols) + "metric:str" + models_schema
    return fa.transform(
        df,
        using=_evaluate_wrapper,
        schema=result_schema,
        params=dict(
            metrics=metrics,
            models=models,
            level=level,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            agg_fn=agg_fn,
            train_has_cutoff=train_has_cutoff,
        ),
        # every cutoff of a series plus its training rows must meet in one partition
        partition={"by": [id_col], "algo": "coarse"},
    )


def evaluate(
    df: AnyDFType,
    metrics: List[Callable],
    models: Optional[List[str]] = None,
    train_df: Optional[AnyDFType] = None,
    level: Optional[List[int]] = None,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
    agg_fn: Optional[str] = None,
    weights: Optional[Union[str, AnyDFType]] = None,
    *,
    skipna: bool = True,
) -> AnyDFType:
    """Evaluate forecast using different metrics.

    Args:
        df (pandas, polars, dask or spark DataFrame): Forecasts to evaluate.
            Must have `id_col`, `time_col`, `target_col` and models' predictions.
        metrics (list of callable): Losses to compute: functions decorated with
            `@loss`, plain functions with arguments `df`, `models`, `id_col`,
            `target_col` and optionally `train_df`, or `functools.partial`s
            of them, whose keywords are passed as the loss parameters (e.g.
            `partial(mase, seasonality=7)`). The `metric` column holds the
            function names; losses that would share one get the parameters that
            differ appended (e.g. `mase_seasonality1` and `mase_seasonality7`),
            and a `ValueError` is raised if that can't tell them apart.
        models (list of str, optional): Names of the models to evaluate.
            If `None` will use every column in the dataframe after removing
            id, time and target. Defaults to None.
        train_df (pandas, polars, dask or spark DataFrame, optional): Training set.
            Used to evaluate metrics such as `mase`. Defaults to None.
        level (list of int, optional): Prediction interval levels. Used to compute
            losses that rely on quantiles. Defaults to None.
        id_col (str, optional): Column that identifies each serie.
            Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestep, its values
            can be timestamps or integers. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target.
            Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for
            each forecast cross-validation fold. Defaults to 'cutoff'.
        agg_fn (str, optional): Statistic to compute on the scores by id to reduce
            them to a single number. Defaults to None.
        weights (str, pandas or polars DataFrame, optional): Weights to use when
            `agg_fn='weighted_mean'`. If 'auto', weights are computed as the sum
            of the target in the forecast/evaluation window, not from `train_df`.
            If a dataframe, it must contain `id_col` and `weight`; if `cutoff_col`
            is present in `df`, it can also contain `cutoff_col` for cutoff-level
            weights. If `df` has `cutoff_col` but the weights dataframe does not,
            the same per-series weight is used for every cutoff.
        skipna (bool, optional): Skip missing scores when aggregating with
            `agg_fn`; if False, a group with any missing score is missing.
            Losses handle their own missing values (see their `skipna`).
            Defaults to True.

    Returns:
        pandas, polars, dask or spark DataFrame: Metrics with one row per
            (id, cutoff, metric) combination and one column per model. If
            `agg_fn` is not `None`, there is one row per metric and cutoff
            (if present). Columns are `[id_col?, cutoff_col?, metric, *models]`,
            rows sorted by those keys.
    """
    if weights is not None and agg_fn != "weighted_mean":
        raise ValueError("`weights` can only be used with `agg_fn='weighted_mean'`.")
    if agg_fn == "weighted_mean" and weights is None:
        raise ValueError("`agg_fn='weighted_mean'` requires setting `weights`.")
    if not isinstance(df, (pd.DataFrame, pl_DataFrame)):
        return _distributed_evaluate(
            df=df,
            metrics=metrics,
            models=models,
            train_df=train_df,
            level=level,
            weights=weights,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            agg_fn=agg_fn,
        )
    if models is None:
        model_cols = _get_model_cols(
            df.columns, id_col, time_col, target_col, cutoff_col
        )
    else:
        model_cols = models
    forecasts_df = df
    specs = [_as_loss(m) for m in metrics]

    # interval cols
    if level is not None:
        expected_cols = {
            f"{m}-{side}-{lvl}"
            for m in model_cols
            for side in ("lo", "hi")
            for lvl in level
        }
        missing = expected_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"The following columns are required for level={level} "
                f"and are missing: {missing}"
            )
    else:
        requires_level = [
            m for m, spec in zip(metrics, specs) if spec[1].input_kind != "point"
        ]
        if requires_level:
            raise ValueError(
                f"The following metrics require setting `level`: {requires_level}"
            )

    outputs_per_metric = _resolve_outputs(specs, level, model_cols)

    # y_train
    y_train_metrics = list(
        dict.fromkeys(
            _function_name(m) for m, spec in zip(metrics, specs) if spec[1].needs_train
        )
    )
    if y_train_metrics:
        if train_df is None:
            raise ValueError(
                f"The following metrics require y_train: {y_train_metrics}. "
                "Please provide `train_df`."
            )
        train_df = ufp.sort(train_df, by=[id_col, time_col])
        missing_series = set(df[id_col].unique()) - set(train_df[id_col].unique())
        if missing_series:
            raise ValueError(
                f"The following series are missing from the train_df: {reprlib.repr(missing_series)}"
            )

    # warn about forecast columns the metrics read that are all missing for some
    # series/cutoff: their scores are null, `zero_division` or skip that column
    kinds = {meta.input_kind for _, meta, _, _ in specs}
    check_cols = list(model_cols) if "point" in kinds else []
    # point and multi-quantile losses drop infinite forecasts, so their columns
    # count finite values; coverage and calibration score infinite bounds fine
    finite_cols = set(check_cols)
    if level is not None and kinds != {"point"}:
        level_cols = [c for m in model_cols for c in _models_from_levels(m, level)]
        check_cols += level_cols
        if "quantiles" in kinds:
            finite_cols.update(level_cols)
    check_cols = list(dict.fromkeys(check_cols))
    fcst = _clean(nw.from_native(df), check_cols).with_columns(
        (nw.col(c).is_finite() if c in finite_cols else ~nw.col(c).is_null())
        .fill_null(False)
        .alias(c)
        for c in check_cols
    )
    # only group the columns with gaps: complete forecasts are the common case
    check_cols = [c for c in check_cols if not fcst[c].all()]
    if check_cols:
        groups = fcst.group_by(_get_group_cols(df, id_col, cutoff_col)).agg(
            nw.col(*check_cols).max()
        )
        counts = groups.select((~nw.col(*check_cols)).sum()).to_dict(as_series=False)
        no_fcst = {m: int(n[0]) for m, n in counts.items() if n[0]}
        if no_fcst:
            unit = "(cutoff, series) pairs" if cutoff_col in df.columns else "series"
            warnings.warn(
                f"Forecast column(s) with no values for some {unit}: {no_fcst} "
                f"(out of {len(groups)} {unit}). Scores that use them may be null, "
                "`zero_division`, or computed from the remaining quantiles only.",
                UserWarning,
                stacklevel=2,
            )

    results_per_metric = []
    for (fn, meta, params, _), outputs in zip(specs, outputs_per_metric):
        accepted = inspect.signature(fn).parameters
        cols = dict(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
        )
        for out_name, kwargs in outputs:
            kwargs = {
                k: v
                for k, v in {**kwargs, **cols}.items()
                if k in accepted
                or k in params
                or (
                    k in ("id_col", "target_col")
                    and not isinstance(meta, StabilityMeta)
                )
            }
            result = fn(df=df, **kwargs)
            if agg_fn is not None and isinstance(meta, StabilityMeta):
                # a series' first cutoff has no previous cutoff to compare with, so its
                # null score isn't a missing one and must not poison the aggregate
                result = nw.from_native(result)
                first = nw.col(cutoff_col) == nw.col(cutoff_col).min().over(id_col)
                result = result.filter(~first).to_native()
            results_per_metric.append(ufp.assign_columns(result, "metric", out_name))
    if isinstance(df, pd.DataFrame):
        df = pd.concat(results_per_metric).reset_index(drop=True)
    else:
        df = pl.concat(results_per_metric, how="diagonal")

    id_cols = [c for c in (id_col, cutoff_col) if c in df.columns] + ["metric"]
    model_cols = [c for c in df.columns if c not in id_cols]
    df = df[id_cols + model_cols]
    group_cols = id_cols
    if agg_fn is not None:
        group_cols = id_cols[1:]  # exclude id_col
        if agg_fn == "weighted_mean":
            assert weights is not None
            df = _weighted_mean_agg(
                df=df,
                forecasts_df=forecasts_df,
                weights=weights,
                id_col=id_col,
                target_col=target_col,
                cutoff_col=cutoff_col,
                model_cols=model_cols,
                skipna=skipna,
            )
        else:
            df = _agg(df, agg_fn, model_cols, group_cols, skipna)
    return nw.maybe_reset_index(nw.from_native(df).sort(*group_cols)).to_native()
