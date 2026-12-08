"""Model performance evaluation"""

__all__ = ["evaluate"]


import inspect
import re
import reprlib
import warnings
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, get_origin

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd

import utilsforecast.processing as ufp

from ._loss_spec import LossMeta, _get_group_cols, loss_meta
from .compat import AnyDFType, DFType, DistributedDFType, pl, pl_DataFrame

_WEIGHT_COL = "__utilsforecast_weight"


def _function_name(f: Callable):
    if hasattr(f, "func"):
        # partial fn
        name = f.func.__name__
    else:
        name = f.__name__
    return name


# arguments `evaluate` passes to every loss itself
_SUPPLIED = {
    "df",
    "models",
    "id_col",
    "target_col",
    "cutoff_col",
    "time_col",
    "train_df",
    "q",
    "quantiles",
    "level",
}


def _as_loss(
    metric: Callable,
) -> Optional[Tuple[Callable, LossMeta, Dict[str, Any]]]:
    """The loss behind `metric` (unwrapping partials), its meta and bound params.

    The params are checked against the signature of the function that receives
    them: the decorated function for `@loss`, the wrapped one for
    `loss.from_function` (`inspect.signature` follows `__wrapped__`)."""
    meta = loss_meta(metric)
    if meta is None:
        return None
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
    if not any(p.kind is p.VAR_KEYWORD for p in sig.values()):
        unknown = sorted(set(params) - set(sig))
        if unknown:
            raise TypeError(f"{name} got unexpected keyword arguments: {unknown}")
    missing = [
        n
        for n, p in sig.items()
        if p.default is p.empty
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        and n not in _SUPPLIED
        and n not in params
    ]
    if missing:
        raise TypeError(f"{name} is missing required arguments: {missing}")
    return metric, meta, params


def _metric_names(
    name: str,
    kind: str,
    params: Dict[str, Any],
    level: Optional[List[int]],
    models: List[str],
) -> List[Tuple[str, Dict[str, Any]]]:
    """(metric name, call kwargs) for every output of a loss, per `input_kind`."""
    if "baseline" in params:
        name = f"{name}_{params['baseline']}"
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
                out.append((f"{name}_q{q}", {**params, "q": q, "models": q_models}))
        else:
            raise ValueError(f"Unknown input_kind: {kind}")
    return out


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
        weights_df = (
            nw.from_native(df)
            .group_by(*group_cols)
            .agg(nw.col(target_col).sum().alias(_WEIGHT_COL))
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
    group_cols: List[str],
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
                (nw.col(model) / nw.col(effective_weight_col)).alias(model)
                for model, effective_weight_col in zip(
                    model_cols, effective_weight_cols
                )
            ]
        )
        .select(*group_cols, *model_cols)
        .sort(*group_cols)
        .to_native()
    )


def _evaluate_legacy(
    metric: Callable,
    df: DFType,
    model_cols: List[str],
    train_df: Optional[DFType],
    level: Optional[List[int]],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
) -> List[DFType]:
    """Run a plain-function metric, reading its needs from its signature."""
    func = metric
    while isinstance(func, partial):
        func = func.func
    if getattr(func, "__module__", None) != "utilsforecast.losses":
        warnings.warn(
            "Passing plain functions as metrics is deprecated; decorate them with "
            "`@loss` or wrap them with `loss.from_function` (plain functions will "
            "stop being accepted in 2.0).",
            FutureWarning,
            stacklevel=3,
        )
    results = []
    metric_name = _function_name(metric)
    kwargs = dict(df=df, models=model_cols, id_col=id_col, target_col=target_col)
    metric_params = inspect.signature(metric).parameters
    if "train_df" in metric_params:
        kwargs["train_df"] = train_df
    for col_param, col in (("cutoff_col", cutoff_col), ("time_col", time_col)):
        if col_param in metric_params:
            kwargs[col_param] = col
    if "baseline" in metric_params:
        metric_name = f"{metric_name}_{metric_params['baseline'].default}"
    if "q" in metric_params or metric_params["models"].annotation is Dict[str, str]:
        assert level is not None  # we've already made sure of this above
        for lvl in level:
            quantiles = _quantiles_from_levels([lvl])
            for q, side in zip(quantiles, ["lo", "hi"]):
                kwargs["models"] = {
                    model: f"{model}-{side}-{lvl}" for model in model_cols
                }
                if "q" in metric_params:
                    # this is for calibration, since it uses the predictions for q
                    # but doesn't use it
                    kwargs["q"] = q
                result = metric(**kwargs)
                result = ufp.assign_columns(result, "metric", f"{metric_name}_q{q}")
                results.append(result)
    elif "quantiles" in metric_params:
        assert level is not None  # we've already made sure of this above
        quantiles = _quantiles_from_levels(level)
        kwargs["quantiles"] = quantiles
        kwargs["models"] = {
            model: _models_from_levels(model, level) for model in model_cols
        }
        result = metric(**kwargs)
        result = ufp.assign_columns(result, "metric", metric_name)
        results.append(result)
    elif "level" in metric_params:
        assert level is not None  # we've already made sure of this above
        for lvl in level:
            kwargs["level"] = lvl
            result = metric(**kwargs)
            result = ufp.assign_columns(result, "metric", f"{metric_name}_level{lvl}")
            results.append(result)
    else:
        result = metric(**kwargs)
        result = ufp.assign_columns(result, "metric", metric_name)
        results.append(result)
    return results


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
) -> pd.DataFrame:
    group_cols = _get_group_cols(df, id_col, cutoff_col)
    if "_in_sample" in df:
        in_sample_mask = df["_in_sample"]
        train_df = df.loc[in_sample_mask, [*group_cols, time_col, target_col]]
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
    df_cols = fa.get_column_names(df)
    group_cols: list[str] = _get_group_cols(df, id_col, cutoff_col)
    if train_df is not None:
        # align columns in order to vstack them
        def assign_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
            return df.assign(**cols)

        train_cols = [*group_cols, time_col, target_col]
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
        df = fa.union(train_df, df)

    if models is None:
        model_cols = _get_model_cols(df_cols, id_col, time_col, target_col, cutoff_col)
    else:
        model_cols = models
    models_schema = ",".join(f"{m}:double" for m in model_cols)
    result_schema = (
        fa.get_schema(df).extract(*group_cols) + "metric:str" + models_schema
    )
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
        ),
        partition={"by": group_cols, "algo": "coarse"},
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
    agg_by: Optional[List[str]] = None,
) -> AnyDFType:
    """Evaluate forecast using different metrics.

    Args:
        df (pandas, polars, dask or spark DataFrame): Forecasts to evaluate.
            Must have `id_col`, `time_col`, `target_col` and models' predictions.
        metrics (list of callable): Losses to compute: functions decorated with
            `@loss` or wrapped with `loss.from_function`, or `functools.partial`s
            of them, whose keywords are passed as the loss parameters (e.g.
            `partial(mase, seasonality=7)`). Plain functions with arguments
            `df`, `models`, `id_col`, `target_col` and optionally `train_df` are
            deprecated: decorate them with `@loss` or wrap them with
            `loss.from_function`.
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
        agg_by (list of str, optional): Keys kept when aggregating with `agg_fn`,
            any subset of `[id_col, cutoff_col]`. `[]` gives one row per metric,
            `[id_col]` one row per series and metric across cutoffs. The
            aggregation is one step over the per-(id, cutoff) scores, so with
            uneven cutoffs series are weighted by their number of cutoffs. With
            `agg_fn='weighted_mean'`, `agg_by=[id_col]` and per-series weights,
            the weights are constant within each group and the result equals a
            plain mean, but a series whose weight is 0 raises the "sum of
            weights ... must be different from zero" error. If `None`, keeps
            `cutoff_col` when present. Defaults to None.

    Returns:
        pandas, polars, dask or spark DataFrame: Metrics with one row per
            (id, cutoff, metric) combination and one column per model. If
            `agg_fn` is not `None`, there is one row per metric and each key in
            `agg_by` (by default per metric and cutoff, if present).
    """
    if weights is not None and agg_fn != "weighted_mean":
        raise ValueError("`weights` can only be used with `agg_fn='weighted_mean'`.")
    if agg_fn == "weighted_mean" and weights is None:
        raise ValueError("`agg_fn='weighted_mean'` requires setting `weights`.")
    if agg_by is not None:
        if agg_fn is None:
            raise ValueError("`agg_by` requires setting `agg_fn`.")
        invalid = set(agg_by) - {id_col, cutoff_col}
        if invalid:
            raise ValueError(
                f"`agg_by` must be a subset of {[id_col, cutoff_col]}, "
                f"got {sorted(invalid)}."
            )
        if cutoff_col in agg_by and cutoff_col not in df.columns:
            raise ValueError(
                f"`agg_by` contains '{cutoff_col}', but `df` has no such column."
            )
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
            m
            for m, spec in zip(metrics, specs)
            if (
                spec[1].input_kind != "point"
                if spec is not None
                else get_origin(inspect.signature(m).parameters["models"].annotation)
                is dict
            )
        ]
        if requires_level:
            raise ValueError(
                f"The following metrics require setting `level`: {requires_level}"
            )

    # y_train
    y_train_metrics = list(
        dict.fromkeys(
            _function_name(m)
            for m, spec in zip(metrics, specs)
            if (
                spec[1].needs_train
                if spec is not None
                else "train_df" in inspect.signature(m).parameters
            )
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

    results_per_metric = []
    for metric, spec in zip(metrics, specs):
        if spec is None:
            results_per_metric.extend(
                _evaluate_legacy(
                    metric,
                    df=df,
                    model_cols=model_cols,
                    train_df=train_df,
                    level=level,
                    id_col=id_col,
                    time_col=time_col,
                    target_col=target_col,
                    cutoff_col=cutoff_col,
                )
            )
            continue
        fn, meta, params = spec
        # what the callable itself accepts: a `loss.from_function` wrapper takes
        # every column argument, a `@loss` function only the ones it declares
        accepted = inspect.signature(fn, follow_wrapped=False).parameters
        takes_any = any(p.kind is p.VAR_KEYWORD for p in accepted.values())
        cols = dict(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
        )
        outputs = _metric_names(fn.__name__, meta.input_kind, params, level, model_cols)
        for name, kwargs in outputs:
            kwargs = {
                k: v
                for k, v in {**kwargs, **cols}.items()
                if takes_any or k in accepted
            }
            result = fn(df=df, **kwargs)
            results_per_metric.append(ufp.assign_columns(result, "metric", name))
    if isinstance(df, pd.DataFrame):
        df = pd.concat(results_per_metric).reset_index(drop=True)
    else:
        df = pl.concat(results_per_metric, how="diagonal")

    if cutoff_col in df.columns:
        id_cols = [id_col, cutoff_col, "metric"]
    else:
        id_cols = [id_col, "metric"]

    model_cols = [c for c in df.columns if c not in id_cols]
    df = df[id_cols + model_cols]
    if agg_fn is not None:
        if agg_by is None:
            group_cols = id_cols[1:]  # exclude id_col
        else:
            group_cols = [c for c in id_cols if c in agg_by or c == "metric"]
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
                group_cols=group_cols,
            )
        else:
            df = ufp.group_by_agg(
                df,
                by=group_cols,
                aggs={m: agg_fn for m in model_cols},
                maintain_order=True,
            )
    return df
