"""Forecast stability: score each forecast against the previous cutoff's forecast
for the same date. A metric returns a `StabilitySpec` and the engine does the rest."""

from __future__ import annotations

import functools
import inspect
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, NamedTuple, Optional, ParamSpec, Union

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrameT

from ..losses._spec import ScaleContext, _clean

P = ParamSpec("P")

_INPUT_KINDS = ("point", "quantile", "quantiles")
_PREV = "__ufs_prev_"  # `__ufs_prev_{col}`: the older forecast of column `col`
_ORIGIN_PREV = "__ufs_origin_prev"  # cutoff of the older forecast
_SCALE = "__ufs_scale"


class Pair(NamedTuple):
    """A forecast and the one it revises, for the same id and date.

    `previous` and `current` are a column (point, quantile) or a list of columns
    (quantiles); `y` is the target, or None unless the metric uses it.
    """

    previous: Any
    current: Any
    y: Optional[nw.Expr]


RowFn = Callable[[Pair], nw.Expr]


@dataclass(frozen=True)
class StabilitySpec:
    """What a stability metric computes per `(cutoff, id)`.

    Args:
        rows: `pair -> expr` per pair, or a dict of named components.
        agg: `"mean"` or `"sum"` of every component over the cutoff's valid pairs.
        combine: `g -> expr` over the aggregates: `g["name"]`, `g.scale` and
            `g.n` (valid pairs). Defaults to the single component.
        scale: per-cutoff denominator, e.g. `seasonal_naive(...)` from the loss
            engine, computed on the history up to the cutoff `scale_origin` picks.
        scale_origin: `"previous"` (the older forecast's cutoff) or `"current"`.
    """

    rows: Union[RowFn, Dict[str, RowFn]]
    agg: str = "mean"
    combine: Optional[Callable[[_Agg], nw.Expr]] = None
    scale: Optional[Callable[[ScaleContext], Any]] = None
    scale_origin: str = "previous"

    def __post_init__(self):
        if self.agg not in ("mean", "sum"):
            raise ValueError(f"agg must be 'mean' or 'sum', got {self.agg!r}")
        if self.scale_origin not in ("previous", "current"):
            raise ValueError(
                f'scale_origin must be "previous" or "current", got {self.scale_origin!r}'
            )
        if isinstance(self.rows, dict):
            if not self.rows:
                raise ValueError("StabilitySpec rows must not be an empty dict")
            if len(self.rows) > 1 and self.combine is None:
                raise ValueError(
                    f"StabilitySpec with components {list(self.rows)} needs a "
                    "`combine` to turn them into one value"
                )


@dataclass(frozen=True)
class StabilityMeta:
    """What `@stability` records about a metric; read it with `stability_meta`.

    Args:
        input_kind: `"point"`, `"quantile"` or `"quantiles"`. It also sets how
            missing values are dropped: `point` and `quantile` drop a pair from
            every component when any input or component is missing; `quantiles`
            drops it only from the missing components (a missing target still
            drops it everywhere).
        uses_target: the rows read the target (`Pair.y`).
        needs_train: the metric takes a `train_df`.
    """

    input_kind: str = "point"
    uses_target: bool = False
    needs_train: bool = False

    def __post_init__(self):
        if self.input_kind not in _INPUT_KINDS:
            raise ValueError(
                f"input_kind must be one of {_INPUT_KINDS}, got {self.input_kind!r}"
            )


def stability_meta(fn: Callable) -> Optional[StabilityMeta]:
    """The `StabilityMeta` of a metric (unwrapping partials), or None."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return getattr(fn, "_stability_meta", None)


class _Stability:
    """Turn a function returning a `StabilitySpec` into a stability metric.

    Use as `@stability.point()`, `@stability.quantile()` or
    `@stability.quantiles()` on `define(df, models, id_col, time_col, cutoff_col, ...)`;
    the metric returns a frame of the same type as `df`, one row per
    `(cutoff, id)` and one column per model. `target_col` is required with
    `uses_target=True` or a `train_df` parameter.
    """

    __name__ = "stability"

    def __call__(
        self, *, input_kind: str = "point", uses_target: bool = False
    ) -> Callable[[Callable[P, StabilitySpec]], Callable[P, Any]]:
        StabilityMeta(input_kind)  # validates the kind when decorating

        def deco(define: Callable[P, StabilitySpec]) -> Callable[P, Any]:
            name = getattr(define, "__name__", repr(define))
            sig = inspect.signature(define)
            body: Callable[..., StabilitySpec] = define
            meta = StabilityMeta(input_kind, uses_target, "train_df" in sig.parameters)
            required = ["df", "models", "id_col", "time_col", "cutoff_col"]
            if uses_target or meta.needs_train:
                required.append("target_col")
            for param_name in required:
                if param_name not in sig.parameters:
                    raise TypeError(f"{name} must accept a `{param_name}` parameter")

            @functools.wraps(define)
            def run(*args: P.args, **kwargs: P.kwargs) -> Any:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                spec = body(*bound.args, **bound.kwargs)
                if not isinstance(spec, StabilitySpec):
                    raise TypeError(
                        f"{name} must return a StabilitySpec, got {type(spec).__name__}"
                    )
                return _run(spec, meta, bound.arguments)

            df_type = sig.parameters["df"].annotation
            if df_type is inspect.Parameter.empty:
                df_type = IntoDataFrameT
            setattr(run, "__signature__", sig.replace(return_annotation=df_type))
            run.__annotations__ = {**define.__annotations__, "return": df_type}
            setattr(run, "_stability_meta", meta)
            return run

        return deco

    point = functools.partialmethod(__call__, input_kind="point")
    """`@stability.point(...)`: one prediction column per model."""
    quantile = functools.partialmethod(__call__, input_kind="quantile")
    """`@stability.quantile(...)`: `models` maps a name to one quantile column."""
    quantiles = functools.partialmethod(__call__, input_kind="quantiles")
    """`@stability.quantiles(...)`: `models` maps a name to a list of quantile columns."""


stability = _Stability()


class _Agg:
    """What `combine` sees: the aggregated components of one model."""

    def __init__(self, i: int):
        self._i = i

    def _name(self, part: str) -> str:
        return f"__ufs_{self._i}_{part}"

    def __getitem__(self, component: str) -> nw.Expr:
        return nw.col(self._name(f"c_{component}"))

    @property
    def scale(self) -> nw.Expr:
        return nw.col(_SCALE)

    @property
    def n(self) -> nw.Expr:
        return nw.col(self._name("n"))


def _outputs(kind: str, args: Dict[str, Any]) -> Dict[str, list]:
    """Prediction columns each model reads (validates quantile counts)."""
    models = args["models"]
    if kind == "point":
        return {m: [m] for m in models}
    if kind == "quantile":
        return {k: [v] for k, v in models.items()}
    cols = {k: list(v) for k, v in models.items()}
    if "quantiles" in args:
        n = len(args["quantiles"])
        for model, pred_cols in cols.items():
            if len(pred_cols) != n:
                raise ValueError(
                    f"Got {n} quantiles, but model {model!r} has "
                    f"{len(pred_cols)} columns: {pred_cols}."
                )
    return cols


def _run(spec: StabilitySpec, meta: StabilityMeta, args: Dict[str, Any]) -> Any:
    id_col, time_col, cutoff_col = args["id_col"], args["time_col"], args["cutoff_col"]
    target = [args["target_col"]] if meta.uses_target else []
    outputs = _outputs(meta.input_kind, args)
    pred_cols = list(dict.fromkeys(c for cs in outputs.values() for c in cs))
    frame = _clean(nw.from_native(args["df"]), [*target, *pred_cols])
    lazy = isinstance(frame, nw.LazyFrame)
    pairs, origins = _pair_consecutive(
        frame, pred_cols, target, id_col, time_col, cutoff_col
    )
    group_cols = [cutoff_col, id_col]
    by_component = meta.input_kind == "quantiles"
    rows = spec.rows if isinstance(spec.rows, dict) else {"value": spec.rows}
    y = nw.col(target[0]) if target else None
    aggs = [_Agg(i) for i in range(len(outputs))]

    def shape(cs):
        exprs = [nw.col(c) for c in cs]
        return exprs if meta.input_kind == "quantiles" else exprs[0]

    raw = []
    for g, cols in zip(aggs, outputs.values()):
        pair = Pair(shape([_PREV + c for c in cols]), shape(cols), y)
        raw += [f(pair).alias(g._name(f"c_{c}")) for c, f in rows.items()]
        checked = (
            target if by_component else [*target, *cols, *(_PREV + c for c in cols)]
        )
        ok = nw.all_horizontal(
            *[~nw.col(c).is_null() for c in checked], nw.lit(True), ignore_nulls=False
        )
        raw.append(ok.alias(g._name("ok")))
    scored = pairs.lazy().select(*group_cols, *raw)

    masked: list[nw.Expr] = []
    comps, counts = [], []
    for g in aggs:
        names = [g._name(f"c_{c}") for c in rows]
        oks = [
            (nw.col(c).is_finite() & nw.col(g._name("ok"))).fill_null(False)
            for c in names
        ]
        if not by_component:
            oks = [nw.all_horizontal(*oks, ignore_nulls=False)] * len(oks)
        masked += [nw.when(ok).then(nw.col(c)).alias(c) for c, ok in zip(names, oks)]
        comps += names
        if spec.agg == "sum":  # a sum of no pairs is 0, so it needs the count
            n = nw.any_horizontal(*oks, ignore_nulls=False).cast(nw.Int64)
            masked.append(n.alias(g._name("n")))
            counts.append(nw.col(g._name("n")).sum())
    grouped = (
        scored.select(*group_cols, *masked)
        .group_by(*group_cols)
        .agg(getattr(nw.col(*comps), spec.agg)(), *counts)
    )
    if spec.scale is not None:
        grouped = grouped.join(_scale(spec, args, origins), on=group_cols, how="left")

    combine = spec.combine
    if combine is None:
        (only,) = rows  # `StabilitySpec` requires a `combine` for several components
        combine = lambda g_: g_[only]  # noqa: E731
    out = []
    for g, name in zip(aggs, outputs):
        value = combine(g)
        valid = value.is_finite()
        if spec.agg == "sum":
            valid = valid & (nw.col(g._name("n")) > 0)
        out.append(nw.when(valid.fill_null(False)).then(value).alias(name))
    result = grouped.select(*group_cols, *out)
    # the first cutoff of each serie has nothing to compare with: a null row
    result = (
        frame.lazy()
        .select(*group_cols)
        .unique()
        .join(result, on=group_cols, how="left")
        .sort(*group_cols)
    )
    if lazy:
        return result.to_native()
    return nw.maybe_reset_index(result.collect()).to_native()


def _scale(spec: StabilitySpec, args: Dict[str, Any], origins: Any) -> Any:
    """`spec.scale` per `(cutoff, id)`, on the history up to `scale_origin`'s cutoff."""
    assert spec.scale is not None
    id_col, cutoff_col = args["id_col"], args["cutoff_col"]
    key = cutoff_col if spec.scale_origin == "current" else _ORIGIN_PREV
    train = args.get("train_df")
    windows = origins.select(id_col, nw.col(key).alias(cutoff_col)).unique()
    ctx = ScaleContext(
        df=windows,
        train_df=None if train is None else nw.from_native(train).lazy(),
        id_col=id_col,
        time_col=args["time_col"],
        target_col=args["target_col"],
        group_cols=[cutoff_col, id_col],
    )
    scale = nw.from_native(spec.scale(ctx)).lazy()
    scale = scale.select(
        nw.col(cutoff_col).alias(key), id_col, nw.col("scale").alias(_SCALE)
    )
    return origins.join(scale, on=[id_col, key]).select(cutoff_col, id_col, _SCALE)


def _pair_consecutive(
    frame: Any,
    pred_cols: list,
    target_cols: list,
    id_col: str,
    time_col: str,
    cutoff_col: str,
    checks: bool = True,
) -> tuple[Any, Any]:
    """Pair each forecast with the one from the serie's previous cutoff, same date.

    Returns `(pairs, origins)`. `pairs` holds `id_col`, `time_col`, `cutoff_col`
    (the newer cutoff), `_ORIGIN_PREV` (the older one), each prediction column `c`
    (newer forecast), `_PREV + c` (older forecast) and the target. `origins` has
    one row per `(id, cutoff)` with its previous cutoff, for every cutoff but the
    first of each serie.

    `checks` raises when no date is forecast from two consecutive cutoffs and warns
    about uneven cutoffs; both are skipped on a lazy frame, as they would need to
    read the data.
    """
    if cutoff_col not in frame.columns:
        raise ValueError(
            "Forecast stability metrics compare forecasts across cutoffs, but `df` "
            f"has no '{cutoff_col}' column. Pass cross-validation output."
        )
    lazy = isinstance(frame, nw.LazyFrame)
    dtype = frame.collect_schema()[cutoff_col]
    prev = nw.col(cutoff_col).shift(1).over(id_col, order_by=cutoff_col)
    origins = (
        frame.select(id_col, cutoff_col)
        .unique()
        .with_columns(prev.alias(_ORIGIN_PREV))
        .filter(~nw.col(_ORIGIN_PREV).is_null())
        # pandas turns an int cutoff into float to hold the first cutoff's null
        .with_columns(nw.col(_ORIGIN_PREV).cast(dtype))
    )
    current = frame.select(id_col, time_col, cutoff_col, *pred_cols).join(
        origins, on=[id_col, cutoff_col]
    )
    # the target comes from the older forecast's row, as before the move to this package
    previous = frame.select(
        id_col,
        time_col,
        nw.col(cutoff_col).alias(_ORIGIN_PREV),
        *target_cols,
        *[nw.col(c).alias(_PREV + c) for c in pred_cols],
    )
    pairs = current.join(previous, on=[id_col, time_col, _ORIGIN_PREV])
    if checks and not lazy:
        _warn_uneven_cutoffs(frame, origins, id_col, time_col, cutoff_col)
        if pairs.shape[0] == 0:
            raise ValueError(
                "No target date is forecasted from two consecutive cutoffs, so "
                "forecast stability is undefined. Run cross-validation with more "
                "than one window and a `step_size` smaller than the horizon."
            )
    return pairs, origins.lazy()


def _warn_uneven_cutoffs(
    df: nw.DataFrame, origins: nw.DataFrame, id_col: str, time_col: str, cutoff_col: str
) -> None:
    """Warn about series with a pair spanning more steps than the usual one in `df`.

    A step is the number of forecast periods between consecutive cutoffs of a serie.
    The usual step is the most common one (the smallest on ties), so a window that
    lost a row is not mistaken for the spacing. A single gap in a run where every
    serie shares it cannot be detected.
    """
    steps = (
        origins.join(
            df.select(id_col, time_col, nw.col(cutoff_col).alias(_ORIGIN_PREV)),
            on=[id_col, _ORIGIN_PREV],
        )
        .filter(nw.col(time_col) <= nw.col(cutoff_col))
        .group_by(id_col, _ORIGIN_PREV)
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
            f"{uneven[:3]}), so some forecasts are compared across more than one "
            "step. Each forecast is compared with the previous available cutoff on "
            "the dates both forecast.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _external_stacklevel() -> int:
    """`stacklevel` that points a warning at the first frame outside `utilsforecast`."""
    package = os.path.dirname(os.path.dirname(__file__)) + os.sep
    frame = sys._getframe(1)  # the function calling `warnings.warn`
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(package):
        frame = frame.f_back
        level += 1
    return level
