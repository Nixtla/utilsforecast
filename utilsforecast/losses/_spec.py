"""Declarative losses: a loss returns a `Spec` and the engine does the rest."""

from __future__ import annotations

import functools
import inspect
import operator
import os
import sys
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    ParamSpec,
    Union,
    overload,
)

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrameT

P = ParamSpec("P")
RowFn = Callable[[nw.Expr, Any], nw.Expr]

_INPUT_KINDS = ("point", "quantile", "quantiles", "interval")
_RESERVED = ("_n", "_ok", "_complete")  # engine columns, see _Groups._name
_SCALE = "__ufl_scale"
_N_ROWS = "__ufl_rows"


@dataclass(frozen=True)
class Spec:
    """What a loss computes.

    Args:
        rows: `(y, pred) -> expr` per row, or a dict of named components.
            `pred` is a column (point, quantile), a `(lo, hi)` pair (interval)
            or a list of columns (quantiles).
        agg: `"mean"` or `"sum"`, applied to every component per group.
        combine: `g -> expr` over the aggregated components: `g["name"]`,
            `g.scale` and, for sums, `g.n` (valid rows in the group).
            Defaults to the single component (a single callable `rows` has
            one component named `"value"`).
        scale: per-group denominator, e.g. `seasonal_naive(...)`: a
            `ScaleContext -> frame` returning one row per group with the
            group columns and a `"scale"` column, on the same backend as `df`.
        mask: `"row"` drops a row from every component when any input or
            component of it is missing; `"component"` drops it only from the
            components that are missing (a missing target still drops it
            everywhere), e.g. one component per quantile.
    """

    rows: Union[RowFn, Dict[str, RowFn]]
    agg: str = "mean"
    combine: Optional[Callable[[_Groups], nw.Expr]] = None
    scale: Optional[Callable[["ScaleContext"], Any]] = None
    mask: str = "row"

    def __post_init__(self):
        if self.agg not in ("mean", "sum"):
            raise ValueError(f"Spec agg must be 'mean' or 'sum', got {self.agg!r}")
        if self.mask not in ("row", "component"):
            raise ValueError(
                f"Spec mask must be 'row' or 'component', got {self.mask!r}"
            )
        if isinstance(self.rows, dict):
            if not self.rows:
                raise ValueError("Spec rows must not be an empty dict")
            bad = set(self.rows) & set(_RESERVED)
            if bad:
                raise ValueError(
                    f"Spec component names {sorted(bad)} are reserved by the engine"
                )
            if len(self.rows) > 1 and self.combine is None:
                raise ValueError(
                    f"Spec with components {list(self.rows)} needs a `combine` "
                    "to turn them into one value"
                )


def safe_div(num: nw.Expr, den: nw.Expr, zero_division: Optional[float]) -> nw.Expr:
    """`num / den`; a zero `den` gives null, or `zero_division` when set.

    Args:
        num: numerator expression.
        den: denominator expression.
        zero_division: value to return where `den` is zero; `None` gives null.
    """
    if zero_division is None:
        return num / nw.when(den != 0).then(den)
    return nw.when(den == 0).then(nw.lit(zero_division)).otherwise(num / den)


@dataclass(frozen=True)
class LossMeta:
    """What `@loss` records about a loss; read it with `loss_meta`.

    Args:
        input_kind: `"point"`, `"quantile"`, `"quantiles"` or `"interval"`.
        needs_train: the loss reads `train_df`.
    """

    input_kind: str = "point"
    needs_train: bool = False

    def __post_init__(self):
        if self.input_kind not in _INPUT_KINDS:
            raise ValueError(
                f"input_kind must be one of {_INPUT_KINDS}, got {self.input_kind!r}"
            )


def loss_meta(fn: Callable) -> Optional[LossMeta]:
    """The `LossMeta` of a loss (unwrapping partials), or None for a plain function."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return getattr(fn, "_loss_meta", None)


class _Loss:
    """Turn a function returning a `Spec` into a loss with the same signature.

    Use as `@loss.point(...)`, `@loss.quantile(...)`, `@loss.quantiles(...)` or
    `@loss.interval(...)` (or `@loss(input_kind=...)`),
    with or without the parentheses, on
    `define(df, models, id_col, target_col, ..., *, skipna)`,
    which must return a `Spec`; the decorated loss returns a DataFrame of the same
    type as `df`, one row per `(cutoff, id)` and one column per model.

    Args:
        input_kind: what each model's predictions are: `"point"` (one column per
            model), `"quantile"` (`models` maps a name to one column),
            `"quantiles"` (`models` maps a name to a list of columns) or
            `"interval"` (`{model}-lo-{level}` / `{model}-hi-{level}` columns).
        needs_train: the loss reads `train_df` (and `time_col`), e.g. for a
            `seasonal_naive` scale.
    """

    __name__ = "loss"

    @overload
    def __call__(
        self,
        define: Callable[P, Spec],
        /,
        *,
        input_kind: str = ...,
        needs_train: bool = ...,
    ) -> Callable[P, Any]: ...

    @overload
    def __call__(
        self,
        define: None = None,
        /,
        *,
        input_kind: str = ...,
        needs_train: bool = ...,
    ) -> Callable[[Callable[P, Spec]], Callable[P, Any]]: ...

    def __call__(
        self,
        define: Optional[Callable] = None,
        /,
        *,
        input_kind: str = "point",
        needs_train: bool = False,
    ) -> Any:
        meta = LossMeta(input_kind, needs_train)

        def deco(define: Callable[P, Spec]) -> Callable[P, Any]:
            name = getattr(define, "__name__", repr(define))
            sig = inspect.signature(define)
            body: Callable[..., Spec] = define  # called with bound arguments
            required = ["df", "models", "id_col", "target_col", "skipna"]
            if needs_train:
                required += ["time_col", "train_df"]
            if input_kind == "interval":
                required.append("level")
            for param_name in required:
                if param_name not in sig.parameters:
                    raise TypeError(f"{name} must accept a `{param_name}` parameter")
            for toggle in ("skipna", "zero_division"):
                param = sig.parameters.get(toggle)
                if param is not None and param.kind is not param.KEYWORD_ONLY:
                    raise TypeError(f"{name}: `{toggle}` must be keyword-only")

            @functools.wraps(define)
            def run(*args: P.args, **kwargs: P.kwargs) -> Any:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                spec = body(*bound.args, **bound.kwargs)
                if not isinstance(spec, Spec):
                    raise TypeError(
                        f"{name} must return a Spec, got {type(spec).__name__}"
                    )
                return _Call(spec, meta, bound.arguments).run()

            df_type = sig.parameters["df"].annotation
            if df_type is inspect.Parameter.empty:
                df_type = IntoDataFrameT
            setattr(run, "__signature__", sig.replace(return_annotation=df_type))
            # a new dict: `functools.wraps` shares `define`'s annotations
            run.__annotations__ = {**define.__annotations__, "return": df_type}
            setattr(run, "_loss_meta", meta)
            return run

        # bare `@loss.point` passes the function itself
        return deco if define is None else deco(define)

    # Layer 1, by name: what each model's predictions are. Every kind takes
    # `needs_train`; the `Spec` the body returns is layer 2.
    point = functools.partialmethod(__call__, input_kind="point")
    """`@loss.point(...)`: one prediction column per model."""
    quantile = functools.partialmethod(__call__, input_kind="quantile")
    """`@loss.quantile(...)`: `models` maps a name to one quantile column."""
    quantiles = functools.partialmethod(__call__, input_kind="quantiles")
    """`@loss.quantiles(...)`: `models` maps a name to a list of quantile columns."""
    interval = functools.partialmethod(__call__, input_kind="interval")
    """`@loss.interval(...)`: `{model}-lo-{level}` / `{model}-hi-{level}` columns."""


loss = _Loss()


class _Groups:
    def __init__(self, i: int):
        self._i = i

    def _name(self, part: str) -> str:
        """Temp column of this output: a component, or one of `_RESERVED`."""
        return f"__ufl_{self._i}_{part}"

    def __getitem__(self, component: str) -> nw.Expr:
        return nw.col(self._name(component))

    @property
    def scale(self) -> nw.Expr:
        return nw.col(_SCALE)

    @property
    def n(self) -> nw.Expr:
        return nw.col(self._name("_n"))


def _external_stacklevel() -> int:
    """`stacklevel` that points a warning at the first frame outside `utilsforecast`."""
    package = os.path.dirname(os.path.dirname(__file__)) + os.sep
    frame = sys._getframe(1)  # the function calling `warnings.warn`
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(package):
        frame = frame.f_back
        level += 1
    return level


def _get_group_cols(df: Any, id_col: str, cutoff_col: str) -> list[str]:
    return [cutoff_col, id_col] if cutoff_col in df.columns else [id_col]


def _clean(frame, cols: list):
    """Widen float16 and cast non-floats; on polars, also turn NaN into null."""
    schema = frame.collect_schema()
    is_pandas = frame.implementation.is_pandas_like()
    # Older Narwhals reports float16 as Unknown, which is already cast below.
    float16 = getattr(nw, "Float16", None)
    exprs = []
    for c in cols:
        dtype = schema[c]
        if not dtype.is_float():
            exprs.append(nw.col(c).cast(nw.Float64))
        elif dtype == float16:
            col = nw.col(c).cast(nw.Float64)
            exprs.append(col if is_pandas else col.fill_nan(None))
        elif not is_pandas:  # pandas already treats NaN as missing
            exprs.append(nw.col(c).fill_nan(None))
    return frame.with_columns(exprs) if exprs else frame


@dataclass(frozen=True)
class ScaleContext:
    """What a `Spec` scale receives.

    Args:
        df: the forecast frame (narwhals `LazyFrame`, inputs cast to float).
        train_df: `train_df` as a narwhals `LazyFrame`, or `None` if the loss
            takes no `train_df`.
        id_col: column identifying each series.
        time_col: column with the timestamps, or `None` if the loss takes none.
        target_col: column with the target.
        group_cols: the columns the result is grouped by: `[cutoff_col, id_col]`
            when `df` has a cutoff column, else `[id_col]`.
    """

    df: Any
    train_df: Any
    id_col: str
    time_col: Optional[str]
    target_col: str
    group_cols: List[str]


def _outputs(kind: str, args: Mapping[str, Any]) -> Dict[str, list]:
    """Prediction columns each output reads (validates quantile counts)."""
    models = args["models"]
    if kind == "point":
        return {m: [m] for m in models}
    if kind == "quantile":
        return {k: [v] for k, v in models.items()}
    if kind == "quantiles":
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
    lv = args["level"]
    return {m: [f"{m}-lo-{lv}", f"{m}-hi-{lv}"] for m in models}


class _Call:
    """One call of a declared loss: its arguments and the frame prepared from them."""

    def __init__(self, spec: Spec, meta: LossMeta, args: Mapping[str, Any]):
        self.spec, self.meta, self.args = spec, meta, args
        self.skipna = args["skipna"]
        if not isinstance(self.skipna, bool):
            raise TypeError(f"skipna must be a bool, got {self.skipna!r}")
        self.id_col, self.target_col = args["id_col"], args["target_col"]
        self.time_col: Any = args.get("time_col")
        self.cutoff_col = args.get("cutoff_col", "cutoff")
        self.outputs = _outputs(meta.input_kind, args)
        pred_cols = list(dict.fromkeys(c for cs in self.outputs.values() for c in cs))
        frame = _clean(nw.from_native(args["df"]), [self.target_col, *pred_cols])
        self.lazy = isinstance(frame, nw.LazyFrame)
        self.frame = frame
        self.group_cols = _get_group_cols(frame, self.id_col, self.cutoff_col)

    def _pred(self, cols: list) -> Any:
        """`pred` as `rows` sees it."""
        exprs = [nw.col(c) for c in cols]
        if self.meta.input_kind == "quantiles":
            return exprs
        if self.meta.input_kind == "interval":
            return tuple(exprs)
        return exprs[0]

    def run(self) -> Any:
        spec, skipna = self.spec, self.skipna
        by_component = spec.mask == "component"
        target, group_cols = [self.target_col], self.group_cols
        groups = [_Groups(i) for i in range(len(self.outputs))]
        frame = self.frame.lazy()
        rows = spec.rows if isinstance(spec.rows, dict) else {"value": spec.rows}
        y = nw.col(self.target_col)

        raw = []
        for grp, cols in zip(groups, self.outputs.values()):
            pred = self._pred(cols)
            raw += [f(y, pred).alias(grp._name(c)) for c, f in rows.items()]
            checked = target if by_component else [*target, *cols]
            inputs_ok = nw.all_horizontal(
                *[~nw.col(c).is_null() for c in checked], ignore_nulls=False
            )
            raw.append(inputs_ok.alias(grp._name("_ok")))
        frame = frame.select(*group_cols, *raw)
        scale = None
        if spec.scale is not None:
            train = self.args.get("train_df")
            ctx = ScaleContext(
                df=self.frame.lazy(),
                train_df=None if train is None else nw.from_native(train).lazy(),
                id_col=self.id_col,
                time_col=self.time_col,
                target_col=self.target_col,
                group_cols=list(group_cols),
            )
            scale = nw.from_native(spec.scale(ctx)).lazy()
            if "scale" not in scale.collect_schema():
                raise ValueError('A Spec scale must return a "scale" column')
            scale = scale.select(*group_cols, nw.col("scale").alias(_SCALE))

        g = _aggregate(
            frame,
            group_cols,
            list(self.outputs),
            list(rows),
            agg=spec.agg,
            by_component=by_component,
            combine=spec.combine,
            scale=scale,
            skipna=skipna,
        )
        result = g.sort(*group_cols)
        if self.lazy:
            return result.to_native()
        return nw.maybe_reset_index(result.collect()).to_native()


def _aggregate(
    frame: Any,
    group_cols: list,
    outputs: list,
    components: list,
    *,
    agg: str,
    by_component: bool,
    combine: Optional[Callable[[_Groups], nw.Expr]],
    scale: Any = None,
    skipna: bool = True,
) -> Any:
    """Mask, aggregate and combine scored rows: one column per output, per group.

    `frame` is lazy and holds `group_cols` and, for output `i`, a column
    `_Groups(i)._name(c)` per component `c` and `_Groups(i)._name("_ok")` (the
    row's inputs are present). `scale`, if given, is a lazy frame with
    `group_cols` and `_SCALE`. Shared with `forecast_stability`.
    """
    groups = [_Groups(i) for i in range(len(outputs))]
    schema = frame.collect_schema()

    # a mean of no rows is already null, a sum is 0: sums need the count
    need_counts = agg == "sum" or not skipna
    masked: list[nw.Expr] = []
    all_comps, counts = [], []
    if not skipna:
        counts.append(nw.len().alias(_N_ROWS))
    for grp in groups:
        comps = [grp._name(c) for c in components]
        vals = [
            nw.col(c) if schema[c].is_float() else nw.col(c).cast(nw.Float64)
            for c in comps
        ]
        oks = [v.is_finite() & nw.col(grp._name("_ok")) for v in vals]
        oks = [ok.fill_null(False) for ok in oks]
        if not by_component:
            oks = [nw.all_horizontal(*oks, ignore_nulls=False)] * len(oks)
        masked += [nw.when(ok).then(v).alias(c) for c, v, ok in zip(comps, vals, oks)]
        all_comps += comps
        if need_counts:
            any_ok = nw.any_horizontal(*oks, ignore_nulls=False)
            masked.append(any_ok.cast(nw.Int64).alias(grp._name("_n")))
            counts.append(nw.col(grp._name("_n")).sum())
        if not skipna:
            all_ok = nw.all_horizontal(*oks, ignore_nulls=False)
            masked.append(all_ok.cast(nw.Int64).alias(grp._name("_complete")))
            counts.append(nw.col(grp._name("_complete")).sum())

    aggs = [getattr(nw.col(*all_comps), agg)(), *counts]
    g = frame.select(*group_cols, *masked).group_by(*group_cols).agg(*aggs)
    if scale is not None:
        g = g.join(scale, on=group_cols, how="left")

    if combine is None:
        (only,) = components  # specs require a `combine` for several components
        combine = lambda g_: g_[only]  # noqa: E731
    out = []
    for grp, name in zip(groups, outputs):
        value = combine(grp)
        valid = value.is_finite()
        if need_counts:
            valid = valid & (nw.col(grp._name("_n")) > 0)
        if not skipna:
            valid = valid & (nw.col(grp._name("_complete")) == nw.col(_N_ROWS))
        out.append(nw.when(valid.fill_null(False)).then(value).alias(name))
    return g.select(*group_cols, *out)


def _train_scale(value: Callable[[nw.Expr, ScaleContext, list], nw.Expr]):
    """Scale: mean of `value(y, ctx, lag_over)` over each training window."""

    def scale(ctx: ScaleContext):
        id_col, time_col, target_col = ctx.id_col, ctx.time_col, ctx.target_col
        group_cols, frame, train = ctx.group_cols, ctx.df, ctx.train_df
        if train is None or time_col is None:
            raise TypeError(
                "seasonal_naive and in_sample_mean need a loss declared with "
                "needs_train=True"
            )
        per_cutoff = len(group_cols) == 2 and group_cols[0] in train.collect_schema()
        lag_over = group_cols if per_cutoff else [id_col]
        train = _clean(train.select(*lag_over, time_col, target_col), [target_col])
        expr = value(nw.col(target_col), ctx, lag_over).cast(nw.Float64)
        train = train.with_columns(expr.alias(_SCALE)).select(
            *lag_over, time_col, _SCALE
        )
        if len(group_cols) == 2 and not per_cutoff:
            # every window starts at the series start, so the lag over the whole
            # series equals the lag inside each window
            cutoff_col = group_cols[0]
            cutoffs = frame.select(*group_cols).unique()
            train = train.join(cutoffs, on=id_col).filter(
                nw.col(time_col) <= nw.col(cutoff_col)
            )
        finite = nw.col(_SCALE).is_finite().fill_null(False)
        return train.group_by(*group_cols).agg(
            nw.when(finite).then(nw.col(_SCALE)).mean().alias("scale")
        )

    return scale


def seasonal_naive(row: RowFn, seasonality: int):
    """Scale: mean of `row(y, seasonal naive)` over each training window.

    Use as `Spec(scale=...)` in a loss with `needs_train=True`. The naive
    forecast is the target `seasonality` steps earlier in `train_df`; a zero
    scale or a series missing from `train_df` gives null.

    Args:
        row: `(y, naive) -> expr` computed per training row, e.g.
            `lambda y, naive: (y - naive).abs()`.
        seasonality: lag of the naive forecast, e.g. the loss's own
            `seasonality` argument.
    """
    try:
        seasonality = operator.index(seasonality)  # ints, numpy ints included
    except TypeError:
        raise TypeError(f"seasonality must be an int, got {seasonality!r}") from None
    if seasonality < 1:
        raise ValueError(f"seasonality must be positive, got {seasonality}")
    return _train_scale(
        lambda y, ctx, over: row(
            y, y.shift(seasonality).over(*over, order_by=ctx.time_col)
        )
    )


def in_sample_mean():
    """Scale: mean of the target over each training window.

    Use as `Spec(scale=in_sample_mean())` in a loss with `needs_train=True`;
    a zero scale or a series missing from `train_df` gives null.
    """
    return _train_scale(lambda y, ctx, over: y)  # noqa: ARG005
