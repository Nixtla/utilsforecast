"""Declarative losses: a loss returns a `Spec` and the engine does the rest.

Every `Spec` loss handles inputs and outputs the same way:

* integer inputs are cast to float and NaN is treated as null, on any backend;
* a row counts for a model only if the target, every prediction column it
  reads and every component it produces are present and finite, so all
  components of a model aggregate over the same rows;
* a group without valid rows, and any non-finite result (e.g. a zero
  division), gives null;
* the output is sorted by `(cutoff, id)` with a fresh index;
* a polars `LazyFrame` `df` gives a lazy output and `train_df` may be lazy too
  (use the same backend for both); only the ids missing from `train_df` are
  collected, and revision losses skip the "no consecutive cutoffs" error and
  the uneven-cutoff warning. Other lazy backends (e.g. dask) are not supported.
"""

from __future__ import annotations

import functools
import inspect
import operator
import os
import reprlib
import sys
import warnings
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    ParamSpec,
    Sequence,
    Union,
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
            or a list of columns (quantiles); for revision losses it is a
            `(before, update)` pair of those.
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
            if not all(callable(f) for f in self.rows.values()):
                raise TypeError("Spec rows must map component names to callables")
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
        elif not callable(self.rows):
            raise TypeError(
                f"Spec rows must be a callable or a dict of callables, got {self.rows!r}"
            )
        for field in ("combine", "scale"):
            value = getattr(self, field)
            if value is not None and not callable(value):
                raise TypeError(f"Spec {field} must be callable or None, got {value!r}")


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
        revision: the loss compares each forecast with its revision.
        uses_target: `False` if the loss ignores the target.
    """

    input_kind: str = "point"
    needs_train: bool = False
    revision: bool = False
    uses_target: bool = True

    def __post_init__(self):
        if self.input_kind not in _INPUT_KINDS:
            raise ValueError(
                f"input_kind must be one of {_INPUT_KINDS}, got {self.input_kind!r}"
            )

    def _pred(self, cols: list) -> tuple[Any, list]:
        """`pred` as `rows` sees it, plus every column it reads.

        For a revision loss `pred` is `(forecast, revision)` and the columns include
        the `{col}_update` revision columns.
        """

        def shape(cs):
            exprs = [nw.col(c) for c in cs]
            if self.input_kind == "quantiles":
                return exprs
            if self.input_kind == "interval":
                return tuple(exprs)
            return exprs[0]

        if not self.revision:
            return shape(cols), cols
        updates = [f"{c}_update" for c in cols]
        return (shape(cols), shape(updates)), [*cols, *updates]


def loss_meta(fn: Callable) -> Optional[LossMeta]:
    """The `LossMeta` of a loss (unwrapping partials), or None for a plain function."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return getattr(fn, "_loss_meta", None)


class _Loss:
    """Turn a function returning a `Spec` into a loss with the same signature.

    Use as `@loss.point(...)`, `@loss.quantile(...)`, `@loss.quantiles(...)` or
    `@loss.interval(...)` or `@loss.volatility(...)` (or `@loss(input_kind=...)`) on
    `define(df, models, id_col, target_col, ..., *, skipna)`,
    which must return a `Spec`; the decorated loss returns a DataFrame of the same
    type as `df`, one row per `(cutoff, id)` and one column per model. To mark a
    function that already returns that DataFrame, use `loss.from_function`.

    Args:
        input_kind: what each model's predictions are: `"point"` (one column per
            model), `"quantile"` (`models` maps a name to one column),
            `"quantiles"` (`models` maps a name to a list of columns) or
            `"interval"` (`{model}-lo-{level}` / `{model}-hi-{level}` columns).
        needs_train: the loss reads `train_df` (and `time_col`), e.g. for a
            `seasonal_naive` scale.
        revision: pair each forecast with its revision from the next cutoff.
        uses_target: `False` keeps rows whose target is missing.
    """

    __name__ = "loss"

    def __call__(
        self,
        *,
        input_kind: str = "point",
        needs_train: bool = False,
        revision: bool = False,
        uses_target: bool = True,
    ) -> Callable[[Callable[P, Spec]], Callable[P, Any]]:
        meta = LossMeta(input_kind, needs_train, revision, uses_target)

        def deco(define: Callable[P, Spec]) -> Callable[P, Any]:
            name = getattr(define, "__name__", repr(define))
            sig = inspect.signature(define)
            body: Callable[..., Spec] = define  # called with bound arguments
            for toggle in ("skipna", "zero_division"):
                param = sig.parameters.get(toggle)
                if param is not None and param.kind is not param.KEYWORD_ONLY:
                    raise TypeError(f"{name}: `{toggle}` must be keyword-only")
            if "skipna" not in sig.parameters:
                raise TypeError(f"{name} must accept a keyword-only `skipna`")
            required = ["df", "models", "id_col", "target_col"]
            if needs_train or revision:
                required.append("time_col")
            if needs_train:
                required.append("train_df")
            if input_kind == "interval":
                required.append("level")
            for param_name in required:
                if param_name not in sig.parameters:
                    raise TypeError(f"{name} must accept a `{param_name}` parameter")

            @functools.wraps(define)
            def run(*args: P.args, **kwargs: P.kwargs) -> Any:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                spec = body(**bound.arguments)
                if not isinstance(spec, Spec):
                    raise TypeError(
                        f"{name} must return a Spec, got "
                        f"{type(spec).__name__}; to use a function that returns a "
                        "DataFrame, wrap it with `loss.from_function`"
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

        return deco

    # Layer 1, by name: what each model's predictions are. Every kind takes
    # `needs_train` and `uses_target`; the `Spec` the body returns is layer 2.
    point = functools.partialmethod(__call__, input_kind="point")
    """`@loss.point(...)`: one prediction column per model."""
    quantile = functools.partialmethod(__call__, input_kind="quantile")
    """`@loss.quantile(...)`: `models` maps a name to one quantile column."""
    quantiles = functools.partialmethod(__call__, input_kind="quantiles")
    """`@loss.quantiles(...)`: `models` maps a name to a list of quantile columns."""
    interval = functools.partialmethod(__call__, input_kind="interval")
    """`@loss.interval(...)`: `{model}-lo-{level}` / `{model}-hi-{level}` columns."""
    volatility = functools.partialmethod(__call__, input_kind="point", revision=True)
    """`@loss.volatility(...)`: point forecasts paired with their revision from
    the next cutoff; `pred` is `(before, update)`. Needs `time_col`."""

    @staticmethod
    def from_function(
        fn: Callable,
        *,
        input_kind: str = "point",
        needs_train: bool = False,
        name: Optional[str] = None,
        pass_cols: Sequence[str] = (),
    ) -> Callable:
        """Mark a whole-frame metric `fn(df, models, id_col, target_col, ...)` as a loss.

        `fn` gets `train_df` when `needs_train`, and `cutoff_col` / `time_col` when
        listed in `pass_cols`; any other keyword (e.g. from a `partial`) is
        forwarded to it. Its output is sorted by `(cutoff, id)`; grouping and
        missing values stay its own job, so `skipna` / `zero_division` are rejected.
        """
        if isinstance(fn, functools.partial):
            inner = _Loss.from_function(
                fn.func,
                input_kind=input_kind,
                needs_train=needs_train,
                name=name,
                pass_cols=pass_cols,
            )
            return functools.partial(inner, *fn.args, **fn.keywords)
        unknown = set(pass_cols) - {"cutoff_col", "time_col"}
        if unknown:
            raise ValueError(
                f"pass_cols accepts 'cutoff_col' and 'time_col', got {sorted(unknown)}"
            )
        meta = LossMeta(input_kind, needs_train)
        name = name or getattr(fn, "__name__", None)
        if name is None:
            raise ValueError(f"Cannot infer a name for {fn!r}: pass `name=`.")
        return _FunctionLoss(fn, meta, name, tuple(pass_cols))


class _FunctionLoss:
    """What `loss.from_function` returns: a class, not a closure, so it pickles."""

    def __init__(
        self, fn: Callable, meta: LossMeta, name: str, pass_cols: tuple[str, ...]
    ):
        functools.update_wrapper(self, fn)
        self.__name__ = name
        self._fn = fn
        self._loss_meta = meta
        self._pass_cols = pass_cols

    def __call__(
        self,
        df: Any,
        models: Any,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        train_df: Any = None,
        **params: Any,
    ) -> Any:
        for toggle in ("skipna", "zero_division"):
            if toggle in params:
                raise TypeError(
                    f"{self.__name__} does not accept `{toggle}`: a function "
                    "wrapped with `loss.from_function` handles missing values itself"
                )
        kwargs = {**params, "df": df, "models": models}
        kwargs.update(id_col=id_col, target_col=target_col)
        cols = {"cutoff_col": cutoff_col, "time_col": time_col}
        kwargs.update({c: cols[c] for c in self._pass_cols})
        if self._loss_meta.needs_train:
            kwargs["train_df"] = train_df
        result = nw.from_native(self._fn(**kwargs))
        keys = [c for c in (cutoff_col, id_col) if c in result.columns]
        if keys:
            result = result.sort(*keys)
        if isinstance(result, nw.DataFrame):
            result = nw.maybe_reset_index(result)
        return result.to_native()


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


def _get_group_cols(df: Any, id_col: str, cutoff_col: str) -> list[str]:
    return [cutoff_col, id_col] if cutoff_col in df.columns else [id_col]


def _clean(frame, cols: list):
    """Cast non-float inputs to float; on polars, also turn NaN into null."""
    schema = frame.collect_schema()
    is_pandas = frame.implementation.is_pandas_like()
    exprs = []
    for c in cols:
        if not schema[c].is_float():
            exprs.append(nw.col(c).cast(nw.Float64))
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
        id_col: column identifying each serie.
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
        self.outputs = self._outputs()
        pred_cols = list(dict.fromkeys(c for cs in self.outputs.values() for c in cs))
        self.target = [self.target_col] if meta.uses_target else []
        frame = _clean(nw.from_native(args["df"]), self.target + pred_cols)
        self.lazy = isinstance(frame, nw.LazyFrame)

        self.all_cutoffs = None
        if meta.revision:
            frame, self.all_cutoffs = _consecutive_forecast_pairs(
                frame,
                pred_cols,
                id_col=self.id_col,
                time_col=self.time_col,
                target_col=self.target_col,
                cutoff_col=self.cutoff_col,
            )
            _, pred_cols = meta._pred(pred_cols)
        self.frame = frame

        inputs = self.target + pred_cols
        # a lazy frame can't be checked for nulls without running it
        self.has_missing = self.lazy or any(frame[c].null_count() for c in inputs)
        self.group_cols = _get_group_cols(frame, self.id_col, self.cutoff_col)

    def _outputs(self) -> Dict[str, list]:
        """Prediction columns each output reads (validates quantile counts)."""
        kind, models = self.meta.input_kind, self.args["models"]
        if kind == "point":
            return {m: [m] for m in models}
        if kind == "quantile":
            return {k: [v] for k, v in models.items()}
        if kind == "quantiles":
            cols = {k: list(v) for k, v in models.items()}
            if "quantiles" in self.args:
                n = len(self.args["quantiles"])
                for model, pred_cols in cols.items():
                    if len(pred_cols) != n:
                        raise ValueError(
                            f"Got {n} quantiles, but model {model!r} has "
                            f"{len(pred_cols)} columns: {pred_cols}."
                        )
            return cols
        lv = self.args["level"]
        return {m: [f"{m}-lo-{lv}", f"{m}-hi-{lv}"] for m in models}

    def run(self) -> Any:
        spec, meta, skipna = self.spec, self.meta, self.skipna
        by_component = spec.mask == "component"
        target, group_cols = self.target, self.group_cols
        groups = [_Groups(i) for i in range(len(self.outputs))]
        frame = self.frame.lazy()
        rows = spec.rows if isinstance(spec.rows, dict) else {"value": spec.rows}
        y = nw.col(self.target_col)

        raw = []
        for grp, cols in zip(groups, self.outputs.values()):
            pred, cols = meta._pred(cols)
            raw += [f(y, pred).alias(grp._name(c)) for c, f in rows.items()]
            if self.has_missing:
                checked = target if by_component else [*target, *cols]
                inputs_ok = nw.all_horizontal(
                    *[~nw.col(c).is_null() for c in checked], ignore_nulls=False
                )
                raw.append(inputs_ok.alias(grp._name("_ok")))
        frame = frame.select(*group_cols, *raw)
        schema = frame.collect_schema()

        # a mean of no rows is already null, a sum is 0: sums need the count
        need_counts = spec.agg == "sum" or not skipna
        masked: list[nw.Expr] = []
        all_comps, counts = [], []
        if not skipna:
            counts.append(nw.len().alias(_N_ROWS))
        for grp in groups:
            comps = [grp._name(c) for c in rows]
            vals = [
                nw.col(c) if schema[c].is_float() else nw.col(c).cast(nw.Float64)
                for c in comps
            ]
            oks = [v.is_finite() for v in vals]
            if self.has_missing:
                oks = [ok & nw.col(grp._name("_ok")) for ok in oks]
            oks = [ok.fill_null(False) for ok in oks]
            if not by_component:
                oks = [nw.all_horizontal(*oks, ignore_nulls=False)] * len(oks)
            masked += [
                nw.when(ok).then(v).alias(c) for c, v, ok in zip(comps, vals, oks)
            ]
            all_comps += comps
            if by_component and need_counts:
                any_ok = nw.any_horizontal(*oks, ignore_nulls=False)
                all_ok = nw.all_horizontal(*oks, ignore_nulls=False)
                masked.append(any_ok.cast(nw.Int64).alias(grp._name("_n")))
                masked.append(all_ok.cast(nw.Int64).alias(grp._name("_complete")))
                counts.append(nw.col(grp._name("_n")).sum())
                counts.append(nw.col(grp._name("_complete")).sum())
            elif need_counts:
                counts.append(nw.col(comps[0]).count().alias(grp._name("_n")))

        aggs = [getattr(nw.col(*all_comps), spec.agg)(), *counts]
        g = frame.select(*group_cols, *masked).group_by(*group_cols).agg(*aggs)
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
            g = g.join(scale, on=group_cols, how="left")

        combine = spec.combine
        if combine is None:
            (only,) = rows  # `Spec` requires a `combine` for several components
            combine = lambda g_: g_[only]  # noqa: E731
        out = []
        for grp, name in zip(groups, self.outputs):
            value = combine(grp)
            valid = value.is_finite()
            if need_counts:
                valid = valid & (nw.col(grp._name("_n")) > 0)
            if not skipna:
                complete = grp._name("_complete" if by_component else "_n")
                valid = valid & (nw.col(complete) == nw.col(_N_ROWS))
            out.append(nw.when(valid.fill_null(False)).then(value).alias(name))
        result = g.select(*group_cols, *out)
        if self.all_cutoffs is not None:
            # the first cutoff of each serie has no revision: bring it back as null
            result = self.all_cutoffs.lazy().join(result, on=group_cols, how="left")
        result = result.sort(*group_cols)
        if self.lazy:
            return result.to_native()
        return nw.maybe_reset_index(result.collect()).to_native()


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
        missing_ids = (
            frame.select(id_col)
            .unique()
            .join(train.select(id_col).unique(), on=id_col, how="anti")
            .collect()
        )
        missing = set(missing_ids[id_col].to_list())
        if missing:
            raise ValueError(
                "The following series are missing from the train_df: "
                f"{reprlib.repr(missing)}"
            )
        per_cutoff = len(group_cols) == 2 and group_cols[0] in train.columns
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
    scale gives null and a series missing from `train_df` raises.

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
    a zero scale gives null and a series missing from `train_df` raises.
    """
    return _train_scale(lambda y, ctx, over: y)  # noqa: ARG005


def _consecutive_forecast_pairs(
    df: Any,
    models: List[str],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
) -> tuple[Any, Any]:
    """Pair each forecast with its revision from the next cutoff, for the same date.

    For every model column `m`, the pairs hold `m` (the forecast issued at one cutoff)
    and `m_update` (the forecast issued at the next cutoff of the same serie), joined on
    `id_col` and `time_col`, with `cutoff_col` set to the cutoff of the revision. Dates
    covered by only one cutoff are dropped. Also returns every (id, cutoff) in `df`.

    A lazy `df` gives lazy frames and skips the checks that need its data: the error
    when no date has a revision and the warning about uneven cutoffs.
    """
    frame = nw.from_native(df)
    lazy = isinstance(frame, nw.LazyFrame)
    if cutoff_col not in frame.columns:
        raise ValueError(
            f"Revision losses compare forecasts across cutoffs, but `df` has no "
            f"'{cutoff_col}' column. Pass cross-validation output."
        )
    cutoffs = (
        frame.select(id_col, cutoff_col)
        .unique()
        .with_columns(
            _fcd=nw.col(cutoff_col).rank(method="dense").over(id_col).cast(nw.Int64)
        )
    )
    frame = frame.join(cutoffs, on=[id_col, cutoff_col])
    if not lazy:
        _warn_uneven_cutoffs(frame, cutoffs, id_col, time_col, cutoff_col)
    before = frame.select(id_col, time_col, "_fcd", target_col, *models)
    update = frame.select(
        id_col,
        time_col,
        cutoff_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        *[nw.col(m).alias(f"{m}_update") for m in models],
    )
    pairs = before.join(update, on=[id_col, time_col, "_fcd"])
    if not lazy and pairs.shape[0] == 0:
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


def _external_stacklevel() -> int:
    """`stacklevel` that points a warning at the first frame outside this package."""
    package = os.path.dirname(__file__) + os.sep
    frame = sys._getframe(1)  # the function calling `warnings.warn`
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(package):
        frame = frame.f_back
        level += 1
    return level
