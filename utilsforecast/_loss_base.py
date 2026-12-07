"""`Loss` base class and the engine that runs every loss.

A loss declares *what* it computes: per-row components (`_rows`) and how to
combine them once aggregated (`_finalize`). The engine (`_run`) owns everything
else: casting, missing values, grouping by `[cutoff, id]`, column naming and
sorting. Reading order:

1. The contract: `Loss`, the objects its hooks receive (`Ctx`, `Agg`,
   `safe_div`) and the scales (`Scale`, `SeasonalNaive`).
2. The engine: `_run` lists the steps, one small function each, in order.
3. Function losses: what `Loss.from_function` builds.
4. Helpers.
"""

from __future__ import annotations

import reprlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Optional, Sequence

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

_INPUT_KINDS = ("point", "quantile", "quantiles", "interval")


class _Default:
    """Marks a toggle that was not passed, so an explicit None can still win."""

    def __repr__(self) -> str:
        return "default"


_DEFAULT: Any = _Default()


def _check_input_kind(kind: str) -> None:
    if kind not in _INPUT_KINDS:
        raise ValueError(f"input_kind must be one of {_INPUT_KINDS}, got {kind!r}")


# ---------------------------------------------------------------------------
# 1. The contract
# ---------------------------------------------------------------------------


class Loss(ABC):
    """A loss, run by one engine that owns missing values, grouping and naming.

    A complete loss:

    ```python
    class MAE(Loss):
        name = "mae"

        def __call__(
            self, df, models, id_col="unique_id", target_col="y",
            cutoff_col="cutoff", *, skipna=_DEFAULT,
        ):
            return self._call(
                df, models, id_col=id_col, target_col=target_col,
                cutoff_col=cutoff_col, skipna=skipna,
            )

        def _rows(self, y, pred, params):
            return {"value": (y - pred).abs()}

    mae = MAE()
    ```

    Class attributes:
        name: output and metric name, also exposed as `__name__` and `repr`.
        input_kind: predictions the loss reads: `"point"` (one column per
            model), `"quantile"` (`models` maps output name to a column; gets
            `q`), `"quantiles"` (name to a list of columns; gets `quantiles`) or
            `"interval"` (`<model>-lo/hi-<level>` columns; gets `level`).
        revision: pairs each forecast with its revision from the next cutoff;
            `_prepare` must then add a `<col>_update` column per prediction column.
        needs_train: the loss reads `train_df` (`evaluate` requires it).
        uses_target: False when the target column is not an input.
        agg: `"mean"` or `"sum"`, applied to every component per group.
        scale: a `Scale` joined per group, read as `g.scale` in `_finalize`.
        ratio: the loss divides, so it accepts `zero_division`.

    Hooks (only `_rows` is required):
        `_validate(df, cols, params)`: raise on bad data before anything runs.
        `_prepare(df, models, ctx, params)`: reshape the frame; only revision
            losses override it.
        `_rows(y, pred, params)`: per-row components as a dict of expressions
            with no aliases, e.g. `{"num": ..., "den": ...}`. `pred` is built
            from `input_kind` (a `(before, update)` pair when `revision`); the
            resolved `zero_division` is in `params["zero_division"]`.
        `_finalize(g, params)`: combine aggregated components (`g["num"]`,
            `g.scale`); the default is `g["value"]`. Read `zero_division` from
            `g.ctx.zero_division` and divide with `safe_div`.

    `skipna` (bool, default True) and `zero_division` (float or None, default
    None, ratio losses only) can be set in the constructor or per call; the call
    wins. Unset values hold the `_DEFAULT` sentinel (shown as `default`).

    Subclasses write `__call__` with the explicit public signature, `skipna` /
    `zero_division` keyword-only and defaulting to `_DEFAULT`, and a one-line
    body: `return self._call(df, models, id_col=id_col, ..., skipna=skipna)`,
    passing loss parameters (`seasonality`, `q`, ...) as keywords.
    """

    name: str
    input_kind: str = "point"  # point | quantile | quantiles | interval
    revision: bool = False
    needs_train: bool = False
    uses_target: bool = True
    agg: str = "mean"  # mean | sum
    scale: Optional[Scale] = None
    ratio: bool = False

    # -- hooks ---------------------------------------------------------------

    def _validate(
        self, df: nw.DataFrame, cols: dict[str, list[str]], params: Mapping[str, Any]
    ) -> None:
        """Raise on bad data. `cols` maps each output name to its prediction columns."""

    def _prepare(
        self,
        df: nw.DataFrame,
        models: Any,  # noqa: ARG002
        ctx: Ctx,  # noqa: ARG002
        params: Mapping[str, Any],  # noqa: ARG002
    ) -> nw.DataFrame:
        """Reshape the frame before the rows are computed (revision losses)."""
        return df

    @abstractmethod
    def _rows(
        self, y: nw.Expr, pred: Any, params: Mapping[str, Any]
    ) -> dict[str, nw.Expr]:
        """Per-row components, by name."""

    def _finalize(self, g: Agg, params: Mapping[str, Any]) -> nw.Expr:  # noqa: ARG002
        """The loss value of a group, from its aggregated components."""
        return g["value"]

    # -- construction and entry points -----------------------------------------

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _check_input_kind(cls.input_kind)

    def __init__(
        self,
        *,
        skipna: Optional[bool] = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ):
        _check_toggles(self, skipna, zero_division)
        self.skipna = skipna
        self.zero_division = zero_division
        self.__name__ = self.name

    def __repr__(self) -> str:
        return self.name

    def _call(
        self,
        df,
        models,
        *,
        id_col,
        target_col,
        cutoff_col,
        time_col="ds",
        train_df=None,
        skipna=_DEFAULT,
        zero_division=_DEFAULT,
        **params,
    ):
        """What every `__call__` forwards to: settle the toggles, run the engine.

        `params` are the loss parameters (`seasonality`, `q`, `level`, ...).
        """
        _check_toggles(self, skipna, zero_division)
        ctx = Ctx(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=_first_passed(skipna, self.skipna, default=True),
            zero_division=_first_passed(
                zero_division, self.zero_division, default=None
            ),
        )
        return _run(self, df, models, ctx, params)

    @classmethod
    def from_function(
        cls,
        fn: Callable,
        *,
        input_kind: str = "point",
        needs_train: bool = False,
        name: Optional[str] = None,
        pass_cols: Sequence[str] = (),
    ) -> Loss:
        """Wrap a whole-frame metric `fn(df, models, id_col, target_col, ...)`.

        `fn` gets `train_df` when `needs_train`, and `cutoff_col` / `time_col` when
        listed in `pass_cols`; any other keyword (e.g. from a `partial`) is
        forwarded to it. Its output is sorted by `(cutoff, id)`; grouping and
        missing values stay its own job, so `skipna` / `zero_division` do not apply.
        """
        return _FunctionLoss(fn, input_kind, needs_train, name, pass_cols)


@dataclass(frozen=True)
class Ctx:
    """Everything about one call that is not a loss parameter."""

    id_col: str
    target_col: str
    cutoff_col: str
    time_col: str
    train_df: Optional[IntoDataFrame]
    skipna: bool
    zero_division: Optional[float]


class Agg:
    """Aggregated components of one model inside `_finalize`."""

    def __init__(self, prefix: str, ctx: Ctx):
        self._prefix = prefix
        self.ctx = ctx

    def __getitem__(self, name: str) -> nw.Expr:
        return nw.col(f"{self._prefix}{name}")

    @property
    def scale(self) -> nw.Expr:
        return nw.col(_SCALE)

    @property
    def n_valid(self) -> nw.Expr:
        return self[_N_VALID]


def safe_div(num: nw.Expr, den: nw.Expr, zero_division: Optional[float]) -> nw.Expr:
    """`num / den`; a zero `den` gives null, or `zero_division` when set."""
    if zero_division is None:
        return num / nw.when(den != 0).then(den)
    return nw.when(den == 0).then(nw.lit(zero_division)).otherwise(num / den)


class Scale(ABC):
    """Per-group denominator of a scaled loss, read as `g.scale` in `_finalize`."""

    @abstractmethod
    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        """Group columns of `df` plus a `"scale"` column."""


class SeasonalNaive(Scale):
    """`loss` of the seasonal naive forecast over each training window."""

    def __init__(self, loss: Loss):
        self.loss = loss

    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        train = _train_windows(df, ctx)
        group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
        seasonal_naive = (
            nw.col(ctx.target_col).shift(params["seasonality"]).over(*group_cols)
        )
        train = train.with_columns(seasonal_naive.alias(_LAG))
        # the first `seasonality` rows of each window have no lag: always skip them
        scale = self.loss._call(
            train.select(*group_cols, ctx.target_col, _LAG).to_native(),
            [_LAG],
            id_col=ctx.id_col,
            target_col=ctx.target_col,
            cutoff_col=ctx.cutoff_col,
            time_col=ctx.time_col,
            skipna=True,
        )
        return nw.from_native(scale, eager_only=True).rename({_LAG: "scale"})


# ---------------------------------------------------------------------------
# 2. The engine
# ---------------------------------------------------------------------------

# Internal columns share a prefix that cannot collide with user columns. Each
# output gets its own sub-prefix (see `_Output`), holding its components and the
# three bookkeeping columns below.
_INTERNAL = "__ufl_"
_SCALE = f"{_INTERNAL}scale"
_LAG = f"{_INTERNAL}lag"
_INPUT_MISSING = "_miss"  # row flag: an input of the row is missing
_N_VALID = "_n_valid"  # row flag, then per-group count of valid rows
_N_MISSING = "_n_missing"  # row flag, then per-group count of missing rows


@dataclass(frozen=True)
class _Output:
    """One output column and the prediction columns it is computed from."""

    name: str
    pred_cols: list[str]
    prefix: str

    def col(self, part: str) -> str:
        """Internal column of this output: a component or a bookkeeping column."""
        return f"{self.prefix}{part}"


def _run(
    loss: Loss,
    df: IntoDataFrameT,
    models: Any,
    ctx: Ctx,
    params: Mapping[str, Any],
) -> IntoDataFrameT:
    """Run one loss on `df`: one row per `[cutoff, id]`, one column per output."""
    if isinstance(loss, _FunctionLoss):
        return loss._apply(df, models, ctx, params)

    frame = nw.from_native(df, eager_only=True)
    cols = _prediction_cols(loss, models, params)
    outputs = [
        _Output(name, pred_cols, prefix=f"{_INTERNAL}{i}_")
        for i, (name, pred_cols) in enumerate(cols.items())
    ]
    target = [ctx.target_col] if loss.uses_target else []

    frame = _cast_inputs(frame, target, outputs)
    loss._validate(frame, cols, params)
    revision_keys = _revision_keys(frame, ctx) if loss.revision else None
    frame = loss._prepare(frame, models, ctx, params)
    group_cols = _get_group_cols(frame, ctx.id_col, ctx.cutoff_col)

    rows, components = _compute_rows(
        loss, frame, outputs, target, group_cols, ctx, params
    )
    rows = _mask_missing_rows(rows, outputs, components)
    grouped = _aggregate(rows, loss.agg, outputs, components, group_cols)
    if loss.scale is not None:
        scale = loss.scale.compute(frame, ctx, params).rename({"scale": _SCALE})
        grouped = grouped.join(scale, on=group_cols, how="left")
    result = _finalize_outputs(loss, grouped, outputs, group_cols, ctx, params)

    if revision_keys is not None:
        # the first cutoff of each serie has no revision: bring it back as null
        result = revision_keys.join(result, on=group_cols, how="left")
    result = result.sort(*group_cols)
    return nw.maybe_reset_index(result).to_native()


def _prediction_cols(
    loss: Loss, models: Any, params: Mapping[str, Any]
) -> dict[str, list[str]]:
    """Output name -> prediction columns, per `input_kind`."""
    kind = loss.input_kind
    if kind == "point":
        return {m: [m] for m in models}
    if kind == "quantile":
        return {k: [v] for k, v in models.items()}
    if kind == "quantiles":
        return {k: list(v) for k, v in models.items()}
    if kind == "interval":
        lv = params["level"]
        return {m: [f"{m}-lo-{lv}", f"{m}-hi-{lv}"] for m in models}
    raise ValueError(f"Unknown input_kind: {kind}")


def _cast_inputs(
    frame: nw.DataFrame, target: list[str], outputs: list[_Output]
) -> nw.DataFrame:
    """Make every input a float column where null is the only missing value.

    Non-float inputs become Float64 (float32 stays float32) and NaN becomes
    null, so both backends agree on what is missing.
    """
    inputs = list(target)
    for out in outputs:
        inputs += [c for c in out.pred_cols if c not in inputs]
    schema = frame.schema
    exprs = []
    for c in inputs:
        expr = nw.col(c)
        if not schema[c].is_float():
            expr = expr.cast(nw.Float64)
        exprs.append(expr.fill_nan(None))
    return frame.with_columns(exprs)


def _revision_keys(frame: nw.DataFrame, ctx: Ctx) -> nw.DataFrame:
    """Every `(cutoff, id)` of the input, taken before `_prepare` drops some."""
    if ctx.cutoff_col not in frame.columns:
        raise ValueError(
            f"Forecast volatility compares forecasts across cutoffs, but `df` has "
            f"no '{ctx.cutoff_col}' column. Pass cross-validation output."
        )
    return frame.select(ctx.cutoff_col, ctx.id_col).unique()


def _compute_rows(
    loss: Loss,
    frame: nw.DataFrame,
    outputs: list[_Output],
    target: list[str],
    group_cols: list[str],
    ctx: Ctx,
    params: Mapping[str, Any],
) -> tuple[nw.DataFrame, dict[str, list[str]]]:
    """`_rows` of every output, plus a flag for the rows with a missing input.

    Returns the rows and the component names of each output. The flag reads the
    declared inputs, not the components, because a comparison such as
    `y <= hi` hides a missing `y`.
    """
    y = nw.col(ctx.target_col)
    row_params = {**params, "zero_division": ctx.zero_division}
    exprs = []
    components = {}
    for out in outputs:
        pred = _pred_exprs(loss.input_kind, out.pred_cols)
        inputs = target + out.pred_cols
        if loss.revision:
            update_cols = [f"{c}_update" for c in out.pred_cols]
            pred = (pred, _pred_exprs(loss.input_kind, update_cols))
            inputs += update_cols
        rows = loss._rows(y, pred, row_params)
        components[out.name] = list(rows)
        for component, expr in rows.items():
            exprs.append(expr.alias(out.col(component)))
        input_missing = _any_true([nw.col(c).is_null() for c in inputs])
        exprs.append(input_missing.alias(out.col(_INPUT_MISSING)))
    return frame.select(*group_cols, *exprs), components


def _mask_missing_rows(
    rows: nw.DataFrame, outputs: list[_Output], components: dict[str, list[str]]
) -> nw.DataFrame:
    """Null every component of a missing row and flag each row valid / missing.

    A row is missing when one of its inputs is, or when a component came out
    null or NaN (e.g. a zero denominator without `zero_division`).
    """
    schema = rows.schema
    exprs = []
    for out in outputs:
        cols = [out.col(component) for component in components[out.name]]
        values = []
        for c in cols:
            value = nw.col(c)
            if schema[c].is_float():
                value = value.fill_nan(None)
            values.append(value)
        missing = _any_true(
            [nw.col(out.col(_INPUT_MISSING))] + [v.is_null() for v in values]
        )
        for c, value in zip(cols, values):
            exprs.append(nw.when(~missing).then(value).alias(c))
        exprs.append((~missing).cast(nw.Int64).alias(out.col(_N_VALID)))
        exprs.append(missing.cast(nw.Int64).alias(out.col(_N_MISSING)))
    return rows.with_columns(exprs)


def _aggregate(
    rows: nw.DataFrame,
    agg: str,
    outputs: list[_Output],
    components: dict[str, list[str]],
    group_cols: list[str],
) -> nw.DataFrame:
    """Per group: `agg` (mean or sum) of each component, and the row counts."""
    exprs = []
    for out in outputs:
        for component in components[out.name]:
            exprs.append(getattr(nw.col(out.col(component)), agg)())
        exprs.append(nw.col(out.col(_N_VALID)).sum())
        exprs.append(nw.col(out.col(_N_MISSING)).sum())
    return rows.group_by(*group_cols).agg(*exprs)


def _finalize_outputs(
    loss: Loss,
    grouped: nw.DataFrame,
    outputs: list[_Output],
    group_cols: list[str],
    ctx: Ctx,
    params: Mapping[str, Any],
) -> nw.DataFrame:
    """`_finalize` of every output, null where the missing-values rule says so.

    A group needs one valid row to have a value (so a sum over nothing is null,
    not 0); with `skipna=False` it also needs to have no missing row.
    """
    exprs = []
    for out in outputs:
        g = Agg(out.prefix, ctx)
        has_value = g.n_valid > 0
        if not ctx.skipna:
            has_value = has_value & (nw.col(out.col(_N_MISSING)) == 0)
        value = loss._finalize(g, params)
        exprs.append(nw.when(has_value).then(value).alias(out.name))
    return grouped.select(*group_cols, *exprs)


# ---------------------------------------------------------------------------
# 3. Function losses
# ---------------------------------------------------------------------------


class _FunctionLoss(Loss):
    """What `Loss.from_function` returns: `fn` runs on the whole frame.

    The engine steps do not apply; `_run` hands the call to `_apply`.
    """

    def __init__(
        self,
        fn: Callable,
        input_kind: str,
        needs_train: bool,
        name: Optional[str],
        pass_cols: Sequence[str],
    ):
        unknown = set(pass_cols) - {"cutoff_col", "time_col"}
        if unknown:
            raise ValueError(
                f"pass_cols accepts 'cutoff_col' and 'time_col', got {sorted(unknown)}"
            )
        _check_input_kind(input_kind)
        if name is None:
            inner = fn
            while isinstance(inner, partial):
                inner = inner.func
            name = getattr(inner, "__name__", None)
            if name is None:
                raise ValueError(f"Cannot infer a name for {fn!r}: pass `name=`.")
        self.fn = fn
        self.name = name
        self.input_kind = input_kind
        self.needs_train = needs_train
        self.pass_cols = tuple(pass_cols)
        super().__init__()

    def __call__(
        self,
        df,
        models,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        time_col="ds",
        train_df=None,
        **params,
    ):
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            **params,
        )

    def _call(  # type: ignore[override]
        self,
        df,
        models,
        *,
        id_col,
        target_col,
        cutoff_col,
        time_col="ds",
        train_df=None,
        **params,
    ):
        # skipna / zero_division are not engine toggles here: they stay in
        # `params` and go to `fn`
        ctx = Ctx(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=True,
            zero_division=None,
        )
        return _run(self, df, models, ctx, params)

    def _rows(self, y, pred, params):  # noqa: ARG002
        raise NotImplementedError("function losses run as a whole frame")

    def _apply(self, df: Any, models: Any, ctx: Ctx, params: Mapping[str, Any]):
        """Call `fn` with the arguments it declared, then sort its output."""
        kwargs = {
            **params,
            "df": df,
            "models": models,
            "id_col": ctx.id_col,
            "target_col": ctx.target_col,
        }
        if self.needs_train:
            kwargs["train_df"] = ctx.train_df
        for col in self.pass_cols:  # "cutoff_col" and / or "time_col"
            kwargs[col] = getattr(ctx, col)
        result = nw.from_native(self.fn(**kwargs), eager_only=True)
        keys = [c for c in (ctx.cutoff_col, ctx.id_col) if c in result.columns]
        if keys:
            result = result.sort(*keys)
        return nw.maybe_reset_index(result).to_native()


# ---------------------------------------------------------------------------
# 4. Helpers
# ---------------------------------------------------------------------------


def _get_group_cols(df: Any, id_col: str, cutoff_col: str) -> list[str]:
    """`[cutoff, id]` for cross-validation output, `[id]` otherwise."""
    if cutoff_col in df.columns:
        return [cutoff_col, id_col]
    return [id_col]


def _check_toggles(loss: Loss, skipna: Any, zero_division: Any) -> None:
    if zero_division is not _DEFAULT and not loss.ratio:
        raise TypeError(f"{loss.name} does not accept zero_division")
    if skipna is not _DEFAULT and not isinstance(skipna, bool):
        raise TypeError(f"skipna must be a bool, got {skipna!r}")


def _first_passed(call_value: Any, constructor_value: Any, default: Any) -> Any:
    """The call-time value, else the constructor's, else the default."""
    if call_value is not _DEFAULT:
        return call_value
    if constructor_value is not _DEFAULT:
        return constructor_value
    return default


def _pred_exprs(kind: str, cols: list[str]) -> Any:
    """The `pred` argument of `_rows` for one output, shaped by `input_kind`."""
    exprs = [nw.col(c) for c in cols]
    if kind == "quantiles":
        return exprs
    if kind == "interval":
        return tuple(exprs)  # (lo, hi)
    return exprs[0]


def _any_true(flags: list[nw.Expr]) -> nw.Expr:
    return nw.any_horizontal(*flags, ignore_nulls=False)


def _train_windows(df: nw.DataFrame, ctx: Ctx) -> nw.DataFrame:
    """`train_df` sorted by time, cut into one window per `(id, cutoff)` of `df`."""
    train = nw.from_native(ctx.train_df, eager_only=True)
    df_ids = set(df[ctx.id_col].unique().to_list())
    train_ids = set(train[ctx.id_col].unique().to_list())
    missing = df_ids - train_ids
    if missing:
        raise ValueError(
            f"The following series are missing from the train_df: {reprlib.repr(missing)}"
        )
    group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
    if ctx.cutoff_col in group_cols and ctx.cutoff_col not in train.columns:
        # a single train_df for every cutoff: each window ends at its cutoff
        cutoffs = df.select(*group_cols).unique()
        train = train.join(cutoffs, on=ctx.id_col).filter(
            nw.col(ctx.time_col) <= nw.col(ctx.cutoff_col)
        )
    return train.sort(*group_cols, ctx.time_col)
