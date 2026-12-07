"""`Loss` base class and the engine that runs every loss."""

import reprlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Optional, Sequence

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

_P = "__ufl_"  # prefix of internal columns, cannot collide with user columns
_SCALE = f"{_P}scale"
_INPUT_KINDS = ("point", "quantile", "quantiles", "interval")


class _Default:
    """Marks a toggle that was not passed, so an explicit None can still win."""

    def __repr__(self) -> str:
        return "default"


_DEFAULT: Any = _Default()


def _pick(*values: Any) -> Any:
    """First value that was passed (not `_DEFAULT`)."""
    return next(v for v in values if v is not _DEFAULT)


def _check_skipna(skipna: Any) -> None:
    if skipna is not _DEFAULT and not isinstance(skipna, bool):
        raise TypeError(f"skipna must be a bool, got {skipna!r}")


def _check_input_kind(kind: str) -> None:
    if kind not in _INPUT_KINDS:
        raise ValueError(f"input_kind must be one of {_INPUT_KINDS}, got {kind!r}")


def _get_group_cols(df: Any, id_col: str, cutoff_col: str) -> list[str]:
    if cutoff_col in df.columns:
        group_cols = [cutoff_col, id_col]
    else:
        group_cols = [id_col]
    return group_cols


@dataclass(frozen=True)
class Ctx:
    id_col: str
    target_col: str
    cutoff_col: str
    time_col: str
    train_df: Optional[IntoDataFrame]
    skipna: bool
    zero_division: Optional[float]


def safe_div(num: nw.Expr, den: nw.Expr, zero_division: Optional[float]) -> nw.Expr:
    """`num / den`; a zero `den` gives null, or `zero_division` when set."""
    if zero_division is None:
        return num / nw.when(den != 0).then(den)
    return nw.when(den == 0).then(nw.lit(zero_division)).otherwise(num / den)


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
        return nw.col(f"{self._prefix}_n_valid")


class Loss(ABC):
    """A loss, run by one engine that owns missing values, grouping and naming.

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
    scale: Optional["Scale"] = None
    ratio: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _check_input_kind(cls.input_kind)

    def __init__(
        self,
        *,
        skipna: Optional[bool] = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ):
        if zero_division is not _DEFAULT and not self.ratio:
            raise TypeError(f"{self.name} does not accept zero_division")
        _check_skipna(skipna)
        self.skipna = skipna
        self.zero_division = zero_division
        self.__name__ = self.name

    def __repr__(self) -> str:
        return self.name

    def _validate(
        self, df: nw.DataFrame, cols: dict[str, list[str]], params: Mapping[str, Any]
    ) -> None:
        pass

    def _prepare(
        self,
        df: nw.DataFrame,
        models: Any,  # noqa: ARG002
        ctx: Ctx,  # noqa: ARG002
        params: Mapping[str, Any],  # noqa: ARG002
    ) -> nw.DataFrame:
        return df

    @abstractmethod
    def _rows(
        self, y: nw.Expr, pred: Any, params: Mapping[str, Any]
    ) -> dict[str, nw.Expr]: ...

    def _finalize(self, g: Agg, params: Mapping[str, Any]) -> nw.Expr:  # noqa: ARG002
        return g["value"]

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
        if zero_division is not _DEFAULT and not self.ratio:
            raise TypeError(f"{self.name} does not accept zero_division")
        _check_skipna(skipna)
        ctx = Ctx(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=_pick(skipna, self.skipna, True),
            zero_division=_pick(zero_division, self.zero_division, None),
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
    ) -> "Loss":
        """Wrap a whole-frame metric `fn(df, models, id_col, target_col, ...)`.

        `fn` gets `train_df` when `needs_train`, and `cutoff_col` / `time_col` when
        listed in `pass_cols`; any other keyword (e.g. from a `partial`) is
        forwarded to it. Its output is sorted by `(cutoff, id)`; grouping and
        missing values stay its own job, so `skipna` / `zero_division` do not apply.
        """
        return _FunctionLoss(fn, input_kind, needs_train, name, pass_cols)


class _FunctionLoss(Loss):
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
        # skipna / zero_division are not engine toggles here: they go to `fn`
        ctx = Ctx(id_col, target_col, cutoff_col, time_col, train_df, True, None)
        return _run(self, df, models, ctx, params)

    def _rows(self, y, pred, params):  # noqa: ARG002
        raise NotImplementedError("function losses run as a whole frame")

    def _apply(self, df: Any, models: Any, ctx: Ctx, params: Mapping[str, Any]):
        kwargs = dict(params, df=df, models=models)
        kwargs.update(id_col=ctx.id_col, target_col=ctx.target_col)
        if self.needs_train:
            kwargs["train_df"] = ctx.train_df
        kwargs.update({c: getattr(ctx, c) for c in self.pass_cols})
        res = nw.from_native(self.fn(**kwargs), eager_only=True)
        keys = [c for c in (ctx.cutoff_col, ctx.id_col) if c in res.columns]
        if keys:
            res = res.sort(*keys)
        return nw.maybe_reset_index(res).to_native()


class Scale(ABC):
    """Per-group denominator of a scaled loss, read as `g.scale` in `_finalize`."""

    @abstractmethod
    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        """Group columns of `df` plus a `"scale"` column."""


def _train_windows(df: nw.DataFrame, ctx: Ctx) -> nw.DataFrame:
    """`train_df` sorted by time, cut into one window per `(id, cutoff)` of `df`."""
    train = nw.from_native(ctx.train_df, eager_only=True)
    missing = set(df[ctx.id_col].unique().to_list()) - set(
        train[ctx.id_col].unique().to_list()
    )
    if missing:
        raise ValueError(
            f"The following series are missing from the train_df: {reprlib.repr(missing)}"
        )
    group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
    if ctx.cutoff_col in group_cols and ctx.cutoff_col not in train.columns:
        cutoffs = df.select(*group_cols).unique()
        train = train.join(cutoffs, on=ctx.id_col).filter(
            nw.col(ctx.time_col) <= nw.col(ctx.cutoff_col)
        )
    return train.sort(*group_cols, ctx.time_col)


class SeasonalNaive(Scale):
    """`loss` of the seasonal naive forecast over each training window."""

    def __init__(self, loss: Loss):
        self.loss = loss

    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        train = _train_windows(df, ctx)
        group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
        lag = f"{_P}lag"
        train = train.with_columns(
            nw.col(ctx.target_col)
            .shift(params["seasonality"])
            .over(*group_cols)
            .alias(lag)
        )
        # the first `seasonality` rows of each window have no lag: always skip them
        scale = self.loss._call(
            train.select(*group_cols, ctx.target_col, lag).to_native(),
            [lag],
            id_col=ctx.id_col,
            target_col=ctx.target_col,
            cutoff_col=ctx.cutoff_col,
            time_col=ctx.time_col,
            skipna=True,
        )
        return nw.from_native(scale, eager_only=True).rename({lag: "scale"})


def _resolve(
    spec: Loss, models: Any, params: Mapping[str, Any]
) -> dict[str, list[str]]:
    """Output name -> prediction columns, per `input_kind`."""
    kind = spec.input_kind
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


def _pred(kind: str, cols: list[str], revision: bool = False) -> Any:
    if revision:  # (forecast, its revision from the next cutoff)
        return _pred(kind, cols), _pred(kind, [f"{c}_update" for c in cols])
    exprs = [nw.col(c) for c in cols]
    if kind == "quantiles":
        return exprs
    if kind == "interval":
        return tuple(exprs)
    return exprs[0]


def _run(
    spec: Loss,
    df: IntoDataFrameT,
    models: Any,
    ctx: Ctx,
    params: Mapping[str, Any],
) -> IntoDataFrameT:
    if isinstance(spec, _FunctionLoss):
        return spec._apply(df, models, ctx, params)

    # 1. cast non-float inputs; NaN -> null so null means missing on both backends
    frame = nw.from_native(df, eager_only=True)
    cols = _resolve(spec, models, params)
    target = [ctx.target_col] if spec.uses_target else []
    inputs = list(dict.fromkeys(target + [c for cs in cols.values() for c in cs]))
    schema = frame.schema
    frame = frame.with_columns(
        (nw.col(c) if schema[c].is_float() else nw.col(c).cast(nw.Float64)).fill_nan(
            None
        )
        for c in inputs
    )
    # 2-3.
    spec._validate(frame, cols, params)
    if spec.revision:
        if ctx.cutoff_col not in frame.columns:
            raise ValueError(
                f"Forecast volatility compares forecasts across cutoffs, but `df` has "
                f"no '{ctx.cutoff_col}' column. Pass cross-validation output."
            )
        keys = frame.select(ctx.cutoff_col, ctx.id_col).unique()
    frame = spec._prepare(frame, models, ctx, params)
    group_cols = _get_group_cols(frame, ctx.id_col, ctx.cutoff_col)
    row_params = {**params, "zero_division": ctx.zero_division}

    # 4-5. components per model plus the input mask
    y = nw.col(ctx.target_col)
    comps: dict[str, list[str]] = {}
    exprs = []
    for i, (name, pcols) in enumerate(cols.items()):
        p = f"{_P}{i}_"
        rows = spec._rows(y, _pred(spec.input_kind, pcols, spec.revision), row_params)
        comps[name] = [f"{p}{k}" for k in rows]
        exprs += [e.alias(f"{p}{k}") for k, e in rows.items()]
        in_cols = target + pcols
        if spec.revision:
            in_cols += [f"{c}_update" for c in pcols]
        exprs.append(
            nw.any_horizontal(
                *(nw.col(c).is_null() for c in in_cols), ignore_nulls=False
            ).alias(f"{p}_miss")
        )
    rows_df = frame.select(*group_cols, *exprs)
    schema = rows_df.schema
    masked = []
    for i, name in enumerate(cols):
        p = f"{_P}{i}_"
        clean = [
            nw.col(c).fill_nan(None) if schema[c].is_float() else nw.col(c)
            for c in comps[name]
        ]
        miss = nw.any_horizontal(
            nw.col(f"{p}_miss"), *(c.is_null() for c in clean), ignore_nulls=False
        )
        masked += [nw.when(~miss).then(e).alias(c) for e, c in zip(clean, comps[name])]
        masked += [
            (~miss).cast(nw.Int64).alias(f"{p}_n_valid"),
            miss.cast(nw.Int64).alias(f"{p}_n_missing"),
        ]
    aggs = [
        getattr(nw.col(c), spec.agg)().alias(c) for cs in comps.values() for c in cs
    ] + [
        nw.col(f"{_P}{i}_{k}").sum()
        for i in range(len(cols))
        for k in ("_n_valid", "_n_missing")
    ]
    grouped = rows_df.with_columns(masked).group_by(*group_cols).agg(*aggs)
    if spec.scale is not None:
        scale = spec.scale.compute(frame, ctx, params).rename({"scale": _SCALE})
        grouped = grouped.join(scale, on=group_cols, how="left")

    # 6-7. finalize, then the missing-values rule
    out = []
    for i, name in enumerate(cols):
        g = Agg(f"{_P}{i}_", ctx)
        ok = g.n_valid > 0
        if not ctx.skipna:
            ok = ok & (nw.col(f"{_P}{i}__n_missing") == 0)
        out.append(nw.when(ok).then(spec._finalize(g, params)).alias(name))
    res = grouped.select(*group_cols, *out)
    if spec.revision:  # the first cutoff of each serie has no revision: null
        res = keys.join(res, on=group_cols, how="left")
    res = res.sort(*group_cols)
    return nw.maybe_reset_index(res).to_native()
