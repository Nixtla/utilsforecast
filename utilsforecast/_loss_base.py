"""`Loss` base class and the engine that runs every loss."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

_P = "__ufl_"  # prefix of internal columns, cannot collide with user columns
_SCALE = f"{_P}scale"


class _Default:
    """Marks a toggle that was not passed, so an explicit None can still win."""

    def __repr__(self) -> str:
        return "default"


_DEFAULT: Any = _Default()


def _pick(*values: Any) -> Any:
    """First value that was passed (not `_DEFAULT`)."""
    return next(v for v in values if v is not _DEFAULT)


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
    name: str
    input_kind: str = "point"  # point | quantile | quantiles | interval
    revision: bool = False
    needs_train: bool = False
    uses_target: bool = True
    agg: str = "mean"  # mean | sum
    scale: Optional[Any] = None  # a `Scale` component
    ratio: bool = False

    def __init__(
        self,
        *,
        skipna: Optional[bool] = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ):
        if zero_division is not _DEFAULT and not self.ratio:
            raise TypeError(f"{self.name} does not accept zero_division")
        self.skipna = skipna
        self.zero_division = zero_division
        self.__name__ = self.name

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


def _pred(kind: str, cols: list[str]) -> Any:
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
    from .losses import _get_group_cols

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
    frame = spec._prepare(frame, models, ctx, params)
    group_cols = _get_group_cols(frame, ctx.id_col, ctx.cutoff_col)

    # 4-5. components per model plus the input mask
    y = nw.col(ctx.target_col)
    comps: dict[str, list[str]] = {}
    exprs = []
    for i, (name, pcols) in enumerate(cols.items()):
        p = f"{_P}{i}_"
        rows = spec._rows(y, _pred(spec.input_kind, pcols), params)
        comps[name] = [f"{p}{k}" for k in rows]
        exprs += [e.alias(f"{p}{k}") for k, e in rows.items()]
        in_cols = target + pcols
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

    # 6-7. finalize, then the missing-values rule
    out = []
    for i, name in enumerate(cols):
        g = Agg(f"{_P}{i}_", ctx)
        ok = g.n_valid > 0
        if not ctx.skipna:
            ok = ok & (nw.col(f"{_P}{i}__n_missing") == 0)
        out.append(nw.when(ok).then(spec._finalize(g, params)).alias(name))
    res = grouped.select(*group_cols, *out).sort(*group_cols)
    return nw.maybe_reset_index(res).to_native()
