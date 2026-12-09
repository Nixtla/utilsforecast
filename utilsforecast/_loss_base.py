"""Two-level loss hierarchy and execution engine.

Level 1 (`BaseLoss`) owns universal data handling: float casting, NaN/null
normalization, row masking, group aggregation by `(cutoff, id)`, `skipna`,
`zero_division`, and deterministic `(cutoff, id)` sorting.

Level 2 defines input-kind bases (`PointLoss`, `SingleQuantileLoss`,
`MultiQuantileLoss`, `IntervalLoss`) and orthogonal behavior mixins
(`SeasonalNaiveScale`, `InSampleMeanScale`, `RevisionMixin`).
"""

from __future__ import annotations

import copy
import os
import reprlib
import sys
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

_UNSET: Any = object()
_SCALE_COL = "__ufl_scale"
_TOTAL_ROWS_COL = "__ufl_total_rows"


def _get_group_cols(df: Any, id_col: str, cutoff_col: str) -> list[str]:
    return [cutoff_col, id_col] if cutoff_col in df.columns else [id_col]


def safe_div(num: nw.Expr, den: nw.Expr, zero_division: Optional[float]) -> nw.Expr:
    """Divide `num` by `den`, mapping zero denominators to null or `zero_division`.

    Args:
        num: Numerator expression.
        den: Denominator expression.
        zero_division: Replacement value where `den == 0`, or `None` for null.
    """
    if zero_division is None:
        return num / nw.when(den != 0).then(den)
    return nw.when(den == 0).then(nw.lit(float(zero_division))).otherwise(num / den)


def _clean_cols(frame: nw.DataFrame, cols: Sequence[str]) -> nw.DataFrame:
    """Cast non-float inputs to Float64 and convert Polars NaN values to null."""
    unique_cols = list(dict.fromkeys(cols))
    if not unique_cols:
        return frame
    schema = frame.collect_schema()
    is_pandas = frame.implementation.is_pandas_like()
    exprs = []
    for c in unique_cols:
        if not schema[c].is_float():
            exprs.append(nw.col(c).cast(nw.Float64))
        elif not is_pandas:
            # pandas already treats NaN as missing; Polars keeps NaN distinct from null
            exprs.append(nw.col(c).fill_nan(None))
    return frame.with_columns(exprs) if exprs else frame


def _validate_skipna(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"`skipna` must be a bool, got {value!r}")
    return value


def _external_stacklevel() -> int:
    """Return `stacklevel` pointing warnings at the first frame outside this package."""
    package = os.path.dirname(__file__) + os.sep
    frame = sys._getframe(1)
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(package):
        frame = frame.f_back
        level += 1
    return level


def _quantiles_from_levels(level: Sequence[int]) -> np.ndarray:
    """Return sorted quantiles corresponding to prediction interval `level`s."""
    sorted_levels = sorted(level)
    alphas = [100 - lv for lv in sorted_levels]
    quantiles = [alpha / 200 for alpha in reversed(alphas)]
    quantiles.extend([1 - alpha / 200 for alpha in alphas])
    return np.array(quantiles)


def _models_from_levels(model_name: str, level: Sequence[int]) -> List[str]:
    """Return ordered quantile column names for `model_name` at `level`s."""
    sorted_levels = sorted(level)
    cols = [f"{model_name}-lo-{lv}" for lv in reversed(sorted_levels)]
    cols.extend([f"{model_name}-hi-{lv}" for lv in sorted_levels])
    return cols


class _AggGroup:
    """Accessor for one model's aggregated component columns inside `_combine`."""

    def __init__(self, idx: int):
        self._idx = idx

    def _col(self, part: str) -> str:
        return f"__ufl_{self._idx}_{part}"

    def __getitem__(self, component: str) -> nw.Expr:
        return nw.col(self._col(component))

    @property
    def scale(self) -> nw.Expr:
        return nw.col(_SCALE_COL)

    @property
    def n(self) -> nw.Expr:
        return nw.col(self._col("_n"))


# ---------------------------------------------------------------------------
# Level 1: Universal BaseLoss
# ---------------------------------------------------------------------------


class BaseLoss(ABC):
    """Top-level base class governing all loss functions and `evaluate()` dispatch.

    Subclasses implement `_expr` (or `_row_exprs` / `_combine` for multi-component
    losses) and inherit a Level-2 input base (`PointLoss`, `SingleQuantileLoss`,
    `MultiQuantileLoss`, `IntervalLoss`) plus optional mixins (`SeasonalNaiveScale`,
    `InSampleMeanScale`, `RevisionMixin`).
    """

    name: str
    agg: str = "mean"
    uses_target: bool = True
    needs_train: bool = False
    supports_zero_division: bool = False
    default_zero_division: Optional[float] = None
    mask_by_component: bool = False

    @property
    def requires_level(self) -> bool:
        return False

    def __init__(
        self,
        *,
        skipna: bool = True,
        zero_division: Any = _UNSET,
    ) -> None:
        self.skipna = _validate_skipna(skipna)
        if zero_division is _UNSET:
            self.zero_division: Optional[float] = (
                None
                if self.default_zero_division is None
                else float(self.default_zero_division)
            )
        else:
            self.zero_division = self._validate_zero_division(zero_division)

    def _validate_zero_division(self, value: Any) -> Optional[float]:
        if not self.supports_zero_division:
            raise TypeError(f"{self.name} does not support `zero_division`.")
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"`zero_division` must be a float or None, got {value!r}")
        return float(value)

    @property
    def eval_name(self) -> str:
        """Metric name emitted by `evaluate()`."""
        return self.name

    def _repr_params(self) -> dict[str, Any]:
        return {}

    def __repr__(self) -> str:
        params = self._repr_params()
        parts = [f"{k}={v!r}" for k, v in params.items()]
        if not self.skipna:
            parts.append("skipna=False")
        if (
            self.supports_zero_division
            and self.zero_division != self.default_zero_division
        ):
            parts.append(f"zero_division={self.zero_division!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Any,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        train_df: Optional[Any] = None,
        *,
        skipna: Optional[bool] = None,
        zero_division: Any = _UNSET,
    ) -> IntoDataFrameT:
        """Compute this loss grouped by `(cutoff_col, id_col)` or `id_col`."""
        eff_skipna = self.skipna if skipna is None else _validate_skipna(skipna)
        eff_zd = (
            self.zero_division
            if zero_division is _UNSET
            else self._validate_zero_division(zero_division)
        )

        outputs = self._resolve_models(models)
        pred_cols = list(dict.fromkeys(c for cs in outputs.values() for c in cs))
        frame = nw.from_native(df)
        target_cols = [target_col] if self.uses_target else []
        clean_targets = [*target_cols, *pred_cols, *self._extra_input_cols()]
        frame = _clean_cols(frame, clean_targets)

        self._validate(frame, outputs, target_col=target_col)
        frame, post_state = self._prepare(
            frame,
            pred_cols,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
        )
        group_cols = _get_group_cols(frame, id_col, cutoff_col)

        if not outputs:
            empty = frame.select(*group_cols).unique().sort(*group_cols)
            return nw.maybe_reset_index(empty).to_native()

        y = nw.col(target_col)
        groups = [_AggGroup(i) for i in range(len(outputs))]
        raw: list[nw.Expr] = []
        row_names: list[list[str]] = []

        for grp, cols in zip(groups, outputs.values()):
            pred, checked_cols = self._pred_expr(cols)
            comp_map = self._row_exprs(y, pred, zero_division=eff_zd)
            row_names.append(list(comp_map))
            raw.extend(expr.alias(grp._col(cname)) for cname, expr in comp_map.items())

            checked = (
                target_cols if self.mask_by_component else [*target_cols, *checked_cols]
            )
            if checked:
                inputs_ok = nw.all_horizontal(
                    *[~nw.col(c).is_null() for c in checked],
                    ignore_nulls=False,
                )
            else:
                inputs_ok = nw.lit(True)
            raw.append(inputs_ok.alias(grp._col("_ok")))

        selected = frame.select(*group_cols, *raw)
        schema = selected.collect_schema()

        need_counts = self.agg == "sum" or not eff_skipna
        masked: list[nw.Expr] = []
        all_comps: list[str] = []
        counts: list[nw.Expr] = []
        if not eff_skipna:
            counts.append(nw.len().alias(_TOTAL_ROWS_COL))

        for grp, cnames in zip(groups, row_names):
            comp_cols = [grp._col(c) for c in cnames]
            vals = [
                nw.col(c) if schema[c].is_float() else nw.col(c).cast(nw.Float64)
                for c in comp_cols
            ]
            ok_expr = nw.col(grp._col("_ok"))
            oks = [(v.is_finite() & ok_expr).fill_null(False) for v in vals]
            if not self.mask_by_component:
                all_ok = nw.all_horizontal(*oks, ignore_nulls=False)
                oks = [all_ok] * len(oks)

            masked.extend(
                nw.when(ok).then(v).alias(c) for c, v, ok in zip(comp_cols, vals, oks)
            )
            all_comps.extend(comp_cols)

            if self.mask_by_component and need_counts:
                any_ok = nw.any_horizontal(*oks, ignore_nulls=False)
                all_ok = nw.all_horizontal(*oks, ignore_nulls=False)
                masked.append(any_ok.cast(nw.Int64).alias(grp._col("_n")))
                masked.append(all_ok.cast(nw.Int64).alias(grp._col("_complete")))
                counts.append(nw.col(grp._col("_n")).sum())
                counts.append(nw.col(grp._col("_complete")).sum())
            elif need_counts:
                counts.append(nw.col(comp_cols[0]).count().alias(grp._col("_n")))

        aggs = [getattr(nw.col(*all_comps), self.agg)(), *counts]
        grouped = selected.select(*group_cols, *masked).group_by(*group_cols).agg(*aggs)

        scale_df = self._compute_scale(
            frame,
            group_cols=group_cols,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            train_df=train_df,
        )
        if scale_df is not None:
            grouped = grouped.join(scale_df, on=group_cols, how="left")

        out_exprs: list[nw.Expr] = []
        for grp, model_name in zip(groups, outputs):
            val = self._combine(grp, zero_division=eff_zd, id_col=id_col)
            valid = val.is_finite()
            if need_counts:
                valid = valid & (nw.col(grp._col("_n")) > 0)
            if not eff_skipna:
                complete_col = grp._col("_complete" if self.mask_by_component else "_n")
                valid = valid & (nw.col(complete_col) == nw.col(_TOTAL_ROWS_COL))
            out_exprs.append(
                nw.when(valid.fill_null(False)).then(val).alias(model_name)
            )

        result = grouped.select(*group_cols, *out_exprs)
        result = self._postprocess(result, post_state, group_cols=group_cols)
        result = result.sort(*group_cols)
        return nw.maybe_reset_index(result).to_native()

    # -- Hooks ----------------------------------------------------------------

    def _extra_input_cols(self) -> list[str]:
        return []

    def _validate(
        self,
        frame: nw.DataFrame,  # noqa: ARG002
        outputs: Mapping[str, list[str]],  # noqa: ARG002
        *,
        target_col: str,  # noqa: ARG002
    ) -> None:
        return None

    def _prepare(
        self,
        frame: nw.DataFrame,
        pred_cols: list[str],  # noqa: ARG002
        *,
        id_col: str,  # noqa: ARG002
        time_col: str,  # noqa: ARG002
        target_col: str,  # noqa: ARG002
        cutoff_col: str,  # noqa: ARG002
    ) -> tuple[nw.DataFrame, Any]:
        return frame, None

    @abstractmethod
    def _resolve_models(self, models: Any) -> Dict[str, List[str]]:
        """Map each output column name to the input prediction columns it reads."""

    @abstractmethod
    def _pred_expr(self, cols: List[str]) -> Tuple[Any, List[str]]:
        """Build the Narwhals prediction expression(s) and list every read column."""

    def _expr(
        self,
        y: nw.Expr,
        pred: Any,
        *,
        zero_division: Optional[float] = None,
    ) -> nw.Expr:
        raise NotImplementedError(
            f"{type(self).__name__} must implement `_expr` or `_row_exprs`."
        )

    def _row_exprs(
        self,
        y: nw.Expr,
        pred: Any,
        *,
        zero_division: Optional[float] = None,
    ) -> Dict[str, nw.Expr]:
        return {"value": self._expr(y, pred, zero_division=zero_division)}

    def _compute_scale(
        self,
        frame: nw.DataFrame,  # noqa: ARG002
        *,
        group_cols: List[str],  # noqa: ARG002
        id_col: str,  # noqa: ARG002
        time_col: str,  # noqa: ARG002
        target_col: str,  # noqa: ARG002
        cutoff_col: str,  # noqa: ARG002
        train_df: Optional[Any],  # noqa: ARG002
    ) -> Optional[nw.DataFrame]:
        return None

    def _combine(
        self,
        g: _AggGroup,
        *,
        zero_division: Optional[float],
        id_col: str,  # noqa: ARG002
    ) -> nw.Expr:
        if self.needs_train:
            return safe_div(g["value"], g.scale, zero_division)
        return g["value"]

    def _postprocess(
        self,
        result: nw.DataFrame,
        post_state: Any,  # noqa: ARG002
        *,
        group_cols: List[str],  # noqa: ARG002
    ) -> nw.DataFrame:
        return result

    @abstractmethod
    def eval_calls(
        self,
        models: List[str],
        level: Optional[Sequence[int]],
    ) -> List[Tuple[str, BaseLoss, Any]]:
        """Return `(metric_name, configured_loss, models_arg)` tuples for `evaluate()`."""


# ---------------------------------------------------------------------------
# Level 2: Input-Kind Base Classes
# ---------------------------------------------------------------------------


class PointLoss(BaseLoss):
    """Base for losses over point forecasts (`models: list[str]`)."""

    def _resolve_models(self, models: Any) -> Dict[str, List[str]]:
        return {m: [m] for m in models}

    def _pred_expr(self, cols: List[str]) -> Tuple[Any, List[str]]:
        return nw.col(cols[0]), cols

    def eval_calls(
        self,
        models: List[str],
        level: Optional[Sequence[int]],  # noqa: ARG002
    ) -> List[Tuple[str, BaseLoss, Any]]:
        return [(self.eval_name, self, models)]


class SingleQuantileLoss(BaseLoss):
    """Base for losses over a single quantile (`models: dict[str, str]`)."""

    @property
    def requires_level(self) -> bool:
        return True

    def __init__(
        self,
        q: float = 0.5,
        *,
        skipna: bool = True,
        zero_division: Any = _UNSET,
    ) -> None:
        self.q = float(q)
        super().__init__(skipna=skipna, zero_division=zero_division)

    def _repr_params(self) -> dict[str, Any]:
        return {"q": self.q} if self.q != 0.5 else {}

    def _resolve_models(self, models: Any) -> Dict[str, List[str]]:
        return {k: [v] for k, v in models.items()}

    def _pred_expr(self, cols: List[str]) -> Tuple[Any, List[str]]:
        return nw.col(cols[0]), cols

    def eval_calls(
        self,
        models: List[str],
        level: Optional[Sequence[int]],
    ) -> List[Tuple[str, BaseLoss, Any]]:
        if level is None:
            raise ValueError(f"{self.eval_name} requires setting `level`")
        calls: List[Tuple[str, BaseLoss, Any]] = []
        for lvl in level:
            quantiles = _quantiles_from_levels([lvl])
            for q, side in zip(quantiles, ("lo", "hi")):
                clone = copy.copy(self)
                clone.q = float(q)
                q_models = {m: f"{m}-{side}-{lvl}" for m in models}
                calls.append((f"{self.eval_name}_q{q}", clone, q_models))
        return calls


class MultiQuantileLoss(BaseLoss):
    """Base for losses over multiple quantiles (`models: dict[str, list[str]]`)."""

    @property
    def requires_level(self) -> bool:
        return True

    def __init__(
        self,
        quantiles: Optional[Sequence[float]] = None,
        *,
        skipna: bool = True,
        zero_division: Any = _UNSET,
    ) -> None:
        self.quantiles = (
            None if quantiles is None else np.asarray(quantiles, dtype=float)
        )
        super().__init__(skipna=skipna, zero_division=zero_division)

    def _repr_params(self) -> dict[str, Any]:
        if self.quantiles is None:
            return {}
        return {"quantiles": self.quantiles.tolist()}

    def _resolve_models(self, models: Any) -> Dict[str, List[str]]:
        if self.quantiles is None:
            raise ValueError(f"{self.name} requires `quantiles` to be set.")
        n = len(self.quantiles)
        resolved = {k: list(v) for k, v in models.items()}
        for model, pred_cols in resolved.items():
            if len(pred_cols) != n:
                raise ValueError(
                    f"Got {n} quantiles, but model {model!r} has "
                    f"{len(pred_cols)} columns: {pred_cols}."
                )
        return resolved

    def _pred_expr(self, cols: List[str]) -> Tuple[Any, List[str]]:
        return [nw.col(c) for c in cols], cols

    def eval_calls(
        self,
        models: List[str],
        level: Optional[Sequence[int]],
    ) -> List[Tuple[str, BaseLoss, Any]]:
        if level is None:
            raise ValueError(f"{self.eval_name} requires setting `level`")
        clone = copy.copy(self)
        if clone.quantiles is None:
            clone.quantiles = _quantiles_from_levels(level)
        q_models = {m: _models_from_levels(m, level) for m in models}
        return [(self.eval_name, clone, q_models)]


class IntervalLoss(BaseLoss):
    """Base for losses over prediction intervals (`{model}-lo/hi-{level}`)."""

    def __init__(
        self,
        level: Optional[int] = None,
        *,
        skipna: bool = True,
        zero_division: Any = _UNSET,
    ) -> None:
        if level is not None:
            self._validate_level(level)
        self.level = level
        super().__init__(skipna=skipna, zero_division=zero_division)

    @property
    def requires_level(self) -> bool:
        return self.level is None

    def _repr_params(self) -> dict[str, Any]:
        return {"level": self.level} if self.level is not None else {}

    def _validate_level(self, level: int) -> None:  # noqa: ARG002
        return None

    def _resolve_models(self, models: Any) -> Dict[str, List[str]]:
        if self.level is None:
            raise ValueError(f"{self.name} requires `level` to be set.")
        return {m: [f"{m}-lo-{self.level}", f"{m}-hi-{self.level}"] for m in models}

    def _pred_expr(self, cols: List[str]) -> Tuple[Any, List[str]]:
        return (nw.col(cols[0]), nw.col(cols[1])), cols

    def eval_calls(
        self,
        models: List[str],
        level: Optional[Sequence[int]],
    ) -> List[Tuple[str, BaseLoss, Any]]:
        if self.level is not None:
            return [(f"{self.eval_name}_level{self.level}", self, models)]
        if level is None:
            raise ValueError(f"{self.eval_name} requires setting `level`")
        calls: List[Tuple[str, BaseLoss, Any]] = []
        for lvl in level:
            self._validate_level(lvl)
            clone = copy.copy(self)
            clone.level = lvl
            calls.append((f"{self.eval_name}_level{lvl}", clone, models))
        return calls


# ---------------------------------------------------------------------------
# Level 2: Orthogonal Behavior Mixins (Train Scaling & Revision Pairing)
# ---------------------------------------------------------------------------


class _TrainScaleMixin:
    """Mixin computing per-group scales from `train_df`."""

    needs_train: bool = True
    supports_zero_division: bool = True

    def _train_row_expr(
        self,
        y: nw.Expr,
        *,
        lag_over: List[str],
        time_col: str,
    ) -> nw.Expr:
        raise NotImplementedError

    def _compute_scale(
        self,
        frame: nw.DataFrame,
        *,
        group_cols: List[str],
        id_col: str,
        time_col: str,
        target_col: str,
        cutoff_col: str,
        train_df: Optional[Any],
    ) -> nw.DataFrame:
        if train_df is None:
            raise ValueError(f"{getattr(self, 'name', 'loss')} requires `train_df`.")
        train = nw.from_native(train_df)
        missing = set(frame[id_col].unique().to_list()) - set(
            train[id_col].unique().to_list()
        )
        if missing:
            raise ValueError(
                "The following series are missing from the train_df: "
                f"{reprlib.repr(missing)}"
            )
        per_cutoff = len(group_cols) == 2 and cutoff_col in train.columns
        lag_over = group_cols if per_cutoff else [id_col]
        train = _clean_cols(train.select(*lag_over, time_col, target_col), [target_col])
        expr = self._train_row_expr(
            nw.col(target_col), lag_over=lag_over, time_col=time_col
        ).cast(nw.Float64)
        train = train.with_columns(expr.alias(_SCALE_COL)).select(
            *lag_over, time_col, _SCALE_COL
        )
        if len(group_cols) == 2 and not per_cutoff:
            cutoffs = frame.select(*group_cols).unique()
            train = train.join(cutoffs, on=id_col, how="inner").filter(
                nw.col(time_col) <= nw.col(cutoff_col)
            )
        finite = nw.col(_SCALE_COL).is_finite().fill_null(False)
        return train.group_by(*group_cols).agg(
            nw.when(finite).then(nw.col(_SCALE_COL)).mean().alias(_SCALE_COL)
        )


class SeasonalNaiveScale(_TrainScaleMixin):
    """Scale by the mean error of the seasonal naive forecast over `train_df`."""

    def __init__(self, seasonality: int, **kwargs: Any) -> None:
        self.seasonality = seasonality
        super().__init__(**kwargs)

    def _repr_params(self) -> dict[str, Any]:
        params = super()._repr_params()  # type: ignore[misc]
        return {"seasonality": self.seasonality, **params}

    def _scale_expr(self, y: nw.Expr, naive: nw.Expr) -> nw.Expr:
        return self._expr(y, naive)  # type: ignore[attr-defined]

    def _train_row_expr(
        self,
        y: nw.Expr,
        *,
        lag_over: List[str],
        time_col: str,
    ) -> nw.Expr:
        # order_by=time_col ensures unsorted train_df yields exact lags (#340)
        naive = y.shift(self.seasonality).over(*lag_over, order_by=time_col)
        return self._scale_expr(y, naive)


class InSampleMeanScale(_TrainScaleMixin):
    """Scale by the mean of `target_col` over each training window."""

    def _train_row_expr(
        self,
        y: nw.Expr,
        *,
        lag_over: List[str],  # noqa: ARG002
        time_col: str,  # noqa: ARG002
    ) -> nw.Expr:
        return y


def _warn_uneven_cutoffs(
    df: nw.DataFrame,
    cutoffs: nw.DataFrame,
    id_col: str,
    time_col: str,
    cutoff_col: str,
) -> None:
    """Warn about series with a revision spanning more steps than the usual one."""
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


def _consecutive_forecast_pairs(
    df: Any,
    models: List[str],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
    *,
    uses_target: bool = True,
) -> tuple[nw.DataFrame, nw.DataFrame]:
    """Pair each forecast with its revision from the next cutoff, for the same date."""
    frame = nw.from_native(df)
    if cutoff_col not in frame.columns:
        raise ValueError(
            f"Forecast volatility compares forecasts across cutoffs, but `df` has no "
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
    _warn_uneven_cutoffs(frame, cutoffs, id_col, time_col, cutoff_col)
    target = [target_col] if uses_target else []
    before = frame.select(id_col, time_col, "_fcd", *target, *models)
    update = frame.select(
        id_col,
        time_col,
        cutoff_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        *[nw.col(m).alias(f"{m}_update") for m in models],
    )
    pairs = before.join(update, on=[id_col, time_col, "_fcd"])
    if pairs.shape[0] == 0:
        raise ValueError(
            "No target date is forecasted from two consecutive cutoffs, so forecast "
            "volatility is undefined. Run cross-validation with more than one window "
            "and a `step_size` smaller than the horizon."
        )
    return pairs, cutoffs.select(cutoff_col, id_col)


class RevisionMixin:
    """Mixin pairing each forecast with its revision from the next cutoff."""

    def _prepare(
        self,
        frame: nw.DataFrame,
        pred_cols: list[str],
        *,
        id_col: str,
        time_col: str,
        target_col: str,
        cutoff_col: str,
    ) -> tuple[nw.DataFrame, nw.DataFrame]:
        return _consecutive_forecast_pairs(
            frame,
            pred_cols,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            uses_target=getattr(self, "uses_target", True),
        )

    def _pred_expr(self, cols: List[str]) -> Tuple[Any, List[str]]:
        before, base_cols = super()._pred_expr(cols)  # type: ignore[misc]
        update, update_cols = super()._pred_expr([f"{c}_update" for c in cols])  # type: ignore[misc]
        return (before, update), [*base_cols, *update_cols]

    def _postprocess(
        self,
        result: nw.DataFrame,
        post_state: Any,
        *,
        group_cols: List[str],
    ) -> nw.DataFrame:
        return post_state.join(result, on=group_cols, how="left")
