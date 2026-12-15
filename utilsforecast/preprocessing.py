"""Utilities for processing data before training/analysis"""

__all__ = ["id_time_grid", "fill_gaps"]


import re
import warnings
from datetime import date, datetime, tzinfo
from typing import Optional, Union

import narwhals as nw
import numpy as np
import pandas as pd

from ._grid import (
    _DAY_NANOS,
    _UNIT_NANOS,
    _group_max,
    _group_min,
    _to_instants,
    check_step_fits_unit,
    expand,
    first_off_anchor,
    k_range,
    make_axis,
    parse_freq,
    place,
)
from .compat import DFType, pl, pl_DataFrame, pl_Series
from .validation import validate_format, validate_freq

_EMPTY_SERIES_MSG = "Some series don't have any times between their start and end"
_DUPLICATES_MSG = "Series contain duplicate timestamps. Each (`{id_col}`, `{time_col}`) pair must be unique."
_FULL_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_I8 = np.iinfo(np.int64)


def _time_to_i8(times) -> tuple[np.ndarray, Optional[str], Optional[tzinfo]]:
    """Times as int64: raw ints, or epoch values in their unit (UTC if tz-aware)."""
    if isinstance(times, pl_Series):
        if times.dtype == pl.Date:
            times = times.cast(pl.Datetime("ms"))
        if times.dtype == pl.Datetime:
            dtype = times.dtype
            return times.to_physical().to_numpy(), dtype.time_unit, dtype.time_zone
    elif pd.api.types.is_datetime64_any_dtype(times.dtype):
        idx = pd.DatetimeIndex(times)
        return idx.asi8, idx.unit, idx.tz
    values = np.asarray(times.to_numpy())
    if values.dtype.kind == "u" and values.size and values.max() > _I8.max:
        raise ValueError(
            f"Time column {times.name!r} has values above the int64 maximum."
        )
    return values.astype(np.int64), None, None


def _i8_to_time(values: np.ndarray, like):
    """Inverse of `_time_to_i8`, with the exact dtype of `like`."""
    _, unit, tz = _time_to_i8(like.head(0))
    if unit is not None:
        values = values.view(f"M8[{unit}]")
    if isinstance(like, pl_Series):
        out = pl_Series(like.name, values)
        if tz is not None:
            out = out.dt.replace_time_zone("UTC").dt.convert_time_zone(tz)
        return out.cast(like.dtype)
    out = pd.Series(values, name=like.name)
    if tz is not None:
        out = out.dt.tz_localize("UTC").dt.tz_convert(tz)
    return out.astype(like.dtype)


def _to_unit(value: int, src: str, dst: str, ceil: bool) -> int:
    """Convert an epoch value between units, rounding inexact ones as asked."""
    a, b = _UNIT_NANOS[src], _UNIT_NANOS[dst]
    if a >= b:
        return value * (a // b)
    return -(-value // (b // a)) if ceil else value // (b // a)


def _bound_to_i8(bound, which: str, *, unit: Optional[str], tz) -> int:
    is_int = isinstance(bound, (int, np.integer)) and not isinstance(bound, bool)
    if unit is None:
        if not is_int:
            raise ValueError(
                f"Time column has an integer type but `{which}` is {bound!r}. "
                f"`{which}` must be 'per_serie', 'global' or an integer."
            )
        return int(bound)
    if isinstance(bound, str):
        if not _FULL_DATE.match(bound):
            raise ValueError(
                f"Bound {bound!r} isn't a valid ISO date. "
                "Use at least a full date, e.g. '2024-01-31'."
            )
        whole_day = _DATE_ONLY.match(bound) is not None
    elif isinstance(bound, (date, np.datetime64)):
        whole_day = isinstance(bound, date) and not isinstance(bound, datetime)
    else:
        raise ValueError(
            f"Time column has a datetime type but `{which}` is {bound!r}. `{which}` "
            "must be 'per_serie', 'global', a string, date or datetime."
        )
    ts = pd.Timestamp(bound)
    is_start = which == "start"

    def checked(value: int) -> int:
        # int64 min is NaT; no clamping, like integer bounds
        if not _I8.min < value <= _I8.max:
            raise ValueError(
                f"`{which}` {bound!r} is outside the range of the time column's "
                f"type datetime[{unit}]."
            )
        return value

    if ts.tz is not None:
        if tz is None:
            raise ValueError(
                f"`{which}` {bound!r} is timezone-aware but the time column has no timezone."
            )
        ts = ts.tz_convert("UTC").tz_localize(None)
        return checked(
            _to_unit(int(ts.asm8.view(np.int64)), ts.unit, unit, ceil=is_start)
        )
    wall = _to_unit(int(ts.asm8.view(np.int64)), ts.unit, unit, ceil=is_start)
    if whole_day and not is_start:
        wall += _DAY_NANOS // _UNIT_NANOS[unit] - 1
    wall = checked(wall)
    if tz is None:
        return wall
    # a skipped wall time moves forward; a repeated one is the first occurrence,
    # the second for fold=1, and a whole-day end covers both
    first, second = _to_instants(np.array([wall]), unit, tz)
    later = (whole_day and not is_start) or (not whole_day and ts.fold == 1)
    return int((second if later else first)[0])


def _resolve_bound(
    bound, which: str, edge: np.ndarray, *, unit: Optional[str], tz
) -> np.ndarray:
    """Inclusive int64 bound per series; `edge` is each series' first or last time."""
    if isinstance(bound, str) and bound == "per_serie":
        return edge
    if isinstance(bound, str) and bound == "global":
        return np.full(edge.size, edge.min() if which == "start" else edge.max())
    return np.full(edge.size, _bound_to_i8(bound, which, unit=unit, tz=tz))


def _series_codes(df, id_col: str):
    """Sorted unique ids and each row's position in them."""
    if isinstance(df, pl_DataFrame):
        # frame-level unique and join run on all cores, Series.unique doesn't
        uids = df.select(id_col).unique().sort(id_col)
        # the join's row order isn't guaranteed (maintain_order needs polars>=1.17)
        joined = (
            df.select(id_col)
            .with_row_index("__row")
            .join(uids.with_row_index("__code"), on=id_col, how="left")
        )
        codes = np.empty(len(df), dtype=np.int64)
        codes[joined["__row"].to_numpy()] = joined["__code"].to_numpy()
        return nw.from_native(uids[id_col], series_only=True), codes
    codes, uniques = pd.factorize(df[id_col], sort=True)
    uids = pd.Series(uniques, name=id_col, dtype=df[id_col].dtype)
    return nw.from_native(uids, series_only=True), codes.astype(np.int64, copy=False)


def _grid(df, freq, start, end, id_col: str, time_col: str):
    """Validate the input and build the grid.

    Returns the input frame, the grid frame (None if the input is empty), the
    input row of each grid row (-1 for a new one) and the input rows off the grid.
    """
    validate_format(df, id_col=id_col, time_col=time_col, target_col=None)
    if isinstance(freq, (bool, np.bool_, float, np.floating)):
        raise ValueError(f"freq must be a string or a positive integer, got {freq!r}.")
    times = df[time_col]
    validate_freq(times, freq=freq)
    step = parse_freq(freq, "polars" if isinstance(df, pl_DataFrame) else "pandas")
    values, unit, tz = _time_to_i8(times)
    if unit is not None:
        check_step_fits_unit(step, unit)
        is_date = isinstance(times, pl_Series) and times.dtype == pl.Date
        if is_date and step.kind == "fixed" and step.n % _DAY_NANOS:
            raise ValueError(
                f"freq {freq!r} isn't a whole number of days but the time column has type Date."
            )
    frame = nw.from_native(df, eager_only=True)
    if len(frame) == 0:
        return frame, None, None, None

    uids, codes = _series_codes(df, id_col)
    first = _group_min(codes, values, len(uids))
    last = (
        _group_max(codes, values, len(uids))
        if end == "per_serie"
        else np.array([values.max()])
    )
    starts = _resolve_bound(start, "start", first, unit=unit, tz=tz)
    ends = _resolve_bound(
        end, "end", np.broadcast_to(last, first.shape), unit=unit, tz=tz
    )
    if unit is None:
        # the grid stays within the bounds, so in-range bounds can't overflow
        dtype = np.asarray(times.head(0).to_numpy()).dtype
        info = np.iinfo(dtype)
        for which, bound, resolved in (("start", start, starts), ("end", end, ends)):
            if not info.min <= resolved[0] <= min(info.max, _I8.max):
                raise ValueError(
                    f"`{which}` {bound!r} is outside the range of the time "
                    f"column's type {dtype}."
                )
    axis = make_axis(codes, values, first, step, unit=unit, tz=tz)
    k_lo, k_hi = k_range(axis, starts, ends)
    grid_codes, grid_times, counts = expand(axis, k_lo, k_hi)
    src, lost, dup = place(axis, codes, values, k_lo, counts, grid_times)
    if dup:
        raise ValueError(_DUPLICATES_MSG.format(id_col=id_col, time_col=time_col))
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        names = [uids.item(int(i)) for i in empty[:10]]
        raise ValueError(f"{_EMPTY_SERIES_MSG}: {names}.")
    off = first_off_anchor(first, step, unit=unit, tz=tz)
    if off is not None:
        warnings.warn(
            f"Some series don't start on the anchor of freq {freq!r}, "
            f"e.g. {id_col}={uids.item(off)!r}. Their grid follows their own dates. "
            "To silence this warning use "
            "warnings.filterwarnings('ignore', message='.*anchor.*').",
            UserWarning,
            stacklevel=3,
        )
    # a fresh RangeIndex: narwhals<2.25 keeps the repeated labels of uids[grid_codes]
    grid_ids = nw.maybe_reset_index(uids[grid_codes])
    grid_ds = nw.from_native(_i8_to_time(grid_times, times), series_only=True)
    grid = nw.from_dict(
        {id_col: grid_ids.alias(id_col), time_col: grid_ds.alias(time_col)}
    )
    outside = (values[lost] < starts[codes[lost]]) | (values[lost] > ends[codes[lost]])
    return frame, grid, src, (lost[outside], lost[~outside])


def id_time_grid(
    df: DFType,
    freq: Union[str, int],
    start: Union[str, int, date, datetime] = "per_serie",
    end: Union[str, int, date, datetime] = "global",
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DFType:
    """Generate all expected combiations of ids and times.

    Each serie's grid starts from its own first timestamp and steps by `freq` in
    both directions. Bounds only limit the range, they never shift the grid.
    Hourly and finer frequencies are fixed durations. Daily and coarser ones
    follow the calendar on the wall clock, at the time of day and day of the
    month most of the serie's rows have; a serie whose rows are all on month ends
    stays on month ends. On a timezone-aware column these grids follow the local
    clock, or UTC for a serie whose rows agree on a UTC time of day but not on a
    local one. The anchor in `freq` (e.g. the 'SUN'
    in 'W-SUN') doesn't move the grid, a serie that doesn't start on it raises
    a warning.

    Args:
        df (pandas or polars DataFrame): Input data
        freq (str or int): Series' frequency. A pandas offset alias for pandas
            dataframes, a polars interval for polars ones, or a positive integer
            for integer time columns.
        start (str, int, date or datetime, optional): Earliest time of each serie's grid.
            * 'per_serie' uses each serie's first timestamp
            * 'global' uses the first timestamp seen in the data
            * A date, or a string with only a date such as '2000-01-01', is 00:00 of that day
            * A datetime, or a string with a time such as '2000-01-01 06:00', is that exact time
            * An integer, for integer time columns
            Strings must hold at least a full ISO date (YYYY-MM-DD).
            Timezone-naive values are wall times in the time column's timezone. A wall time
            the clock skips moves forward to the next valid time, and a repeated one is the
            first occurrence, or the second for a datetime with fold=1.
            A timezone-aware value requires a timezone-aware time column.
            Defaults to "per_serie".
        end (str, int, date or datetime, optional): Latest time of each serie's grid.
            * 'per_serie' uses each serie's last timestamp
            * 'global' uses the last timestamp seen in the data
            * A date, or a string with only a date such as '2000-01-01', is the whole day
            * A datetime, or a string with a time such as '2000-01-01 06:00', is that exact time
            * An integer, for integer time columns
            Same parsing rules as `start`.
            Defaults to "global".
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.

    Returns:
        pandas or polars DataFrame: Dataframe with expected ids and times, sorted by
            id and time. The id and time columns keep their types.

    Raises:
        ValueError: If the inputs are invalid, there are duplicate (id, time) pairs or
            a serie has no times between its start and end.
        NotImplementedError: If `freq` isn't supported.
    """
    frame, grid, _, _ = _grid(df, freq, start, end, id_col, time_col)
    if grid is None:
        grid = frame.select(id_col, time_col)
    return nw.maybe_reset_index(grid).to_native()


def fill_gaps(
    df: DFType,
    freq: Union[str, int],
    start: Union[str, int, date, datetime] = "per_serie",
    end: Union[str, int, date, datetime] = "global",
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DFType:
    """Enforce start and end datetimes for dataframe.

    Each serie's grid starts from its own first timestamp and steps by `freq` in
    both directions. Bounds only limit the range, they never shift the grid.
    Hourly and finer frequencies are fixed durations. Daily and coarser ones
    follow the calendar on the wall clock, at the time of day and day of the
    month most of the serie's rows have; a serie whose rows are all on month ends
    stays on month ends. On a timezone-aware column these grids follow the local
    clock, or UTC for a serie whose rows agree on a UTC time of day but not on a
    local one. The anchor in `freq` (e.g. the 'SUN'
    in 'W-SUN') doesn't move the grid, a serie that doesn't start on it raises
    a warning.
    Input rows that aren't on the grid are dropped with a warning.

    Args:
        df (pandas or polars DataFrame): Input data
        freq (str or int): Series' frequency. A pandas offset alias for pandas
            dataframes, a polars interval for polars ones, or a positive integer
            for integer time columns.
        start (str, int, date or datetime, optional): Earliest time of each serie's grid.
            * 'per_serie' uses each serie's first timestamp
            * 'global' uses the first timestamp seen in the data
            * A date, or a string with only a date such as '2000-01-01', is 00:00 of that day
            * A datetime, or a string with a time such as '2000-01-01 06:00', is that exact time
            * An integer, for integer time columns
            Strings must hold at least a full ISO date (YYYY-MM-DD).
            Timezone-naive values are wall times in the time column's timezone. A wall time
            the clock skips moves forward to the next valid time, and a repeated one is the
            first occurrence, or the second for a datetime with fold=1.
            A timezone-aware value requires a timezone-aware time column.
            Defaults to "per_serie".
        end (str, int, date or datetime, optional): Latest time of each serie's grid.
            * 'per_serie' uses each serie's last timestamp
            * 'global' uses the last timestamp seen in the data
            * A date, or a string with only a date such as '2000-01-01', is the whole day
            * A datetime, or a string with a time such as '2000-01-01 06:00', is that exact time
            * An integer, for integer time columns
            Same parsing rules as `start`.
            Defaults to "global".
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.

    Returns:
        pandas or polars DataFrame: Dataframe with gaps filled, sorted by id and time,
            with columns `[id_col, time_col, *other columns]` and, for pandas, a new
            RangeIndex. The id and time columns keep their types. New rows have nulls
            in the other columns, so pandas casts their ints to float and their bools
            to object.

    Raises:
        ValueError: If the inputs are invalid, there are duplicate (id, time) pairs or
            a serie has no times between its start and end.
        NotImplementedError: If `freq` isn't supported.
    """
    frame, grid, src, lost = _grid(df, freq, start, end, id_col, time_col)
    if grid is None:
        return nw.maybe_reset_index(frame).to_native()
    others = frame.drop(id_col, time_col).to_native()
    if isinstance(others, pl_DataFrame):
        idx = pl.Series(src)
        others = others.select(pl.all().gather(pl.when(idx >= 0).then(idx)))
    else:
        others = others.reset_index(drop=True).reindex(src).reset_index(drop=True)
    res = nw.concat([grid, nw.from_native(others, eager_only=True)], how="horizontal")
    outside, off_grid = lost
    if outside.size or off_grid.size:
        parts = []
        if outside.size:
            parts.append(
                f"{outside.size} input row(s) are outside start/end and were dropped"
            )
        if off_grid.size:
            uid, ds = frame.select(id_col, time_col).row(int(off_grid[0]))
            parts.append(
                f"{off_grid.size} input row(s) not on the grid of freq {freq!r}, "
                f"e.g. ({id_col}={uid!r}, {time_col}={ds}). "
                "Make sure all your times meet the specified frequency"
            )
        warnings.warn(
            f"Some values were lost during filling: {'; '.join(parts)}.",
            UserWarning,
            stacklevel=2,
        )
    return nw.maybe_reset_index(res).to_native()
