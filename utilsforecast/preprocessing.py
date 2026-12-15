"""Utilities for processing data before training/analysis"""

__all__ = ["id_time_grid", "fill_gaps"]


import re
import warnings
from datetime import date, datetime, tzinfo
from typing import Literal, Optional, Union

import narwhals as nw
import numpy as np
import pandas as pd

from ._grid import (
    _DAY_NANOS,
    _UNIT_NANOS,
    _to_instants,
    build_grid,
    check_step_fits_unit,
    first_off_anchor,
    locate,
    parse_freq,
    sort_order,
)
from .compat import DFType, pl, pl_DataFrame, pl_Series
from .validation import validate_format, validate_freq

_EMPTY_SERIES_MSG = "Some series don't have any times between their start and end"
_DUPLICATES_MSG = (
    "Series contain duplicate timestamps. Each (`{id_col}`, `{time_col}`) pair must be unique."
)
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
    if ts.tz is not None:
        if tz is None:
            raise ValueError(
                f"`{which}` {bound!r} is timezone-aware but the time column has no timezone."
            )
        ts = ts.tz_convert("UTC").tz_localize(None)
        return _to_unit(int(ts.asm8.view(np.int64)), ts.unit, unit, ceil=is_start)
    wall = _to_unit(int(ts.asm8.view(np.int64)), ts.unit, unit, ceil=is_start)
    if whole_day and not is_start:
        wall += _DAY_NANOS // _UNIT_NANOS[unit] - 1
    if tz is None:
        return wall
    # a skipped wall time moves forward; a repeated one is the first occurrence,
    # the second for fold=1, and a whole-day end covers both
    first, second = _to_instants(np.array([wall]), unit, tz)
    later = (whole_day and not is_start) or (not whole_day and ts.fold == 1)
    return int((second if later else first)[0])


def _resolve_bound(
    bound,
    which: Literal["start", "end"],
    codes: np.ndarray,
    times: np.ndarray,
    n_series: int,
    *,
    unit: Optional[str],
    tz,
) -> np.ndarray:
    """Inclusive int64 bound per series, in the encoding of `times`.

    Rows are sorted by (code, time) and every series has some.
    """
    is_start = which == "start"
    if isinstance(bound, str) and bound == "per_serie":
        side = "left" if is_start else "right"
        edge = np.searchsorted(codes, np.arange(n_series), side=side)
        return times[edge if is_start else edge - 1]
    if isinstance(bound, str) and bound == "global":
        return np.full(n_series, times.min() if is_start else times.max())
    return np.full(n_series, _bound_to_i8(bound, which, unit=unit, tz=tz))


def _grid(df, freq, start, end, id_col: str, time_col: str):
    """Validate the input and build the grid.

    Returns the input frame, the grid frame (None if the input is empty) and
    `(order, codes, times, grid_codes, grid_times)`: the rows sorted by (code, time)
    through `order` (None if already sorted), and the grid in the same encoding.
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
                f"freq {freq!r} is finer than a day but the time column has type Date."
            )
    frame = nw.from_native(df, eager_only=True)
    if len(frame) == 0:
        return frame, None, None

    # series codes follow the sorted unique ids
    uids = frame[id_col].unique().sort()
    if isinstance(df, pl_DataFrame):
        keys = (
            frame.select(id_col)
            .with_row_index("__row")
            .join(uids.to_frame().with_row_index("__code"), on=id_col, how="left")
        )
        codes = np.empty(len(frame), dtype=np.int64)
        codes[keys["__row"].to_numpy()] = keys["__code"].to_numpy()
    else:
        # same order as `uids`, much faster than the join
        codes = pd.factorize(df[id_col], sort=True)[0].astype(np.int64)
    n_series = len(uids)
    order = sort_order(codes, values)
    if order is not None:
        codes, values = codes[order], values[order]
    if np.any((codes[1:] == codes[:-1]) & (values[1:] == values[:-1])):
        raise ValueError(_DUPLICATES_MSG.format(id_col=id_col, time_col=time_col))

    starts = _resolve_bound(start, "start", codes, values, n_series, unit=unit, tz=tz)
    ends = _resolve_bound(end, "end", codes, values, n_series, unit=unit, tz=tz)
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
    grid_codes, grid_times = build_grid(
        codes, values, step, unit=unit, tz=tz, starts=starts, ends=ends
    )
    counts = np.diff(np.searchsorted(grid_codes, np.arange(n_series + 1)))
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        names = [uids.item(int(i)) for i in empty[:10]]
        raise ValueError(f"{_EMPTY_SERIES_MSG}: {names}.")
    off = first_off_anchor(codes, values, step, unit=unit, tz=tz)
    if off is not None:
        warnings.warn(
            f"Some series don't start on the anchor of freq {freq!r}, "
            f"e.g. {id_col}={uids.item(off)!r}. Their grid follows their own dates. "
            "To silence this warning use "
            "warnings.filterwarnings('ignore', message='.*anchor.*').",
            UserWarning,
            stacklevel=3,
        )
    grid_ids = uids[grid_codes]
    grid_ds = nw.from_native(_i8_to_time(grid_times, times), series_only=True)
    grid = nw.from_dict({id_col: grid_ids.alias(id_col), time_col: grid_ds.alias(time_col)})
    return frame, grid, (order, codes, values, grid_codes, grid_times)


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
    month most of the serie's rows have. The anchor in `freq` (e.g. the 'SUN'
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
    frame, grid, _ = _grid(df, freq, start, end, id_col, time_col)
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
    month most of the serie's rows have. The anchor in `freq` (e.g. the 'SUN'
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
    frame, grid, rows = _grid(df, freq, start, end, id_col, time_col)
    if grid is None:
        return nw.maybe_reset_index(frame).to_native()
    order, codes, times, grid_codes, grid_times = rows
    pos = locate(codes, times, grid_codes, grid_times)
    hit = pos >= 0
    row = np.arange(pos.size) if order is None else order
    # input row of each grid row, -1 for a new one
    src = np.full(grid_codes.size, -1)
    src[pos[hit]] = row[hit]
    others = frame.drop(id_col, time_col).to_native()
    if isinstance(others, pl_DataFrame):
        idx = pl.Series(src)
        others = others.select(pl.all().gather(pl.when(idx >= 0).then(idx)))
    else:
        others = others.reset_index(drop=True).reindex(src).reset_index(drop=True)
    res = nw.concat([grid, nw.from_native(others, eager_only=True)], how="horizontal")
    lost = pos.size - hit.sum()
    if lost:
        uid, ds = frame.select(id_col, time_col).row(int(row[~hit].min()))
        warnings.warn(
            f"Some values were lost during filling: {lost} input row(s) not on "
            f"the grid of freq {freq!r}, e.g. ({id_col}={uid!r}, {time_col}={ds}). "
            "Make sure all your times meet the specified frequency.",
            UserWarning,
            stacklevel=2,
        )
    return nw.maybe_reset_index(res).to_native()
