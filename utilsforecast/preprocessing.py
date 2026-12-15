"""Utilities for processing data before training/analysis"""

__all__ = ["id_time_grid", "fill_gaps"]


import warnings
from datetime import date, datetime
from functools import partial
from typing import Union

import numpy as np
import pandas as pd

from .compat import DFType, pl, pl_DataFrame, pl_Series
from .processing import group_by, repeat
from .validation import _is_int_dtype, validate_format, validate_freq

_EMPTY_SERIES_MSG = "Some series don't have any times between their start and end."


def _parse_bound(bound, tz):
    if isinstance(bound, str):
        if bound in ("per_serie", "global"):
            return bound
        # numpy only parses ISO dates, pandas also accepts ambiguous formats
        iso_year = np.datetime64(bound[:10]).astype("datetime64[Y]")
        if str(iso_year) != str(pd.Timestamp(bound).year):
            raise ValueError(f"Bound {bound!r} isn't a valid ISO date.")
    elif not isinstance(bound, (date, np.datetime64)):
        raise ValueError(f"Time column has a datetime type but the bound is {bound!r}.")
    bound = pd.Timestamp(bound)
    if tz is None:
        return bound
    if bound.tz is None:
        return bound.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
    return bound.tz_convert(tz)


def _to_wall_time(times, tz):
    return times if times.tz is None else times.tz_convert(tz).tz_localize(None)


# numpy unit of each pandas offset, quarters are taken as 3 months
_OFFSET_UNITS = [
    (pd.offsets.Nano, "ns"),
    (pd.offsets.Micro, "us"),
    (pd.offsets.Milli, "ms"),
    (pd.offsets.Second, "s"),
    (pd.offsets.Minute, "m"),
    (pd.offsets.Hour, "h"),
    ((pd.offsets.Day, pd.offsets.BusinessDay), "D"),
    (pd.offsets.Week, "W"),
    ((pd.offsets.MonthBegin, pd.offsets.MonthEnd), "M"),
    ((pd.offsets.QuarterBegin, pd.offsets.QuarterEnd), "Q"),
    ((pd.offsets.YearBegin, pd.offsets.YearEnd), "Y"),
]
_FIXED_UNITS = ("h", "m", "s", "ms", "us", "ns")


def _offset_unit(offset) -> tuple[str, int]:
    if isinstance(offset.base, pd.offsets.BusinessDay) and offset.n != 1:
        raise NotImplementedError("Multiple of a business day")
    for cls, unit in _OFFSET_UNITS:
        if isinstance(offset.base, cls):
            return ("M", 3 * offset.n) if unit == "Q" else (unit, offset.n)
    raise NotImplementedError(f"Unsupported frequency: {offset.freqstr}")


def _uses_utc_grid(all_times: pd.DatetimeIndex, ids: pd.Series):
    """Per serie, whether its times of day are more regular in UTC than in the column's timezone.

    None when no serie is, which is the common case of a single local time of day."""
    codes, unique = pd.factorize(all_times)

    def time_of_day(tz):
        wall_times = _to_wall_time(unique, tz)
        return (wall_times - wall_times.floor("D")).asi8

    local = time_of_day(all_times.tz)
    utc = time_of_day("UTC")
    if (local == local[0]).all() and (local[0] == 0 or utc.all()):
        # one local time of day, UTC at best ties and has no more midnights
        return None
    tods = pd.DataFrame({"local": local[codes], "utc": utc[codes]})
    # same grouping, so same order, as times_by_id
    ids = ids.reset_index(drop=True)
    irregularity = tods.groupby(ids, observed=True).nunique()
    midnights = (tods == 0).groupby(ids, observed=True).sum()
    # ties keep the column's timezone
    uses_utc = (irregularity["utc"] < irregularity["local"]) | (
        (irregularity["utc"] == irregularity["local"])
        & (midnights["utc"] > midnights["local"])
    )
    return uses_utc.to_numpy() if uses_utc.any() else None


def _align_start_to_utc(start) -> pd.Timestamp:
    utc_start = start.tz_convert("UTC")
    if utc_start == utc_start.normalize():
        return utc_start
    # the local date is the intended period, the UTC one can be the previous or next
    return start.tz_localize(None).tz_localize("UTC")


def _bound(bound, per_serie, agg, convert):
    if bound == "per_serie":
        return per_serie
    if bound == "global":
        return getattr(per_serie, agg)()
    return convert(bound)


def _snap(starts, ends, mins, step):
    """Move the bounds inside them onto each serie's grid, which goes through its first time."""
    starts = starts + (mins - starts) % step
    ends = ends - (ends - mins) % step
    if (starts > ends).any():
        raise ValueError(_EMPTY_SERIES_MSG)
    return starts, ends


def _ranges(starts, ends, step, index):
    sizes = (ends - starts) // step + 1
    # position of each value inside its serie
    within = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    return np.repeat(index, sizes), np.repeat(starts, sizes) + within * step, sizes


def _fixed_grid(times_by_id, start, end, step):
    """Absolute times, each serie keeps the phase of its first time."""
    tz = times_by_id["min"].dt.tz

    def to_ns(times):
        times = pd.DatetimeIndex(times)
        if tz is not None:
            times = times.tz_convert(None)
        return times.to_numpy().astype("datetime64[ns]").astype(np.int64)

    mins = to_ns(times_by_id["min"])
    maxs = to_ns(times_by_id["max"])
    starts, ends = _snap(
        _bound(start, mins, "min", lambda b: b.value),
        _bound(end, maxs, "max", lambda b: b.value),
        mins,
        step,
    )
    uids, times, _ = _ranges(starts, ends, step, times_by_id.index)
    times = pd.DatetimeIndex(times.astype("datetime64[ns]"))
    if tz is not None:
        times = times.tz_localize("UTC").tz_convert(tz)
    return uids, times


def _calendar_grid(times_by_id, all_times, ids, start, end, offset, unit, n):
    """Periods in wall time, labelled like pandas and at each serie's time of day."""
    tz = all_times.tz
    global_min, global_max = times_by_id["min"].min(), times_by_id["max"].max()
    grid = partial(
        _calendar_grid_in_tz,
        all_times=all_times,
        ids=ids,
        start=start,
        end=end,
        global_min=global_min,
        global_max=global_max,
        offset=offset,
        unit=unit,
        n=n,
    )
    uses_utc = None
    if tz is not None and str(tz) != "UTC":
        uses_utc = _uses_utc_grid(all_times, ids)
    if uses_utc is None:
        uids, times = grid(times_by_id, grid_tz=tz)
    elif uses_utc.all():
        uids, times = grid(times_by_id, grid_tz="UTC")
    else:
        local_uids, local_times = grid(times_by_id[~uses_utc], grid_tz=tz)
        utc_uids, utc_times = grid(times_by_id[uses_utc], grid_tz="UTC")
        # Index.append keeps a categorical dtype, np.concatenate wouldn't
        uids = local_uids.append(utc_uids)
        times = local_times.append(utc_times)
        # back to the order of the series, each one is in a single group
        order = np.argsort(times_by_id.index.get_indexer(uids), kind="stable")
        uids = uids.take(order)
        times = times[order]
    # a serie with another time of day can't go past the times in the data
    keep = np.ones(times.size, dtype=bool)
    if start == "global":
        keep &= times >= global_min
    if end == "global":
        keep &= times <= global_max
    return uids[keep], times[keep]


def _calendar_grid_in_tz(
    times_by_id,
    all_times,
    ids,
    grid_tz,
    start,
    end,
    global_min,
    global_max,
    offset,
    unit,
    n,
):
    """Grid of the series whose times of day follow grid_tz."""
    tz = all_times.tz
    mins = _to_wall_time(pd.DatetimeIndex(times_by_id["min"]), grid_tz)
    maxs = _to_wall_time(pd.DatetimeIndex(times_by_id["max"]), grid_tz)
    days = mins.floor("D")
    time_of_day = mins - days
    if grid_tz is not None and str(grid_tz) != "UTC":
        def gap_midnights(days):
            return days.tz_localize(
                grid_tz,
                ambiguous=np.ones(days.size, dtype=bool),
                nonexistent="shift_forward",
            ).tz_localize(None)

        # a first time on a nonexistent midnight was shifted forward to it,
        # the time of day is then the one of the first row on another day
        shifted = (mins == gap_midnights(days)) & (mins != days)
        if shifted.any():
            suspect = times_by_id.index[shifted]
            rows = pd.DataFrame(
                {"id": ids, "wall": _to_wall_time(all_times, grid_tz)}
            )
            rows = rows[rows["id"].isin(suspect)]
            row_days = pd.DatetimeIndex(rows["wall"]).floor("D")
            rows = rows[gap_midnights(row_days) == row_days]
            first = rows.groupby("id", observed=True)["wall"].min()
            first = first.reindex(suspect)
            tod = (first - first.dt.floor("D")).fillna(pd.Timedelta(0))
            time_of_day = time_of_day.to_numpy().copy()
            time_of_day[shifted] = tod.to_numpy()
            time_of_day = pd.TimedeltaIndex(time_of_day)
    explicit_utc_start = grid_tz == "UTC" and isinstance(start, pd.Timestamp)
    grid_start = _align_start_to_utc(start) if explicit_utc_start else start

    def period(times):
        return np.asarray(times, dtype="datetime64[ns]").astype(f"datetime64[{unit}]")

    def bound_period(bound):
        # a bound selects the period it falls in
        return period(_to_wall_time(bound, grid_tz).to_datetime64())

    mins_period = period(mins)
    step = np.timedelta64(n, unit)
    # global bounds are the extremes of all the series, not only of these
    if start == "global":
        starts = bound_period(global_min)
    else:
        starts = _bound(grid_start, mins_period, "min", bound_period)
    if end == "global":
        ends = bound_period(global_max)
    else:
        ends = _bound(end, period(maxs), "max", bound_period)
    starts, ends = _snap(starts, ends, mins_period, step)
    uids, periods, sizes = _ranges(starts, ends, step, times_by_id.index)
    time_of_day = np.repeat(time_of_day.to_numpy().astype("timedelta64[ns]"), sizes)
    if isinstance(offset.base, pd.offsets.BusinessDay):
        bdays = np.is_busday(periods)
        uids = uids[bdays]
        periods = periods[bdays]
        time_of_day = time_of_day[bdays]
        times = pd.DatetimeIndex(periods.astype("datetime64[ns]")) + time_of_day
    else:
        # periods start on their first day, rolling forward gives pandas' label (e.g. month end)
        # label each period once, from the first to the last, rows look theirs up
        first = starts.min()
        all_periods = np.arange(first, ends.max() + 1).astype("datetime64[ns]")
        labels = (pd.DatetimeIndex(all_periods) + offset.base * 0).asi8
        positions = (periods - first).astype(np.int64)
        times = pd.DatetimeIndex(labels[positions] + time_of_day.view(np.int64))
    if tz is not None:
        # localizing is slow with DST and the series share most of their times
        localize_unique = grid_tz is tz and str(tz) != "UTC"
        if localize_unique:
            codes, times = pd.factorize(times)
        times = times.tz_localize(
            grid_tz,
            ambiguous=np.ones(times.size, dtype=bool),
            nonexistent="shift_forward",
        ).tz_convert(tz)
        if localize_unique:
            times = times.take(codes)
        if explicit_utc_start:
            keep = times >= start
            uids = uids[keep]
            times = times[keep]
            if pd.unique(uids).size < times_by_id.shape[0]:
                raise ValueError(_EMPTY_SERIES_MSG)
    return uids, times


def _validate_bound_pl(
    bound: Union[str, int, date, datetime],
    name: str,
    times: pl_Series,
) -> None:
    if isinstance(bound, str) and bound in ("per_serie", "global"):
        return
    if times.dtype.is_temporal():
        expected = "a string, date or datetime"
        valid = isinstance(bound, (str, date))
    else:
        expected = "an integer"
        valid = isinstance(bound, (int, np.integer))
    if not valid:
        raise ValueError(
            f"Time column has type {times.dtype} but `{name}` is {bound!r}. "
            f"When using polars dataframes `{name}` must be 'per_serie', 'global' "
            f"or {expected}."
        )


def _determine_bound_pl(
    bound: Union[str, int, date, datetime],
    times_by_id: pl_DataFrame,
    agg: str,
) -> pl_Series:
    target_dtype = times_by_id[agg].dtype
    if bound == "per_serie":
        out = times_by_id[agg]
    else:
        if bound == "global":
            val = getattr(times_by_id[agg], agg)()
            val_s = pl_Series([val], dtype=target_dtype)
        else:
            val_s = pl_Series([bound])
            if isinstance(bound, str):
                val_s = val_s.str.to_datetime()
            target_tz = getattr(target_dtype, "time_zone", None)
            bound_tz = getattr(val_s.dtype, "time_zone", None)
            if bound_tz is not None and target_tz is None:
                raise ValueError(
                    f"Bound {bound!r} is timezone-aware but the time column "
                    f"has type {target_dtype}, which has no timezone."
                )
            if target_tz is not None and bound_tz is None:
                # naive bounds are wall times in the column's timezone
                if val_s.dtype == pl.Date:
                    val_s = val_s.cast(pl.Datetime(target_dtype.time_unit))
                val_s = val_s.dt.replace_time_zone(target_tz)
            val_s = val_s.cast(target_dtype)
        out = repeat(val_s, times_by_id.shape[0])
    return out


def id_time_grid(
    df: DFType,
    freq: Union[str, int],
    start: Union[str, int, date, datetime] = "per_serie",
    end: Union[str, int, date, datetime] = "global",
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DFType:
    """Generate all expected combiations of ids and times.

    Args:
        df (pandas or polars DataFrame): Input data
        freq (str or int): Series' frequency
        start (str, int, date or datetime, optional): Initial timestamp for the series.
            * 'per_serie' uses each serie's first timestamp
            * 'global' uses the first timestamp seen in the data
            * Can also be a specific timestamp or integer, e.g. '2000-01-01', 2000 or datetime(2000, 1, 1)
              Timezone-naive timestamps are taken as wall times in the time column's timezone.
            Defaults to "per_serie".
        end (str, int, date or datetime, optional): Initial timestamp for the series.
            * 'per_serie' uses each serie's last timestamp
            * 'global' uses the last timestamp seen in the data
            * Can also be a specific timestamp or integer, e.g. '2000-01-01', 2000 or datetime(2000, 1, 1)
              Timezone-naive timestamps are taken as wall times in the time column's timezone.
            Defaults to "global".
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.

    Returns:
        pandas or polars DataFrame: Dataframe with expected ids and times.
    """
    if isinstance(df, pl_DataFrame):
        _validate_bound_pl(start, "start", df[time_col])
        _validate_bound_pl(end, "end", df[time_col])
        times_by_id = (
            group_by(df, id_col)
            .agg(
                pl.col(time_col).min().alias("min"),
                pl.col(time_col).max().alias("max"),
            )
            .sort(id_col)
        )
        starts = _determine_bound_pl(start, times_by_id, "min")
        ends = _determine_bound_pl(end, times_by_id, "max")
        grid = pl_DataFrame({id_col: times_by_id[id_col]})
        if _is_int_dtype(starts):
            grid = grid.with_columns(
                pl.int_ranges(starts, ends + freq, step=freq, eager=True).alias(
                    time_col
                )
            )
        else:
            if starts.dtype == pl.Date:
                ranges_fn = pl.date_ranges
            else:
                ranges_fn = partial(
                    pl.datetime_ranges,
                    time_unit=df.schema[time_col].time_unit,
                )
            grid = grid.with_columns(
                ranges_fn(
                    starts,
                    ends,
                    interval=freq,
                    eager=True,
                ).alias(time_col)
            )
        return grid.explode(time_col)
    times_by_id = df.groupby(id_col, observed=True)[time_col].agg(["min", "max"])
    if not isinstance(freq, str):
        # smaller integer types could overflow
        mins = times_by_id["min"].to_numpy().astype(np.int64)
        maxs = times_by_id["max"].to_numpy().astype(np.int64)
        starts, ends = _snap(
            _bound(start, mins, "min", int),
            _bound(end, maxs, "max", int),
            mins,
            freq,
        )
        uids, times, _ = _ranges(starts, ends, freq, times_by_id.index)
    else:
        validate_freq(df[time_col], freq=freq)
        all_times = pd.DatetimeIndex(df[time_col])
        start = _parse_bound(start, all_times.tz)
        end = _parse_bound(end, all_times.tz)
        offset = pd.tseries.frequencies.to_offset(freq)
        unit, n = _offset_unit(offset)
        if unit in _FIXED_UNITS:
            uids, times = _fixed_grid(
                times_by_id, start, end, pd.Timedelta(offset).value
            )
        else:
            uids, times = _calendar_grid(
                times_by_id, all_times, df[id_col], start, end, offset, unit, n
            )
    return pd.DataFrame(
        {
            id_col: uids,
            time_col: times,
        }
    )


def fill_gaps(
    df: DFType,
    freq: Union[str, int],
    start: Union[str, int, date, datetime] = "per_serie",
    end: Union[str, int, date, datetime] = "global",
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DFType:
    """Enforce start and end datetimes for dataframe.

    Args:
        df (pandas or polars DataFrame): Input data
        freq (str or int): Series' frequency
        start (str, int, date or datetime, optional): Initial timestamp for the series.
            * 'per_serie' uses each serie's first timestamp
            * 'global' uses the first timestamp seen in the data
            * Can also be a specific timestamp or integer, e.g. '2000-01-01', 2000 or datetime(2000, 1, 1)
              Timezone-naive timestamps are taken as wall times in the time column's timezone.
            Defaults to "per_serie".
        end (str, int, date or datetime, optional): Initial timestamp for the series.
            * 'per_serie' uses each serie's last timestamp
            * 'global' uses the last timestamp seen in the data
            * Can also be a specific timestamp or integer, e.g. '2000-01-01', 2000 or datetime(2000, 1, 1)
              Timezone-naive timestamps are taken as wall times in the time column's timezone.
            Defaults to "global".
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.

    Returns:
        pandas or polars DataFrame: Dataframe with gaps filled.
    """
    validate_format(df, id_col=id_col, time_col=time_col, target_col=None)
    validate_freq(df[time_col], freq=freq)

    grid = id_time_grid(
        df=df,
        freq=freq,
        start=start,
        end=end,
        id_col=id_col,
        time_col=time_col,
    )
    if isinstance(df, pl_DataFrame):
        return grid.join(df, on=[id_col, time_col], how="left")
    idx = pd.MultiIndex.from_frame(grid)
    res = df.set_index([id_col, time_col]).reindex(idx).reset_index()
    extra_cols = df.columns.drop([id_col, time_col]).tolist()
    if extra_cols:
        check_col = extra_cols[0]
        if res[check_col].count() < df[check_col].count():
            warnings.warn(
                "Some values were lost during filling, "
                "please make sure that all your times meet the specified frequency.\n"
                "For example if you have 'W-TUE' as your frequency, "
                "make sure that all your times are actually Tuesdays."
            )
    return res
