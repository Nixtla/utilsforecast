"""Utilities for processing data before training/analysis"""

__all__ = ["id_time_grid", "fill_gaps"]


import warnings
from datetime import date, datetime, timedelta, timezone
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


def _get_grid_tz(times: pd.DatetimeIndex, freq: str):
    """Timezone where the times align with the frequency, 'UTC' if they don't in their own."""
    if str(times.tz) == "UTC":
        return times.tz
    if freq not in ("D", "W", "M", "Y", "h"):
        # sub-daily steps are absolute, a fixed offset isn't affected by DST
        return timezone(times[0].utcoffset())

    if freq == "h":
        unit = "h"
        # converting is slow with DST and the series share most of their times
        unique = times.unique()
        offsets = unique.tz_localize(None) - unique.tz_convert(None)
        # only the offset within the hour changes the hourly grid
        phases, idxs = np.unique(offsets % timedelta(hours=1), return_index=True)
        candidates: list = [timezone(o) for o in offsets[idxs]]
        if phases[0]:
            candidates.append("UTC")
        if len(candidates) == 1:
            return candidates[0]
    else:
        unit = "D"
        candidates = [times.tz, "UTC"]

    counts = times.value_counts(sort=False)

    def n_aligned(tz):
        wall_times = _to_wall_time(counts.index, tz)
        return counts.to_numpy()[wall_times == wall_times.floor(unit)].sum()

    # max keeps the first candidate on ties
    return max(candidates, key=n_aligned)


def _align_start_to_utc(start, freq, delta, first_time) -> pd.Timestamp:
    utc_start = start.tz_convert("UTC")
    if freq == "h":
        # the times aren't aligned in their timezone, follow the data's phase
        step = pd.Timedelta(delta)
        first_time = first_time.tz_convert("UTC").floor("h")
        return first_time - (first_time - utc_start) // step * step
    if utc_start == utc_start.normalize():
        return utc_start
    # the local date is the intended period, the UTC one can be the previous or next
    return start.tz_localize(None).tz_localize("UTC")


def _determine_bound(
    bound, freq, times_by_id, agg, grid_tz, truncate=True
) -> np.ndarray:
    times = times_by_id[agg]
    if isinstance(freq, str):
        times = _to_wall_time(pd.DatetimeIndex(times), grid_tz)
    times = times.to_numpy()
    if times.dtype.kind in "iu":
        # the exclusive end could overflow smaller types
        times = times.astype(np.int64)
    if bound == "per_serie":
        out = times
    else:
        if bound == "global":
            val = getattr(times, agg)()
        elif isinstance(bound, pd.Timestamp):
            val = _to_wall_time(bound, grid_tz).to_datetime64()
        else:
            val = bound
        out = np.full(times.size, val)
    if isinstance(freq, str) and truncate:
        out = out.astype(f"datetime64[{freq}]")
    return out


def _fixed_phase(raw: np.ndarray, freq: str, grid_tz) -> np.ndarray:
    """Within-unit offset of each timestamp, ignoring a DST gap.

    Truncating to the unit drops a real time of day (09:00, :30). It also
    drops a midnight that does not exist and was shifted forward; localizing
    the truncated value reproduces that shift, so it is not a phase.
    """
    raw = np.asarray(raw, dtype="datetime64[ns]")
    unit = raw.astype(f"datetime64[{freq}]").astype("datetime64[ns]")
    phase = raw - unit
    if grid_tz is None or not np.any(phase != np.timedelta64(0, "ns")):
        return phase
    localized = (
        pd.DatetimeIndex(unit)
        .tz_localize(grid_tz, ambiguous=True, nonexistent="shift_forward")
        .tz_localize(None)
    )
    phase = phase.copy()
    phase[np.asarray(localized) == raw] = np.timedelta64(0, "ns")
    return phase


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
    grid_tz = None
    if isinstance(freq, str):
        validate_freq(df[time_col], freq=freq)
        all_times = pd.DatetimeIndex(df[time_col])
        tz = all_times.tz
        start = _parse_bound(start, tz)
        end = _parse_bound(end, tz)
        offset = pd.tseries.frequencies.to_offset(freq)
        n = offset.n
        if isinstance(offset.base, pd.offsets.Minute):
            # minutes are represented as 'm' in numpy
            freq = "m"
        elif isinstance(offset.base, pd.offsets.BusinessDay):
            if n != 1:
                raise NotImplementedError("Multiple of a business day")
            freq = "D"
        elif isinstance(offset.base, pd.offsets.Day):
            freq = "D"
        elif isinstance(offset.base, pd.offsets.Hour):
            # hours are represented as 'h' in numpy
            freq = "h"
        elif isinstance(offset.base, (pd.offsets.QuarterBegin, pd.offsets.QuarterEnd)):
            n *= 3
            freq = "M"
        elif isinstance(offset.base, (pd.offsets.YearBegin, pd.offsets.YearEnd)):
            freq = "Y"
        elif isinstance(offset.base, pd.offsets.Second):
            freq = "s"
        elif isinstance(offset.base, pd.offsets.Milli):
            freq = "ms"
        elif isinstance(offset.base, pd.offsets.Micro):
            freq = "us"
        elif isinstance(offset.base, pd.offsets.Nano):
            freq = "ns"
        elif isinstance(offset.base, (pd.offsets.MonthBegin, pd.offsets.MonthEnd)):
            freq = "M"
        elif isinstance(offset.base, pd.offsets.Week):
            freq = "W"
        if n > 1:
            freq = freq.replace(str(n), "")
        try:
            pd.Timedelta(offset)
        except ValueError:
            # irregular freq, try using first letter of abbreviation
            # such as MS = 'Month Start' -> 'M', YS = 'Year Start' -> 'Y'
            freq = freq[0]
        delta: Union[np.timedelta64, int] = np.timedelta64(n, freq)
        if tz is not None:
            grid_tz = _get_grid_tz(all_times, freq)
    else:
        delta = freq
    times_by_id = df.groupby(id_col, observed=True)[time_col].agg(["min", "max"])
    explicit_utc_start = grid_tz == "UTC" and isinstance(start, pd.Timestamp)
    grid_start = (
        _align_start_to_utc(start, freq, delta, times_by_id["min"].min())
        if explicit_utc_start
        else start
    )
    starts = _determine_bound(grid_start, freq, times_by_id, "min", grid_tz)
    ends = _determine_bound(end, freq, times_by_id, "max", grid_tz)
    if (starts > ends).any():
        raise ValueError(_EMPTY_SERIES_MSG)
    ranges = [np.arange(start, end, delta) for start, end in zip(starts, ends + 1)]
    times = np.hstack(ranges)
    uids = np.repeat(times_by_id.index, [r.size for r in ranges])
    if isinstance(freq, str):
        if isinstance(offset.base, pd.offsets.BusinessDay):
            # data was generated daily, we need to keep only business days
            bdays = np.is_busday(times)
            uids = uids[bdays]
            times = times[bdays]
        times = pd.Index(times.astype("datetime64[ns]", copy=False))
        if isinstance(offset.base, (pd.offsets.Tick, pd.offsets.Day)):
            # fixed-length freqs: the grid was built truncated to the unit.
            # Put back each serie's own phase (09:00, :30). An explicit bound
            # only selects the period; it does not replace that phase.
            # Anchored offsets keep the DST/resample shift below.
            raw_starts = _determine_bound(
                "per_serie", freq, times_by_id, "min", grid_tz, truncate=False
            )
            # phase comes from each serie, not from the end bound: a global end
            # is one timestamp and must not be applied to every serie
            own_ends = _determine_bound(
                "per_serie", freq, times_by_id, "max", grid_tz, truncate=False
            )
            phase_at_start = _fixed_phase(raw_starts, freq, grid_tz)
            phase_at_end = _fixed_phase(own_ends, freq, grid_tz)
            # the start can fall on a DST gap; the serie's own end still carries it
            zero = np.timedelta64(0, "ns")
            phases = np.where(phase_at_start != zero, phase_at_start, phase_at_end)
            raw_ends = _determine_bound(
                end, freq, times_by_id, "max", grid_tz, truncate=False
            ).astype("datetime64[ns]")
            sizes = np.fromiter((r.size for r in ranges), dtype=np.int64)
            times = times + np.repeat(phases, sizes)
            keep = np.asarray(times) <= np.repeat(raw_ends, sizes)
            uids = uids[keep]
            times = times[keep]
        else:
            # match the times produced by resample on DST transitions at midnight
            first_time = _to_wall_time(all_times[0], grid_tz)
            truncated = pd.Timestamp(
                first_time.to_datetime64().astype(f"datetime64[{freq}]")
            )
            truncated = truncated.tz_localize(
                grid_tz, ambiguous=True, nonexistent="shift_forward"
            )
            if first_time != truncated.tz_localize(None):
                times += offset.base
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
