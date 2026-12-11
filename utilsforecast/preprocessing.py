"""Utilities for processing data before training/analysis"""

__all__ = ["id_time_grid", "fill_gaps"]


import re
import warnings
from datetime import date, datetime, timedelta, timezone
from typing import Optional, Union

import numpy as np
import pandas as pd

from .compat import DFType, pl, pl_DataFrame, pl_Series
from .processing import group_by, repeat
from .validation import _is_int_dtype, validate_format, validate_freq

_EMPTY_SERIES_MSG = "Some series don't have any times between their start and end."
_LOST_VALUES_MSG = (
    "Some values were lost during filling, "
    "please make sure that all your times meet the specified frequency.\n"
    "For example if you have 'W-TUE' as your frequency, "
    "make sure that all your times are actually Tuesdays."
)
_PL_FREQ_TOKEN_RE = re.compile(r"(\d+)(ns|us|ms|mo|[smhdwqy])")
_PL_FIXED_NS = {
    "ns": 1,
    "us": 1_000,
    "ms": 1_000_000,
    "s": 1_000_000_000,
    "m": 60 * 1_000_000_000,
    "h": 3_600 * 1_000_000_000,
}
_PL_TIME_UNIT_NS = {"ns": 1, "us": 1_000, "ms": 1_000_000}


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


def _determine_bound(bound, freq, times_by_id, agg, grid_tz) -> np.ndarray:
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
    if isinstance(freq, str):
        out = out.astype(f"datetime64[{freq}]")
    return out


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


def _parse_pl_freq(freq: str) -> Optional[tuple[str, int]]:
    """Classify a Polars duration string into a uniform step kind and size."""
    tokens = _PL_FREQ_TOKEN_RE.findall(freq)
    if not tokens or "".join(f"{n}{u}" for n, u in tokens) != freq:
        return None
    units = {u for _, u in tokens}
    if units <= _PL_FIXED_NS.keys():
        step_ns = sum(int(n) * _PL_FIXED_NS[u] for n, u in tokens)
        return ("fixed", step_ns) if step_ns > 0 else None
    if units <= {"d", "w"}:
        step_days = sum(int(n) * (7 if u == "w" else 1) for n, u in tokens)
        return ("day", step_days) if step_days > 0 else None
    if units == {"y"}:
        step_years = sum(int(n) for n, _ in tokens)
        return ("year", step_years) if step_years > 0 else None
    if units <= {"mo", "q", "y"}:
        mult = {"mo": 1, "q": 3, "y": 12}
        step_months = sum(int(n) * mult[u] for n, u in tokens)
        return ("month", step_months) if step_months > 0 else None
    return None


def _snap_pl(
    starts: pl_Series,
    ends: pl_Series,
    mins: pl_Series,
    step: int,
) -> tuple[pl_Series, pl_Series]:
    """Move bounds inward onto each serie's grid passing through its first time."""
    starts = starts + (mins - starts) % step
    ends = ends - (ends - mins) % step
    if (starts > ends).any():
        raise ValueError(_EMPTY_SERIES_MSG)
    return starts, ends


def _pl_temporal_ranges(
    starts: pl_Series,
    ends: pl_Series,
    freq: str,
    dtype: object,
) -> pl_Series:
    if dtype == pl.Date:
        return pl.date_ranges(starts, ends, interval=freq, eager=True)
    return pl.datetime_ranges(
        starts,
        ends,
        interval=freq,
        time_unit=getattr(dtype, "time_unit"),
        eager=True,
    )


def _id_time_grid_pl(
    df: pl_DataFrame,
    freq: Union[str, int],
    start: Union[str, int, date, datetime],
    end: Union[str, int, date, datetime],
    id_col: str,
    time_col: str,
) -> pl_DataFrame:
    validate_freq(df[time_col], freq=freq)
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
    mins = times_by_id["min"]
    grid = pl_DataFrame({id_col: times_by_id[id_col]})

    if _is_int_dtype(starts):
        assert isinstance(freq, (int, np.integer))
        step = int(freq)
        orig_dtype = starts.dtype
        starts_i, ends_i = _snap_pl(
            starts.cast(pl.Int64),
            ends.cast(pl.Int64),
            mins.cast(pl.Int64),
            step,
        )
        return grid.with_columns(
            pl.int_ranges(starts_i, ends_i + 1, step=step, eager=True)
            .cast(pl.List(orig_dtype))
            .alias(time_col)
        ).explode(time_col)

    assert isinstance(freq, str)
    parsed = _parse_pl_freq(freq)
    target_dtype = df.schema[time_col]
    if (
        parsed is not None
        and parsed[0] == "fixed"
        and isinstance(target_dtype, pl.Datetime)
    ):
        _, step_ns = parsed
        time_unit = target_dtype.time_unit
        unit_ns = _PL_TIME_UNIT_NS[time_unit]
        if step_ns % unit_ns == 0:
            starts_i, ends_i = _snap_pl(
                starts.to_physical(),
                ends.to_physical(),
                mins.to_physical(),
                step_ns // unit_ns,
            )
            snapped_starts = starts_i.cast(target_dtype)
            snapped_ends = ends_i.cast(target_dtype)
        else:
            ns_dtype = pl.Datetime("ns", target_dtype.time_zone)
            starts_i, ends_i = _snap_pl(
                starts.cast(ns_dtype).to_physical(),
                ends.cast(ns_dtype).to_physical(),
                mins.cast(ns_dtype).to_physical(),
                step_ns,
            )
            snapped_starts = starts_i.cast(ns_dtype).cast(target_dtype)
            snapped_ends = ends_i.cast(ns_dtype).cast(target_dtype)
        return grid.with_columns(
            pl.datetime_ranges(
                snapped_starts,
                snapped_ends,
                interval=freq,
                time_unit=time_unit,
                eager=True,
            ).alias(time_col)
        ).explode(time_col)

    if parsed is not None and parsed[0] in ("day", "month", "year"):
        kind, step = parsed
        if kind == "day":
            min_p = mins.dt.date().cast(pl.Int64)
            start_p = starts.dt.date().cast(pl.Int64)
            end_p = ends.dt.date().cast(pl.Int64)
            start_p, end_p = _snap_pl(start_p, end_p, min_p, step)
            bounds_df = pl_DataFrame(
                {
                    "min": mins,
                    "start_delta": start_p - min_p,
                    "end_delta": end_p - min_p,
                }
            ).select(
                pl.col("min")
                .dt.offset_by(pl.format("{}d", pl.col("start_delta")))
                .alias("start"),
                pl.col("min")
                .dt.offset_by(pl.format("{}d", pl.col("end_delta")))
                .alias("end"),
            )
            grid = grid.with_columns(
                _pl_temporal_ranges(
                    bounds_df["start"], bounds_df["end"], freq, target_dtype
                ).alias(time_col)
            ).explode(time_col)
        else:
            if kind == "year":
                unit_str = "y"
                min_p = mins.dt.year().cast(pl.Int64)
                start_p = starts.dt.year().cast(pl.Int64)
                end_p = ends.dt.year().cast(pl.Int64)
            else:
                unit_str = "mo"
                min_p = (
                    mins.dt.year().cast(pl.Int64) * 12
                    + mins.dt.month().cast(pl.Int64)
                    - 1
                )
                start_p = (
                    starts.dt.year().cast(pl.Int64) * 12
                    + starts.dt.month().cast(pl.Int64)
                    - 1
                )
                end_p = (
                    ends.dt.year().cast(pl.Int64) * 12
                    + ends.dt.month().cast(pl.Int64)
                    - 1
                )
            start_p, end_p = _snap_pl(start_p, end_p, min_p, step)
            min_col = f"_{id_col}_min"
            offset_col = f"_{id_col}_offset"
            grid = (
                pl_DataFrame(
                    {
                        id_col: times_by_id[id_col],
                        min_col: mins,
                        offset_col: pl.int_ranges(
                            start_p - min_p,
                            end_p - min_p + 1,
                            step=step,
                            eager=True,
                        ),
                    }
                )
                .explode(offset_col)
                .select(
                    pl.col(id_col),
                    pl.col(min_col)
                    .dt.offset_by(pl.format(f"{{}}{unit_str}", pl.col(offset_col)))
                    .alias(time_col),
                )
            )
        if end == "global" and times_by_id.height > 0:
            # a serie with a later time of day can't go past the last time in the data
            global_max = times_by_id["max"].max()
            grid = grid.filter(pl.col(time_col) <= global_max)
            if grid[id_col].n_unique() < times_by_id.height:
                raise ValueError(_EMPTY_SERIES_MSG)
        return grid

    if (starts > ends).any():
        raise ValueError(_EMPTY_SERIES_MSG)
    return grid.with_columns(
        _pl_temporal_ranges(starts, ends, freq, target_dtype).alias(time_col)
    ).explode(time_col)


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
        return _id_time_grid_pl(
            df=df,
            freq=freq,
            start=start,
            end=end,
            id_col=id_col,
            time_col=time_col,
        )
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
        res = grid.join(df, on=[id_col, time_col], how="left")
        extra_cols = [c for c in df.columns if c not in (id_col, time_col)]
        if extra_cols:
            check_col = extra_cols[0]
            if res[check_col].count() < df[check_col].count():
                warnings.warn(_LOST_VALUES_MSG)
        return res
    idx = pd.MultiIndex.from_frame(grid)
    res = df.set_index([id_col, time_col]).reindex(idx).reset_index()
    extra_cols = df.columns.drop([id_col, time_col]).tolist()
    if extra_cols:
        check_col = extra_cols[0]
        if res[check_col].count() < df[check_col].count():
            warnings.warn(_LOST_VALUES_MSG)
    return res
