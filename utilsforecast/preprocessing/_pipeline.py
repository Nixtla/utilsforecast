"""Shared pipeline of `fill_gaps` and `id_time_grid`: validate, bounds, grid, checks (private)."""

import warnings

import narwhals as nw
import numpy as np
import pandas as pd

from ..compat import pl, pl_DataFrame, pl_Series
from ..validation import validate_format, validate_freq
from ._axes import first_off_anchor, group_max, group_min, make_axis
from ._bounds import check_int_bounds, resolve_bound
from ._build import expand, k_range, place
from ._frames import grid_frame, series_codes, time_to_i8
from ._freq import DAY_NANOS, check_step_fits_unit, parse_freq


class AnchorWarning(UserWarning):
    """A series' first time is off the anchor of the frequency."""


class DroppedRowsWarning(UserWarning):
    """Input rows were dropped because they are off the grid or outside start/end."""


_EMPTY_SERIES_MSG = "Some series don't have any times between their start and end"
_DUPLICATES_MSG = "Series contain duplicate timestamps. Each (`{id_col}`, `{time_col}`) pair must be unique."


def build_grid(df, freq, start, end, id_col: str, time_col: str):
    """Validate the input and build the grid.

    Returns the input frame, the grid frame (None if the input is empty), the
    input row of each grid row (-1 for a new one) and the input rows off the grid.
    """
    validate_format(df, id_col=id_col, time_col=time_col, target_col=None)
    if isinstance(freq, (bool, np.bool_, float, np.floating)):
        raise ValueError(f"freq must be a string or a positive integer, got {freq!r}.")
    times = df[time_col]
    # numpy integers count as Python ints; the shared check only knows those
    validate_freq(times, freq=int(freq) if isinstance(freq, np.integer) else freq)
    step = parse_freq(freq, "polars" if isinstance(df, pl_DataFrame) else "pandas")
    values, unit, tz = time_to_i8(times)
    if step.naive_only and tz is not None:
        raise NotImplementedError(
            f"freq {freq!r} mixes days with smaller units, which isn't supported on a column with a time zone."
        )
    if unit is not None:
        check_step_fits_unit(step, unit)
        is_date = isinstance(times, pl_Series) and times.dtype == pl.Date
        if is_date and step.kind == "fixed" and step.n % DAY_NANOS:
            raise ValueError(
                f"freq {freq!r} isn't a whole number of days but the time column has type Date."
            )
    frame = nw.from_native(df, eager_only=True)
    if len(frame) == 0:
        return frame, None, None, None

    uids, codes = series_codes(df, id_col)
    first = group_min(codes, values, len(uids))
    last = (
        group_max(codes, values, len(uids))
        if end == "per_serie"
        else np.array([values.max()])
    )
    starts = resolve_bound(start, "start", first, unit=unit, tz=tz)
    ends = resolve_bound(
        end, "end", np.broadcast_to(last, first.shape), unit=unit, tz=tz
    )
    if unit is None:
        check_int_bounds(times, start, end, starts, ends)
    axis = make_axis(codes, values, first, step, unit=unit, tz=tz)
    k_lo, k_hi = k_range(axis, starts, ends)
    grid_codes, grid_times, counts = expand(axis, k_lo, k_hi)
    if step.kind == "bhour" and tz is not None:
        # a skipped wall hour shifts forward onto the next slot (pandas raises too)
        same = np.flatnonzero(
            (grid_times[1:] == grid_times[:-1]) & (grid_codes[1:] == grid_codes[:-1])
        )
        if same.size:
            i = int(same[0])
            at = pd.Timestamp(grid_times[i], unit=unit, tz="UTC").tz_convert(tz)
            raise ValueError(
                f"Series {uids.item(int(grid_codes[i]))!r}: the business-hour window "
                f"contains a time the clock skips at a DST change ({at})."
            )
    src, lost, dup = place(axis, codes, values, k_lo, counts, grid_times)
    if dup:
        raise ValueError(_DUPLICATES_MSG.format(id_col=id_col, time_col=time_col))
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        names = [uids.item(int(i)) for i in empty[:10]]
        raise ValueError(
            f"{_EMPTY_SERIES_MSG}: {names}. Check that their times match freq {freq!r}."
        )
    off = first_off_anchor(
        grid_times[np.cumsum(counts) - counts], step, unit=unit, tz=tz
    )
    if off is not None:
        warnings.warn(
            f"Some series don't start on the anchor of freq {freq!r}, "
            f"e.g. {id_col}={uids.item(off)!r}. Their grid follows their own dates. "
            "To silence this warning use "
            "warnings.filterwarnings('ignore', category=AnchorWarning) "
            "(imported from utilsforecast.preprocessing).",
            AnchorWarning,
            stacklevel=3,
        )
    grid = grid_frame(uids, grid_codes, grid_times, times, id_col, time_col)
    outside = (values[lost] < starts[codes[lost]]) | (values[lost] > ends[codes[lost]])
    return frame, grid, src, (lost[outside], lost[~outside])
