"""Shared pipeline of `fill_gaps` and `id_time_grid`: validate, bounds, grid, checks (private)."""

import warnings

import narwhals as nw
import numpy as np
import pandas as pd

from ..compat import pl, pl_DataFrame, pl_Series
from ..validation import validate_format, validate_freq
from ._axes import first_off_anchor, first_skipped, group_max, group_min, make_axis
from ._bounds import check_int_bounds, resolve_bound
from ._build import expand, k_range, place
from ._frames import grid_frame, series_codes, time_to_i8
from ._freq import DAY_NANOS, check_step_fits_unit, parse_freq


class GridInferenceWarning(UserWarning):
    """`fill_gaps` or `id_time_grid` chose part of a serie's grid from its rows.

    Parent of `AnchorWarning`, `MixedPhaseWarning` and `ClockWarning`: filter on
    it to silence all three at once. Clean data emits none of them.
    """


class AnchorWarning(GridInferenceWarning):
    """A serie's first grid time is off the anchor of a pandas `freq`.

    For example, `freq='W-SUN'` with rows on Mondays, or `freq='MS'` with rows on
    month ends. The grid follows the serie's own dates; no rows are dropped.
    """


class MixedPhaseWarning(GridInferenceWarning):
    """A serie's rows disagree on where its grid sits, so it follows most of them.

    For example, daily rows at 00:00 plus one at 12:00. The grid takes the most
    common time of day, day of month or position within the step, and the
    rows off it are dropped and reported by a `DroppedRowsWarning`.
    """


class ClockWarning(GridInferenceWarning):
    """A serie on a tz-aware column steps on the UTC clock, not the local one.

    This happens when its rows share a UTC time of day but not a local one, e.g.
    data stored at 00:00 UTC in a zone with DST.
    """


class DroppedRowsWarning(UserWarning):
    """Input rows were dropped because they are off the grid or outside `start`/`end`.

    The message gives how many rows were dropped for each reason and an example.
    """


_SILENCE = (
    "To silence this warning use "
    "warnings.filterwarnings('ignore', category={}) "
    "(imported from utilsforecast.preprocessing)."
)
_EMPTY_SERIES_MSG = "Some series don't have any times between their start and end"


def plain(value):
    """A numpy scalar as a Python one, so messages show `1`, not `np.int64(1)`."""
    return value.item() if isinstance(value, np.generic) else value


_DUPLICATES_MSG = "Series contain duplicate timestamps. Each (`{id_col}`, `{time_col}`) pair must be unique."


def _warn_inferences(
    freq, id_col, uids, codes, inside, firsts, step, axis, choices, *, unit, tz
):
    """Warn about the parts of each serie's grid chosen from its rows.

    Only rows `inside` their serie's start/end count against a choice.
    """
    off = first_off_anchor(firsts, step, axis, unit=unit, tz=tz)
    if off is not None:
        warnings.warn(
            f"Some series don't start on the anchor of freq {freq!r}, "
            f"e.g. {id_col}={plain(uids.item(off))!r}. Their grid follows their own dates. "
            + _SILENCE.format("AnchorWarning"),
            AnchorWarning,
            stacklevel=4,
        )
    bads = [np.bincount(codes[ch.off & inside], minlength=len(uids)) for ch in choices]
    mixed = np.zeros(len(uids), dtype=bool)
    for bad in bads:
        mixed |= bad > 0
    if mixed.any():
        c = int(np.flatnonzero(mixed)[0])
        n = int(np.count_nonzero((codes == c) & inside))
        if unit is None:
            through = firsts[c]
        else:
            through = pd.Timestamp(firsts[c], unit=unit, tz="UTC" if tz else None)
            through = through.tz_convert(tz) if tz else through
        parts = [
            f"{ch.decision} (chose {ch.show(c) if ch.show else f'the grid through {through}'}; "
            f"{bad[c]} of {n} rows disagree)"
            for ch, bad in zip(choices, bads)
            if bad[c]
        ]
        warnings.warn(
            f"The rows of {mixed.sum()} series disagree on where their grid sits, "
            f"e.g. {id_col}={plain(uids.item(c))!r}: {', '.join(parts)}. Each serie's grid "
            "follows most of its rows. " + _SILENCE.format("MixedPhaseWarning"),
            MixedPhaseWarning,
            stacklevel=4,
        )
    use_utc = getattr(axis, "use_utc", None)  # only on a timezone-aware column
    if use_utc is not None and use_utc.any():
        warnings.warn(
            f"The grid of {use_utc.sum()} series follows the UTC clock, not the local "
            f"one ({tz}), "
            f"e.g. {id_col}={plain(uids.item(int(np.flatnonzero(use_utc)[0])))!r}: their "
            "rows share a UTC time of day but not a local one. "
            + _SILENCE.format("ClockWarning"),
            ClockWarning,
            stacklevel=4,
        )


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
    axis, choices = make_axis(codes, values, first, step, unit=unit, tz=tz)
    k_lo, k_hi = k_range(axis, starts, ends)
    grid_codes, grid_k, grid_times, counts = expand(axis, k_lo, k_hi)
    skipped = first_skipped(axis, grid_codes, grid_k, grid_times)
    if skipped is not None:
        at = pd.Timestamp(grid_times[skipped], unit=unit, tz="UTC").tz_convert(tz)
        raise ValueError(
            f"Series {plain(uids.item(int(grid_codes[skipped])))!r}: the business-hour window "
            f"contains a time the clock skips at a DST change ({at})."
        )
    src, lost, dup = place(axis, codes, values, k_lo, counts, grid_times)
    if dup:
        raise ValueError(_DUPLICATES_MSG.format(id_col=id_col, time_col=time_col))
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        names = [plain(uids.item(int(i))) for i in empty[:10]]
        raise ValueError(
            f"{_EMPTY_SERIES_MSG}: {names}. Check that their times match freq {freq!r}."
        )
    firsts = grid_times[np.cumsum(counts) - counts]
    inside = (values >= starts[codes]) & (values <= ends[codes])
    _warn_inferences(
        freq, id_col, uids, codes, inside, firsts, step, axis, choices, unit=unit, tz=tz
    )
    grid = grid_frame(uids, grid_codes, grid_times, times, id_col, time_col, unit, tz)
    outside = (values[lost] < starts[codes[lost]]) | (values[lost] > ends[codes[lost]])
    return frame, grid, src, (lost[outside], lost[~outside])
