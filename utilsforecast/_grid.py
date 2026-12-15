"""Backend-neutral grid arithmetic for `fill_gaps` (private)."""

import datetime
import re
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

StepKind = Literal["int", "fixed", "day", "month", "bday"]

_UNIT_NANOS = {"ns": 1, "us": 10**3, "ms": 10**6, "s": 10**9}
_POLARS_RE = re.compile(r"^([+-]?\d+)(ns|us|ms|s|m|h|d|w|mo|q|y)$")
# polars suffix -> (kind, n multiplier)
_POLARS_UNITS = {
    "ns": ("fixed", 1),
    "us": ("fixed", 10**3),
    "ms": ("fixed", 10**6),
    "s": ("fixed", 10**9),
    "m": ("fixed", 60 * 10**9),
    "h": ("fixed", 3600 * 10**9),
    "d": ("day", 1),
    "w": ("day", 7),
    "mo": ("month", 1),
    "q": ("month", 3),
    "y": ("month", 12),
}
_O = pd.offsets
_ANCHORED = (
    _O.Week,
    _O.MonthBegin,
    _O.MonthEnd,
    _O.QuarterBegin,
    _O.QuarterEnd,
    _O.YearBegin,
    _O.YearEnd,
    _O.BusinessDay,
)


@dataclass(frozen=True)
class Step:
    kind: StepKind
    # int: integer step | fixed: nanoseconds | day: days (week = 7n)
    # month: months (quarter 3n, year 12n) | bday: business days
    n: int
    # only for anchored pandas freqs: W-*, MS, ME, QS-*, QE-*, YS-*, YE-*, B
    anchor: Optional[pd.offsets.BaseOffset] = None


def _positive(n: int, freq) -> int:
    if n <= 0:
        raise ValueError(f"freq must be positive, got {freq!r}.")
    return n


def _parse_pandas(freq, original) -> Step:
    try:
        offset = to_offset(freq)
    except ValueError:
        raise NotImplementedError(
            f"freq {original!r} is not supported by fill_gaps."
        ) from None
    n = _positive(offset.n, original)
    # Day is a Tick subclass in some pandas versions, so check it first
    if isinstance(offset, _O.Day):
        return Step("day", n)
    if isinstance(offset, _O.Tick):
        return Step("fixed", offset.nanos)  # nanos already includes n
    # a "C" string always has the default weekmask and no holidays
    if isinstance(offset, _O.BusinessDay):
        return Step("bday", n, offset.base)
    kind_n = None
    # exact class checks: the business variants subclass these
    cls = type(offset)
    if cls is _O.Week:
        kind_n = ("day", 7 * n)
    elif cls in (_O.MonthBegin, _O.MonthEnd):
        kind_n = ("month", n)
    elif cls in (_O.QuarterBegin, _O.QuarterEnd):
        kind_n = ("month", 3 * n)
    elif cls in (_O.YearBegin, _O.YearEnd):
        kind_n = ("month", 12 * n)
    if kind_n is None:
        raise NotImplementedError(f"freq {original!r} is not supported by fill_gaps.")
    return Step(kind_n[0], kind_n[1], offset.base)


def _parse_polars(freq: str) -> Step:
    m = _POLARS_RE.match(freq)
    if m is None:
        raise NotImplementedError(f"freq {freq!r} is not supported by fill_gaps.")
    kind, mult = _POLARS_UNITS[m.group(2)]
    return Step(kind, _positive(int(m.group(1)), freq) * mult)


def parse_freq(
    freq: Union[str, int, np.integer], backend: Literal["pandas", "polars"]
) -> Step:
    """Translate `freq` into a backend-neutral `Step`. Pure: never looks at data."""
    if isinstance(freq, (int, np.integer)):
        return Step("int", _positive(int(freq), freq))
    if backend == "polars":
        return _parse_polars(freq)
    return _parse_pandas(freq, freq)


def check_step_fits_unit(step: Step, unit: str) -> None:
    """Raise if a fixed step isn't a whole multiple of the datetime `unit`."""
    if step.kind != "fixed" or step.n % _UNIT_NANOS[unit] == 0:
        return
    name = next(
        (f"{step.n // v}{k}" for k, v in reversed(_UNIT_NANOS.items()) if step.n % v == 0),
        f"{step.n}ns",
    )
    raise ValueError(
        f"freq step {name} is finer than the {unit!r} resolution of the time column."
    )


_DAY_NANOS = 86_400 * 10**9


def _first_per_series(sorted_codes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Value of each series' first row; rows sorted by code, every series present."""
    first = np.r_[True, sorted_codes[1:] != sorted_codes[:-1]]
    return values[first]


def _mode_per_series(sorted_codes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Most common value per series; ties go to the series' earliest row.

    Rows must be sorted by (code, time) and every series 0..k-1 present.
    """
    # stable: keeps time order in a run
    order = np.argsort(_pair_keys(sorted_codes, values), kind="stable")
    c, v = sorted_codes[order], values[order]
    run = np.flatnonzero(np.r_[True, (c[1:] != c[:-1]) | (v[1:] != v[:-1])])
    count = np.diff(np.r_[run, c.size])
    first_pos = order[run]
    best = np.lexsort((first_pos, -count, c[run]))
    return _first_per_series(c[run][best], v[run][best])


def _month_start_day(months: np.ndarray) -> np.ndarray:
    """Days since epoch of the 1st of each month (months since epoch)."""
    return months.astype("M8[M]").astype("M8[D]").astype(np.int64)


def _days_to_months(days: np.ndarray) -> np.ndarray:
    return days.astype("M8[D]").astype("M8[M]").astype(np.int64)


def _expand(k_lo: np.ndarray, k_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All (series, k) with k_lo[c] <= k <= k_hi[c], sorted by (series, k)."""
    counts = np.maximum(k_hi - k_lo + 1, 0)
    codes = np.repeat(np.arange(k_lo.size), counts)
    offsets = np.arange(codes.size) - np.repeat(np.cumsum(counts) - counts, counts)
    return codes, k_lo[codes] + offsets


def _wall_grid(
    sorted_codes: np.ndarray,
    wall: np.ndarray,
    step: Step,
    unit: Optional[str],
    lo: np.ndarray,
    hi: np.ndarray,
    tod: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate grid points on the wall clock, a superset of those in [lo, hi].

    `wall` is sorted by (code, time) and in `unit` (None for int times).
    `tod` is each series' time of day; by default the mode of its rows.
    The caller filters to the exact bounds.
    """
    n = step.n
    if step.kind in ("int", "fixed"):
        phase = _first_per_series(sorted_codes, wall)
        size = n if step.kind == "int" else n // _UNIT_NANOS[unit]
        codes, k = _expand((lo - phase) // size, -((phase - hi) // size))
        return codes, phase[codes] + k * size

    day = _DAY_NANOS // _UNIT_NANOS[unit]
    days, row_tod = np.divmod(wall, day)
    if tod is None:
        # usually every row has one time of day, so no mode to compute
        lo_tod, hi_tod = row_tod.min(), row_tod.max()
        if lo_tod == hi_tod:
            tod = np.full(lo.size, lo_tod)
        else:
            tod = _mode_per_series(sorted_codes, row_tod)
    d0 = _first_per_series(sorted_codes, days)
    lo_day, hi_day = lo // day, hi // day

    if step.kind == "day":
        codes, k = _expand((lo_day - d0) // n, -((d0 - hi_day) // n))
        point_days = d0[codes] + k * n
    elif step.kind == "bday":
        d0 = np.busday_offset(d0.astype("M8[D]"), 0, roll="forward")

        def bidx(d):
            return np.busday_count(d0, d.astype("M8[D]"))

        codes, k = _expand(bidx(lo_day) // n, -(-bidx(hi_day) // n))
        point_days = np.busday_offset(d0[codes], k * n).astype(np.int64)
    else:  # month
        months = _days_to_months(days)
        dom = days - _month_start_day(months) + 1
        month_end = np.logical_and.reduceat(
            _days_to_months(days + 1) != months,
            np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]]),
        )
        dom = _mode_per_series(sorted_codes, dom)
        m0 = _first_per_series(sorted_codes, months)
        lo_m, hi_m = _days_to_months(lo_day), _days_to_months(hi_day)
        codes, k = _expand((lo_m - m0) // n, -((m0 - hi_m) // n))
        point_months = m0[codes] + k * n
        first = _month_start_day(point_months)
        month_len = _month_start_day(point_months + 1) - first
        point_dom = np.where(
            month_end[codes], month_len, np.minimum(dom[codes], month_len)
        )
        point_days = first + point_dom - 1
    return codes, point_days * day + tod[codes]


def _to_wall(times: np.ndarray, unit: str, tz) -> np.ndarray:
    """UTC instants -> wall times in `tz`."""
    inv, uniq = pd.factorize(times)  # instants repeat across series
    idx = pd.DatetimeIndex(uniq.astype(f"M8[{unit}]")).tz_localize("UTC")
    return idx.tz_convert(tz).tz_localize(None).asi8[inv]


def _to_instants(wall: np.ndarray, unit: str, tz) -> tuple[np.ndarray, np.ndarray]:
    """Wall times in `tz` -> (first, second) occurrence as UTC instants.

    Skipped wall times move forward; both are equal unless the time repeats.
    """
    # localizing is slow and wall times repeat across series: do each one once
    inv, uniq = pd.factorize(wall)
    idx = pd.DatetimeIndex(uniq.astype(f"M8[{unit}]"))
    a, b = (
        idx.tz_localize(
            tz, ambiguous=np.full(uniq.size, dst), nonexistent="shift_forward"
        ).asi8
        for dst in (True, False)
    )
    return np.minimum(a, b)[inv], np.maximum(a, b)[inv]


def _pair_keys(codes: np.ndarray, times: np.ndarray) -> np.ndarray:
    """One int64 per (code, time) pair, ordered like the pairs.

    Times are replaced by their rank, so the key can't overflow.
    """
    inv, uniq = pd.factorize(times)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(uniq)] = np.arange(uniq.size)
    return codes * uniq.size + rank[inv]


def sort_order(codes: np.ndarray, times: np.ndarray) -> Optional[np.ndarray]:
    """Order that sorts rows by (code, time), or None if they already are."""
    c0, c1 = codes[:-1], codes[1:]
    if np.all((c0 < c1) | ((c0 == c1) & (times[:-1] <= times[1:]))):
        return None
    # ties are equal pairs, so an unstable sort gives the same sorted values
    return np.argsort(_pair_keys(codes, times))


def _merge_locate(codes, times, grid_codes, grid_times) -> np.ndarray:
    key = _pair_keys(
        np.concatenate([codes, grid_codes]), np.concatenate([times, grid_times])
    )
    row_key, grid_key = key[: codes.size], key[codes.size :]
    # a stable sort of two sorted runs is a linear merge; ties put grid rows first
    merged = np.argsort(np.concatenate([grid_key, row_key]), kind="stable")
    # rows keep their order, so the grid rows before row i number at - i
    at = np.flatnonzero(merged >= grid_key.size)
    pos = at - np.arange(at.size) - 1
    hit = (pos >= 0) & (grid_key[np.maximum(pos, 0)] == row_key)
    return np.where(hit, pos, -1)


def locate(
    codes: np.ndarray, times: np.ndarray, grid_codes: np.ndarray, grid_times: np.ndarray
) -> np.ndarray:
    """Grid row of each row, -1 if it isn't on the grid.

    Rows and grid are both sorted by (code, time) without repeats.
    """
    # most grids are evenly spaced: guess each row's slot from its series'
    # first step and check it; only the misses need the merge
    top = grid_codes.size - 1
    first = np.minimum(np.searchsorted(grid_codes, np.arange(codes[-1] + 1)), top)
    step = grid_times[np.minimum(first + 1, top)] - grid_times[first]
    step[step <= 0] = 1  # a wrong step (e.g. a lone point) only costs misses
    k = (times - grid_times[first][codes]) // step[codes]
    guess = np.clip(first[codes] + k, 0, top)
    pos = np.where(
        (grid_codes[guess] == codes) & (grid_times[guess] == times), guess, -1
    )
    miss = np.flatnonzero(pos < 0)
    if miss.size:
        pos[miss] = _merge_locate(codes[miss], times[miss], grid_codes, grid_times)
    return pos


def _all_per_series(sorted_codes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    return np.logical_and.reduceat(mask, starts)


def build_grid(
    codes: np.ndarray,
    times: np.ndarray,
    step: Step,
    *,
    unit: Optional[str],
    tz: Optional[Union[str, datetime.tzinfo]],
    starts: np.ndarray,
    ends: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Grid points of every series within its inclusive [starts, ends] bounds.

    `codes` (0..k-1) and `times` are int64 per input row, in any order; times
    are raw ints (`unit=None`) or epoch values in `unit`, UTC instants when `tz`
    is set. Returns `(grid_codes, grid_times)` sorted by (code, time); series
    without points are absent.
    """
    order = sort_order(codes, times)
    sorted_codes, utc = (codes, times) if order is None else (codes[order], times[order])
    if tz is None or step.kind in ("int", "fixed"):
        grid_codes, grid_times = _wall_grid(sorted_codes, utc, step, unit, starts, ends)
    else:
        grid_codes, grid_times = _tz_grid(sorted_codes, utc, step, unit, tz, starts, ends)
    keep = (grid_times >= starts[grid_codes]) & (grid_times <= ends[grid_codes])
    if keep.all():
        return grid_codes, grid_times
    return grid_codes[keep], grid_times[keep]


def _shift_targets(utc: np.ndarray, local: np.ndarray, unit: str, tz) -> np.ndarray:
    """Rows sitting where shift_forward puts the skipped wall times of their date.

    pandas sends every skipped time of one gap to the same instant, so localize
    the gap's first (skipped) wall time. Only rows on dates with a forward gap
    are searched; the transition is found by bisection on UTC offsets.
    """
    day = _DAY_NANOS // _UNIT_NANOS[unit]
    d0 = local - local % day
    lo = _to_instants(d0, unit, tz)[0]
    gap = np.flatnonzero(_to_instants(d0 + day, unit, tz)[0] - lo < day)
    out = np.zeros(utc.size, dtype=bool)
    if gap.size == 0:
        return out
    # a day before the date's start is still on the old offset; hi is on the new one
    a, b = lo[gap] - day, lo[gap] + day
    new_offset = _to_wall(b, unit, tz) - b
    while (b - a > 1).any():
        m = a + (b - a) // 2
        after = _to_wall(m, unit, tz) - m == new_offset
        a, b = np.where(after, a, m), np.where(after, m, b)
    # `a` is the last instant on the old offset; one unit later on its wall is skipped
    landing = _to_instants(_to_wall(a, unit, tz) + 1, unit, tz)[0]
    out[gap] = utc[gap] == landing
    return out


def _tz_grid(sorted_codes, utc, step, unit, tz, starts, ends):
    """Calendar grid on a tz-aware column: per-series clock, then instants."""
    day = _DAY_NANOS // _UNIT_NANOS[unit]
    local = _to_wall(utc, unit, tz)
    days, tod = np.divmod(local, day)
    # shift targets don't vote, unless a series has nothing else
    targets = _shift_targets(utc, local, unit, tz)
    votes = ~targets | _all_per_series(sorted_codes, targets)[sorted_codes]
    series_mode = _mode_per_series(sorted_codes[votes], tod[votes])
    mode = series_mode[sorted_codes]
    # rule 1: a row is DST-shifted if the mode time on its date was skipped to it
    shifted = _to_instants(days * day + mode, unit, tz)[0] == utc
    rule1 = _all_per_series(sorted_codes, (tod == mode) | shifted)
    # rule 2: every row on one UTC time of day
    utc_tod = utc % day
    first_tod = _first_per_series(sorted_codes, utc_tod)[sorted_codes]
    rule2 = _all_per_series(sorted_codes, utc_tod == first_tod)
    use_utc = ~rule1 & rule2

    wall = np.where(use_utc[sorted_codes], utc, local)
    # wall offsets are under a day, so this slack covers the instant bounds
    series_tod = np.where(use_utc, _first_per_series(sorted_codes, utc_tod), series_mode)
    grid_codes, grid_wall = _wall_grid(
        sorted_codes, wall, step, unit, starts - day, ends + day, series_tod
    )
    first, second = _to_instants(grid_wall, unit, tz)
    # a repeated wall time takes the second occurrence only if the series has it
    rep = np.flatnonzero(first != second)
    if rep.size:
        rows = pd.MultiIndex.from_arrays([sorted_codes, utc])
        points = pd.MultiIndex.from_arrays([grid_codes[rep], second[rep]])
        rep = rep[points.isin(rows)]
        first[rep] = second[rep]
    # points are >= 1 day apart, so localizing keeps them sorted
    return grid_codes, np.where(use_utc[grid_codes], grid_wall, first)


def first_off_anchor(
    codes: np.ndarray, times: np.ndarray, step: Step, *, unit: Optional[str], tz
) -> Optional[int]:
    """Smallest series code whose earliest row is off `step.anchor` (wall time)."""
    if step.anchor is None or unit is None or codes.size == 0:
        return None
    order = sort_order(codes, times)
    sc, st = (codes, times) if order is None else (codes[order], times[order])
    firsts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    phase = st[firsts]
    wall = _to_wall(phase, unit, tz) if tz is not None else phase
    idx = pd.DatetimeIndex(wall.astype(f"M8[{unit}]"))
    # idx is on the anchor iff stepping back then forward lands on idx
    off = (idx - step.anchor + step.anchor) != idx
    return int(sc[firsts][off][0]) if off.any() else None
