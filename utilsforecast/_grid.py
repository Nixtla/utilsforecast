"""Backend-neutral grid arithmetic for `fill_gaps` (private)."""

import re
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

StepKind = Literal["int", "fixed", "day", "month", "bday"]

_UNIT_NANOS = {"ns": 1, "us": 10**3, "ms": 10**6, "s": 10**9}
# polars interval: optional sign, then one or more <int><unit> parts, e.g. "1h30m"
_POLARS_RE = re.compile(r"^[+-]?(\d+(ns|us|ms|mo|s|m|h|d|w|q|y))+$")
_POLARS_PART = re.compile(r"(\d+)(ns|us|ms|mo|s|m|h|d|w|q|y)")
# polars suffix -> (kind, n multiplier)
_POLARS_UNITS: dict[str, tuple[StepKind, int]] = {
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
    kind_n: Optional[tuple[StepKind, int]] = None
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
    if _POLARS_RE.match(freq) is None:
        raise NotImplementedError(f"freq {freq!r} is not supported by fill_gaps.")
    sign = -1 if freq.startswith("-") else 1
    parts = [(int(n), _POLARS_UNITS[u]) for n, u in _POLARS_PART.findall(freq)]
    if len(parts) == 1:
        n, (kind, mult) = parts[0]
        return Step(kind, _positive(sign * n, freq) * mult)
    # a compound interval is one fixed step only if all its parts are fixed units
    if any(kind != "fixed" for _, (kind, _) in parts):
        raise NotImplementedError(
            f"freq {freq!r} is not supported by fill_gaps: a compound interval "
            "can only combine ns, us, ms, s, m and h."
        )
    return Step(
        "fixed", _positive(sign * sum(n * mult for n, (_, mult) in parts), freq)
    )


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
        (
            f"{step.n // v}{k}"
            for k, v in reversed(_UNIT_NANOS.items())
            if step.n % v == 0
        ),
        f"{step.n}ns",
    )
    raise ValueError(
        f"freq step {name} is finer than the {unit!r} resolution of the time column."
    )


_DAY_NANOS = 86_400 * 10**9
_I8_MAX = np.iinfo(np.int64).max


# ---------------------------------------------------------------- per-series reductions
# Rows come in any order; `codes` are 0..k-1 and every series has rows.
def _group_min(codes: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
    out = np.full(k, _I8_MAX)
    np.minimum.at(out, codes, values)
    return out


def _group_max(codes: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
    out = np.full(k, -_I8_MAX - 1)
    np.maximum.at(out, codes, values)
    return out


def _group_all(codes: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(codes[~mask], minlength=k) == 0


def _group_mode(
    codes: np.ndarray, values: np.ndarray, times: np.ndarray, k: int
) -> np.ndarray:
    """Most common value per series; ties go to the value of the series' earliest row."""
    if (values == values[0]).all():
        return np.full(k, values[0])
    value_id, uniq = pd.factorize(values)
    pair_id, pairs = pd.factorize(codes * uniq.size + value_id)
    count = np.bincount(pair_id)
    first = _group_min(pair_id, times, pairs.size)
    pair_code, pair_value = np.divmod(pairs, uniq.size)
    best = np.lexsort((first, -count, pair_code))
    head = np.r_[True, pair_code[best][1:] != pair_code[best][:-1]]
    return uniq[pair_value[best][head]]


# ---------------------------------------------------------------- calendar and tz conversion
def _per_distinct(fn, values: np.ndarray):
    """`fn(values)`, computed once per distinct value.

    Calendar and tz conversions are slow, and series share most of their times.
    """
    inv, uniq = pd.factorize(values)
    out = fn(uniq)
    return tuple(o[inv] for o in out) if isinstance(out, tuple) else out[inv]


def _month_start_day(months: np.ndarray) -> np.ndarray:
    """Days since epoch of the 1st of each month (months since epoch)."""
    return months.astype("M8[M]").astype("M8[D]").astype(np.int64)


def _days_to_months(days: np.ndarray) -> np.ndarray:
    return days.astype("M8[D]").astype("M8[M]").astype(np.int64)


def _month_parts(days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Month, day of the month and whether it's the month's last day."""
    months = _days_to_months(days)
    return (
        months,
        days - _month_start_day(months) + 1,
        _days_to_months(days + 1) != months,
    )


def _month_span(months: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First day and number of days of each month."""
    first = _month_start_day(months)
    return first, _month_start_day(months + 1) - first


def _to_wall(times: np.ndarray, unit: str, tz) -> np.ndarray:
    """UTC instants -> wall times in `tz`."""

    def convert(uniq):
        idx = pd.DatetimeIndex(uniq.astype(f"M8[{unit}]")).tz_localize("UTC")
        return idx.tz_convert(tz).tz_localize(None).asi8

    return _per_distinct(convert, times)


def _to_instants(wall: np.ndarray, unit: str, tz) -> tuple[np.ndarray, np.ndarray]:
    """Wall times in `tz` -> (first, second) occurrence as UTC instants.

    Skipped wall times move forward; both are equal unless the time repeats.
    """

    def localize(uniq):
        idx = pd.DatetimeIndex(uniq.astype(f"M8[{unit}]"))
        a, b = (
            idx.tz_localize(
                tz, ambiguous=np.full(uniq.size, dst), nonexistent="shift_forward"
            ).asi8
            for dst in (True, False)
        )
        return np.minimum(a, b), np.maximum(a, b)

    return _per_distinct(localize, wall)


def _shift_targets(utc: np.ndarray, local: np.ndarray, unit: str, tz) -> np.ndarray:
    """Instants sitting where shift_forward puts the skipped wall times of their date.

    pandas sends every skipped time of one gap to the same instant, so localize
    the gap's first (skipped) wall time. Only dates with a forward gap are
    searched; the transition is found by bisection on UTC offsets.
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


# ---------------------------------------------------------------- axes: the date rules
# An axis numbers the grid points of every series: `point(c, k)` is the k-th
# point of series `c` (k may be negative) and `index(c, t)` the k of the last
# point at or before `t`, give or take one in either direction (a repeated
# wall hour can make it one too low). Bounds and input rows both go through
# `index` and are then checked against `point`: `k_range` corrects the guess
# both ways, `place` drops a row whose slot isn't its time. So `point` alone
# defines the grid.
class _Even:
    """Evenly spaced points: integer and fixed steps, and days on one wall clock."""

    def __init__(self, phase, size):
        self.phase, self.size = phase, size

    def index(self, c, t):
        return (t - self.phase[c]) // self.size

    def point(self, c, k):
        return self.phase[c] + k * self.size


class _BDays:
    def __init__(self, d0, n, tod, day):
        self.d0, self.n, self.tod, self.day = d0, n, tod, day

    def index(self, c, t):
        return np.busday_count(self.d0[c], (t // self.day).astype("M8[D]")) // self.n

    def point(self, c, k):
        days = np.busday_offset(self.d0[c], k * self.n).astype(np.int64)
        return days * self.day + self.tod[c]


class _Months:
    def __init__(self, m0, n, dom, month_end, tod, day):
        self.m0, self.n, self.dom, self.month_end = m0, n, dom, month_end
        self.tod, self.day = tod, day

    def index(self, c, t):
        return (_per_distinct(_days_to_months, t // self.day) - self.m0[c]) // self.n

    def point(self, c, k):
        first, length = _per_distinct(_month_span, self.m0[c] + k * self.n)
        # clamped from the series' day every time, never cumulatively
        dom = np.where(self.month_end[c], length, np.minimum(self.dom[c], length))
        return (first + dom - 1) * self.day + self.tod[c]


class _Zoned:
    """A wall-clock axis on a tz-aware column; each series steps in the tz or in UTC."""

    def __init__(self, inner, use_utc, unit, tz):
        self.inner, self.use_utc, self.unit, self.tz = inner, use_utc, unit, tz
        # (series, k, instant) of points whose repeated wall time takes the 2nd occurrence
        self.fold = pd.DataFrame({"c": [], "k": [], "t": []}, dtype=np.int64)

    def wall(self, c, t):
        if self.use_utc.all():
            return t
        local = _to_wall(t, self.unit, self.tz)
        return np.where(self.use_utc[c], t, local) if self.use_utc.any() else local

    def index(self, c, t):
        return self.inner.index(c, self.wall(c, t))

    def point(self, c, k):
        out = self.inner.point(c, k)
        if not self.use_utc.all():
            first = _to_instants(out, self.unit, self.tz)[0]
            out = np.where(self.use_utc[c], out, first) if self.use_utc.any() else first
        if len(self.fold):
            cand = np.flatnonzero(
                np.isin(c, self.fold["c"]) & np.isin(k, self.fold["k"])
            )
            at = pd.MultiIndex.from_frame(self.fold[["c", "k"]]).get_indexer(
                pd.MultiIndex.from_arrays([c[cand], k[cand]])
            )
            out[cand[at >= 0]] = self.fold["t"].to_numpy()[at[at >= 0]]
        return out


def _calendar(step: Step, codes, wall, order, first, day, tod=None):
    """Axis of a day-or-coarser step on one wall clock.

    `wall` is each row's wall time, `order` a key sorting a series' rows in time
    and `first` the wall time of each series' earliest row.
    """
    k = first.size
    if tod is None:
        tod = _group_mode(codes, wall % day, order, k)
    d0 = first // day
    if step.kind == "day":
        return _Even(d0 * day + tod, step.n * day)
    if step.kind == "bday":
        # a phase on a non-business day rolls forward
        d0 = np.busday_offset(d0.astype("M8[D]"), 0, roll="forward")
        return _BDays(d0, step.n, tod, day)
    _, dom, last_day = _per_distinct(_month_parts, wall // day)
    dom = _group_mode(codes, dom, order, k)
    # month-end mode: every row is on the last day of its month
    return _Months(
        _days_to_months(d0), step.n, dom, _group_all(codes, last_day, k), tod, day
    )


def _zoned(step: Step, codes, utc, first, unit, tz) -> _Zoned:
    """Calendar axis on a tz-aware column: pick each series' clock (spec D5)."""
    k = first.size
    day = _DAY_NANOS // _UNIT_NANOS[unit]
    # rows share instants across series: do the tz work once per instant
    tid, uniq = pd.factorize(utc)
    local_u = _to_wall(uniq, unit, tz)
    target_u = _shift_targets(uniq, local_u, unit, tz)
    local = local_u[tid]
    tod = local % day
    # shift targets don't vote on the time of day, unless a series has nothing else
    if target_u.any():
        target = target_u[tid]
        votes = ~target | _group_all(codes, target, k)[codes]
        mode = _group_mode(codes[votes], tod[votes], utc[votes], k)
    else:
        mode = _group_mode(codes, tod, utc, k)
    # rule 1: every row is on the mode time, or was DST-shifted from it
    odd = np.flatnonzero(tod != mode[codes])
    moved = (
        _to_instants(local[odd] - tod[odd] + mode[codes[odd]], unit, tz)[0] == utc[odd]
    )
    rule1 = np.bincount(codes[odd[~moved]], minlength=k) == 0
    # rule 2: every row on one UTC time of day
    first_utc_tod = first % day
    use_utc = np.zeros(k, dtype=bool)
    if not rule1.all():
        use_utc = ~rule1 & _group_all(codes, utc % day == first_utc_tod[codes], k)
    wall = np.where(use_utc[codes], utc, local) if use_utc.any() else local
    first_wall = np.where(use_utc, first, _to_wall(first, unit, tz))
    series_tod = np.where(use_utc, first_utc_tod, mode)
    axis = _Zoned(
        _calendar(step, codes, wall, utc, first_wall, day, series_tod),
        use_utc,
        unit,
        tz,
    )
    # a repeated wall time takes the second occurrence only if the series has it
    early_u, late_u = _to_instants(local_u, unit, tz)
    late_u = (late_u == uniq) & (early_u != uniq)
    if late_u.any():
        rows = np.flatnonzero(late_u[tid] & ~use_utc[codes])
        c, w = codes[rows], local[rows]
        kk = axis.inner.index(c, w)
        on = axis.inner.point(c, kk) == w
        fold = pd.DataFrame({"c": c[on], "k": kk[on], "t": utc[rows][on]})
        axis.fold = fold.drop_duplicates(["c", "k"])
    return axis


def make_axis(codes, times, first, step: Step, *, unit: Optional[str], tz):
    """The grid of every series, from its rows. `first` is each series' earliest time."""
    if step.kind == "int":
        return _Even(first, step.n)
    assert unit is not None
    if step.kind == "fixed":
        return _Even(first, step.n // _UNIT_NANOS[unit])
    day = _DAY_NANOS // _UNIT_NANOS[unit]
    if tz is None:
        return _calendar(step, codes, times, times, first, day)
    return _zoned(step, codes, times, first, unit, tz)


# ---------------------------------------------------------------- generic machinery
def k_range(
    axis, starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """First and last k of each series within its inclusive [starts, ends]."""
    c = np.arange(starts.size)

    def last_at_or_before(t):
        # `index` may be one off in either direction; `point` has the last word
        k = axis.index(c, t)
        guess = axis.point(c, k)
        k -= guess > t
        nxt = axis.point(c, k + 1)
        # past the int64 range `nxt` wraps around below `guess`: that point doesn't exist
        return k + ((nxt <= t) & (nxt > guess))

    k_lo = last_at_or_before(starts)
    k_lo += axis.point(c, k_lo) < starts
    k_hi = last_at_or_before(ends)
    return k_lo, k_hi


def expand(axis, k_lo: np.ndarray, k_hi: np.ndarray):
    """Grid points sorted by (series, time), and the number of points per series."""
    counts = np.maximum(k_hi - k_lo + 1, 0)
    codes = np.repeat(np.arange(counts.size), counts)
    k = np.arange(codes.size) + (k_lo - (np.cumsum(counts) - counts))[codes]
    return codes, axis.point(codes, k), counts


def place(axis, codes, times, k_lo, counts, grid_times):
    """Match input rows to grid rows.

    Returns `src`, the input row of each grid row (-1 for a new one), the input
    rows that aren't on the grid and whether any (code, time) pair repeats.
    """
    k = axis.index(codes, times) - k_lo[codes]
    in_range = (k >= 0) & (k < counts[codes])
    slot = np.where(in_range, (np.cumsum(counts) - counts)[codes] + k, 0)
    # `index` is only a guess: the grid has the last word on whether a row is on it
    hit = in_range & (grid_times[slot] == times) if grid_times.size else in_range
    rows = np.arange(codes.size)
    lost = rows[:0]
    if not hit.all():
        lost, rows, slot = rows[~hit], rows[hit], slot[hit]
    src = np.full(grid_times.size, -1)
    src[slot] = rows
    # two rows on one grid point overwrite each other
    dup = np.count_nonzero(src >= 0) < rows.size or bool(
        pd.DataFrame({"c": codes[lost], "t": times[lost]}).duplicated().any()
    )
    return src, lost, dup


def first_off_anchor(
    first: np.ndarray, step: Step, *, unit: Optional[str], tz
) -> Optional[int]:
    """Smallest series code whose earliest time `first` is off `step.anchor` (wall time)."""
    if step.anchor is None or unit is None:
        return None
    wall = _to_wall(first, unit, tz) if tz is not None else first
    idx = pd.DatetimeIndex(wall.astype(f"M8[{unit}]"))
    # idx is on the anchor iff stepping back then forward lands on idx
    off = (idx - step.anchor + step.anchor) != idx
    return int(np.flatnonzero(off)[0]) if off.any() else None
