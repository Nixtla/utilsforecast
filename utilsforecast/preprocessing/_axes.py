"""Grid axes: the date rules of each step kind (private)."""

import warnings
from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd

from ._freq import DAY_NANOS, UNIT_NANOS, Step
from ._tz import per_distinct, shift_targets, to_instants, to_wall

_I8_MAX = np.iinfo(np.int64).max
_MONTH_ENDS = (pd.offsets.MonthEnd, pd.offsets.QuarterEnd, pd.offsets.YearEnd)


# ---------------------------------------------------------------- per-series reductions
# Rows come in any order; `codes` are 0..k-1 and every series has rows.
def _group_reduce(
    ufunc: np.ufunc, init: int, codes: np.ndarray, values: np.ndarray, k: int
) -> np.ndarray:
    if codes.size and (codes[1:] >= codes[:-1]).all():
        # rows already grouped in code order (the usual case): reduce slices, no scatter
        heads = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        return ufunc.reduceat(values, heads)
    out = np.full(k, init)
    ufunc.at(out, codes, values)
    return out


def group_min(codes: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
    return _group_reduce(np.minimum, _I8_MAX, codes, values, k)


def group_max(codes: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
    return _group_reduce(np.maximum, -_I8_MAX - 1, codes, values, k)


def _group_all(codes: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(codes[~mask], minlength=k) == 0


def _group_mode(
    codes: np.ndarray, values: np.ndarray, times: np.ndarray, k: int
) -> np.ndarray:
    """Most common value per series; ties go to the value of the series' earliest row."""
    if (values == values[0]).all():
        return np.full(k, values[0])
    value_id, uniq = pd.factorize(values)
    # The dense table masks non-modes with _I8_MAX, which can itself be a time.
    if k * uniq.size <= codes.size and times.max() != _I8_MAX:
        # few distinct values: count on a dense (series, value) table, no sort
        key = codes * uniq.size + value_id
        count = np.bincount(key, minlength=k * uniq.size).reshape(k, uniq.size)
        first = np.full(k * uniq.size, _I8_MAX)
        np.minimum.at(first, key, times)
        first = first.reshape(k, uniq.size)
        first[count < count.max(axis=1, keepdims=True)] = _I8_MAX
        return uniq[first.argmin(axis=1)]
    pair_id, pairs = pd.factorize(codes * uniq.size + value_id)
    count = np.bincount(pair_id)
    first = group_min(pair_id, times, pairs.size)
    pair_code, pair_value = np.divmod(pairs, uniq.size)
    best = np.lexsort((first, -count, pair_code))
    head = np.r_[True, pair_code[best][1:] != pair_code[best][:-1]]
    return uniq[pair_value[best][head]]


class Choice(NamedTuple):
    """A choice made from a series' rows: `off` marks the rows against it and
    `show(c)` is the chosen value of series `c` (None: show the grid)."""

    decision: str
    off: np.ndarray
    show: Optional[Callable[[int], str]]


def _clock(tod, day) -> str:
    """A time of day (in units, `day` units a day) as HH:MM:SS."""
    return str(pd.Timedelta(int(tod) * (DAY_NANOS // day))).removeprefix("0 days ")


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
    def __init__(self, d0, n, tod, day, cal):
        self.d0, self.n, self.tod, self.day, self.cal = d0, n, tod, day, cal

    def index(self, c, t):
        days = (t // self.day).astype("M8[D]")
        return np.busday_count(self.d0[c], days, busdaycal=self.cal) // self.n

    def point(self, c, k):
        days = np.busday_offset(self.d0[c], k * self.n, busdaycal=self.cal).astype(
            np.int64
        )
        return days * self.day + self.tod[c]


class _Months:
    def __init__(self, m0, n, dom, month_end, tod, day, roll=None, cal=None):
        self.m0, self.n, self.dom, self.month_end = m0, n, dom, month_end
        self.tod, self.day, self.roll, self.cal = tod, day, roll, cal

    def index(self, c, t):
        return (per_distinct(_days_to_months, t // self.day) - self.m0[c]) // self.n

    def point(self, c, k):
        first, length = per_distinct(_month_span, self.m0[c] + k * self.n)
        if self.roll is None:
            # clamped from the series' day every time, never cumulatively
            dom = np.where(self.month_end[c], length, np.minimum(self.dom[c], length))
            days = first + dom - 1
        else:
            last = self.roll == "last"
            days = np.busday_offset(
                (first + length - 1 if last else first).astype("M8[D]"),
                0,
                roll="backward" if last else "forward",
                busdaycal=self.cal,
            ).astype(np.int64)
        return days * self.day + self.tod[c]


def _half_month(days: np.ndarray, dom: int, end: bool) -> np.ndarray:
    """Half-month index 2 * month + second_half of each day."""
    months, day_of_month, _ = _month_parts(days)
    return 2 * months + ((day_of_month > dom) if end else (day_of_month >= dom))


class _SemiMonths:
    """Half-month h = 2 * month + second_half; point k is half h0 + k * n."""

    def __init__(self, h0, n, dom, end, tod, day):
        self.h0 = h0
        self.n = n
        self.dom = dom
        self.end = end
        self.tod = tod
        self.day = day

    def index(self, c, t):
        h = per_distinct(lambda d: _half_month(d, self.dom, self.end), t // self.day)
        return (h - self.h0[c]) // self.n

    def point(self, c, k):
        h = self.h0[c] + k * self.n
        first, length = per_distinct(_month_span, h // 2)
        second = h % 2 == 1
        # begin: the 1st or dom; end: dom or the last day
        dom = (
            np.where(second, length, self.dom)
            if self.end
            else np.where(second, self.dom, 1)
        )
        return (first + dom - 1) * self.day + self.tod[c]


def _first_bday(cal) -> np.datetime64:
    """First business day on or after the epoch: business days count from it."""
    return np.busday_offset(np.datetime64(0, "D"), 0, roll="forward", busdaycal=cal)


def _bhour_slots(t, open_, hours, cal, day):
    """Slot of each time; a time outside business hours takes the slot before.

    Hour h after opening on business day d is slot d * hours + h.
    """
    d = (t // day).astype("M8[D]")
    h = np.clip((t % day - open_) // (day // 24), -1, hours - 1)
    h = np.where(np.is_busday(d, busdaycal=cal), h, -1)
    return np.busday_count(_first_bday(cal), d, busdaycal=cal) * hours + h


class _BHours:
    """Business hours: point k is slot h0 + k * n (see `_bhour_slots`)."""

    def __init__(self, h0, n, open_, hours, cal, day):
        self.h0 = h0
        self.n = n
        self.open_ = open_
        self.hours = hours
        self.cal = cal
        self.day = day

    def slots(self, t):
        return _bhour_slots(t, self.open_, self.hours, self.cal, self.day)

    def index(self, c, t):
        return (per_distinct(self.slots, t) - self.h0[c]) // self.n

    def point(self, c, k):
        d, h = np.divmod(self.h0[c] + k * self.n, self.hours)
        days = np.busday_offset(_first_bday(self.cal), d, busdaycal=self.cal)
        return days.astype(np.int64) * self.day + self.open_ + h * (self.day // 24)


class _Zoned:
    """A wall-clock axis on a tz-aware column; each series steps in the tz or in UTC."""

    def __init__(self, inner, use_utc, unit, tz, exact=False):
        self.inner, self.use_utc, self.unit, self.tz = inner, use_utc, unit, tz
        # exact: a grid point on a skipped wall time is an error, not shifted forward
        self.exact = exact
        # (series, k, instant) of points whose repeated wall time takes the 2nd occurrence
        self.fold = pd.DataFrame({"c": [], "k": [], "t": []}, dtype=np.int64)

    def wall(self, c, t):
        if self.use_utc.all():
            return t
        local = to_wall(t, self.unit, self.tz)
        return np.where(self.use_utc[c], t, local) if self.use_utc.any() else local

    def index(self, c, t):
        return self.inner.index(c, self.wall(c, t))

    def point(self, c, k):
        out = self.inner.point(c, k)
        if not self.use_utc.all():
            first = to_instants(out, self.unit, self.tz)[0]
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


def _calendar(step: Step, codes, wall, order, day, tod=None):
    """Axis of a day-or-coarser step on one wall clock.

    `wall` is each row's wall time and `order` a key sorting a series' rows in
    time. Each series sits where most of its rows are: time of day, day of the
    month and position within the step (ties go to the earliest row). Each
    choice is returned with the axis, see `make_axis`.
    """
    k = int(codes.max()) + 1
    choices = []

    def vote(decision, values, show=None):
        mode = _group_mode(codes, values, order, k)
        shown = (lambda c: show(mode[c])) if show else None
        choices.append(Choice(decision, values != mode[codes], shown))
        return mode

    if step.kind == "bhour":
        assert step.window is not None
        open_, close = (w // (DAY_NANOS // day) for w in step.window)
        hours = (close - open_) // (day // 24)
        hour = day // 24
        if _group_mode(codes, wall % hour, order, k).any():
            raise NotImplementedError(
                "fill_gaps supports business hours only for series whose rows are "
                "on whole hours from the opening."
            )
        slots = per_distinct(
            lambda t: _bhour_slots(t, open_, hours, step.cal, day), wall
        )
        h0 = vote("business hour within the step", slots % step.n)
        return _BHours(h0, step.n, open_, hours, step.cal, day), choices
    if tod is None:
        tod = vote("time of day", wall % day, lambda v: _clock(v, day))
    days = wall // day
    if step.kind == "day":
        r = vote("weekday" if step.n % 7 == 0 else "day within the step", days % step.n)
        return _Even(r * day + tod, step.n * day), choices
    if step.kind == "bday":
        # count from the first business day on or after the epoch; a row on a
        # non-business day counts as the next business day
        e = _first_bday(step.cal)
        x = per_distinct(
            lambda d: np.busday_count(e, d.astype("M8[D]"), busdaycal=step.cal), days
        )
        r = vote("business day within the step", x % step.n)
        return _BDays(
            np.busday_offset(e, r, busdaycal=step.cal), step.n, tod, day, step.cal
        ), choices
    if step.kind == "semimonth":
        h = per_distinct(lambda d: _half_month(d, step.dom, step.end), days)
        h0 = vote("half month within the step", h % step.n)
        return _SemiMonths(h0, step.n, step.dom, step.end, tod, day), choices
    # month residue and day of month are each the per-series mode, chosen independently
    months, dom_row, last_day = per_distinct(_month_parts, days)
    m0 = vote("month within the step", months % step.n)
    dom = _group_mode(codes, dom_row, order, k)
    # month ends if that grid places more rows than the day of the month (clamped);
    # a tie goes to the freq's anchor: month ends for ME/QE/YE, else the day
    on_dom = (dom_row == dom[codes]) | (last_day & (dom_row < dom[codes]))
    n_last = np.bincount(codes[last_day], minlength=k)
    n_dom = np.bincount(codes[on_dom], minlength=k)
    month_end = (
        n_last >= n_dom if isinstance(step.anchor, _MONTH_ENDS) else n_last > n_dom
    )
    if step.roll is None:
        # business freqs take the day from the rule: no choice to report
        def day_of(c):
            return "month ends" if month_end[c] else f"day {dom[c]}"

        # rows the chosen day (month ends or day N) leaves off the grid
        off = np.where(month_end[codes], ~last_day, ~on_dom)
        choices.append(Choice("day of the month", off, day_of))
    axis = _Months(m0, step.n, dom, month_end, tod, day, step.roll, step.cal)
    return axis, choices


def _zoned(step: Step, codes, utc, first, unit, tz) -> tuple[_Zoned, list[Choice]]:
    """Calendar axis on a tz-aware column: pick each series' clock (spec D5)."""
    k = first.size
    day = DAY_NANOS // UNIT_NANOS[unit]
    # rows share instants across series: do the tz work once per instant
    tid, uniq = pd.factorize(utc)
    local_u = to_wall(uniq, unit, tz)
    target_u = shift_targets(uniq, local_u, unit, tz)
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
        to_instants(local[odd] - tod[odd] + mode[codes[odd]], unit, tz)[0] == utc[odd]
    )
    rule1 = np.bincount(codes[odd[~moved]], minlength=k) == 0
    # rule 2: every row on one UTC time of day
    first_utc_tod = first % day
    use_utc = np.zeros(k, dtype=bool)
    # business hours are wall times: never step in UTC
    if not rule1.all() and step.kind != "bhour":
        use_utc = ~rule1 & _group_all(codes, utc % day == first_utc_tod[codes], k)
    wall = np.where(use_utc[codes], utc, local) if use_utc.any() else local
    series_tod = np.where(use_utc, first_utc_tod, mode)
    inner, choices = _calendar(step, codes, wall, utc, day, series_tod)
    if step.kind != "bhour":  # business hours don't take a time of day
        # a UTC series' rows all agree; DST-shifted rows don't disagree
        off_tod = np.zeros(codes.size, dtype=bool)
        off_tod[odd[~moved]] = True
        off_tod &= ~use_utc[codes]
        choices.insert(
            0, Choice("time of day", off_tod, lambda c: _clock(series_tod[c], day))
        )
    axis = _Zoned(
        inner,
        use_utc,
        unit,
        tz,
        # business hours are wall times: pandas raises on a skipped one
        exact=step.kind == "bhour",
    )
    # a repeated wall time takes the second occurrence only if the series has it
    early_u, late_u = to_instants(local_u, unit, tz)
    late_u = (late_u == uniq) & (early_u != uniq)
    if late_u.any():
        rows = np.flatnonzero(late_u[tid] & ~use_utc[codes])
        c, w = codes[rows], local[rows]
        kk = axis.inner.index(c, w)
        on = axis.inner.point(c, kk) == w
        fold = pd.DataFrame({"c": c[on], "k": kk[on], "t": utc[rows][on]})
        axis.fold = fold.drop_duplicates(["c", "k"])
    return axis, choices


def make_axis(codes, times, first, step: Step, *, unit: Optional[str], tz):
    """The grid of every series, from its rows. `first` is each series' earliest time.

    Also returns each `Choice` made from the rows.
    """
    if step.kind in ("int", "fixed"):
        size = step.n if unit is None else step.n // UNIT_NANOS[unit]
        phase = _group_mode(codes, times % size, times, first.size)
        return _Even(phase, size), [Choice("phase", times % size != phase[codes], None)]
    assert unit is not None
    day = DAY_NANOS // UNIT_NANOS[unit]
    if tz is None:
        return _calendar(step, codes, times, times, day)
    return _zoned(step, codes, times, first, unit, tz)


def first_skipped(axis, c, k, t) -> Optional[int]:
    """First grid point `t` whose wall time isn't its slot, on an exact axis.

    Only a skipped wall time differs: it was shifted forward to an instant.
    """
    if not (isinstance(axis, _Zoned) and axis.exact):
        return None
    bad = np.flatnonzero(axis.wall(c, t) != axis.inner.point(c, k))
    return int(bad[0]) if bad.size else None


def first_off_anchor(
    points: np.ndarray, step: Step, axis, *, unit: Optional[str], tz
) -> Optional[int]:
    """Smallest series code whose first grid point `points` is off `step.anchor` (wall time).

    On a month-end anchor (ME, QE, YE) a series on day N < 31 is off it even
    when its first point is a month end.
    """
    if step.anchor is None or unit is None:
        return None
    wall = to_wall(points, unit, tz) if tz is not None else points
    uniq, inv = np.unique(wall, return_inverse=True)
    idx = pd.DatetimeIndex(uniq.astype(f"M8[{unit}]"))
    with warnings.catch_warnings():
        # some offsets (e.g. CustomBusinessDay) aren't vectorized; same result
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        # idx is on the anchor iff stepping back then forward lands on idx
        off = ((idx - step.anchor + step.anchor) != idx)[inv.ravel()]
    months = getattr(axis, "inner", axis)
    if isinstance(step.anchor, _MONTH_ENDS) and isinstance(months, _Months):
        off |= ~months.month_end & (months.dom < 31)
    return int(np.flatnonzero(off)[0]) if off.any() else None
