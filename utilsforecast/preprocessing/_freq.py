"""Frequency parsing into backend-neutral steps (private)."""

import re
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

StepKind = Literal["int", "fixed", "day", "month", "bday", "semimonth", "bhour"]

HOUR_NANOS = 3600 * 10**9
DAY_NANOS = 24 * HOUR_NANOS
I8 = np.iinfo(np.int64)
UNIT_NANOS = {"ns": 1, "us": 10**3, "ms": 10**6, "s": 10**9}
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
    # month: months (quarter 3n, year 12n) | bday: business days | semimonth: half-months
    # bhour: business hours
    n: int
    # only for anchored pandas freqs: W-*, MS, ME, QS-*, QE-*, YS-*, YE-*, SMS, SME, B, BH
    anchor: Optional[pd.offsets.BaseOffset] = None
    # bday, bhour and rolled month: numpy calendar (holidays/weekmask)
    cal: Optional[np.busdaycalendar] = None
    # polars compound with d/w parts: a fixed step only on a naive column
    naive_only: bool = False
    # business month/quarter/year begin or end: first or last business day of the month
    roll: Optional[Literal["first", "last"]] = None
    # semimonth: n half-months; day_of_month of the mid-month point, and whether it ends the month
    dom: int = 0
    end: bool = False
    # bhour: business hours (open, close) as nanoseconds since midnight
    window: Optional[tuple[int, int]] = None


def _positive(n: int, freq) -> int:
    if n <= 0:
        raise ValueError(f"freq must be positive, got {freq!r}.")
    return n


def _business_hour(offset, n: int, original) -> Step:
    def unsupported(why: str):
        return NotImplementedError(
            f"freq {original!r} is not supported by fill_gaps: {why}."
        )

    if len(offset.start) > 1:
        raise unsupported("it has several business-hour windows")
    open_, close = (
        (t.hour * 3600 + t.minute * 60 + t.second) * 10**9 + t.microsecond * 1000
        for t in (offset.start[0], offset.end[0])
    )
    if close <= open_:
        raise unsupported("its window is overnight")
    if open_ % HOUR_NANOS or close % HOUR_NANOS:
        raise unsupported("its window isn't whole hours")
    return Step("bhour", n, offset.base, np.busdaycalendar(), window=(open_, close))


def _parse_pandas(freq, original) -> Step:
    offset = to_offset(freq)
    n = _positive(offset.n, original)
    # only the business day/hour/month offsets have one, and it's a zero timedelta if unset
    if getattr(offset, "offset", None):
        raise NotImplementedError(
            f"freq {original!r} has an offset, which fill_gaps doesn't support."
        )
    # Day is a Tick subclass in some pandas versions, so check it first
    if isinstance(offset, _O.Day):
        return Step("day", n)
    if isinstance(offset, _O.Tick):
        return Step("fixed", offset.nanos)  # nanos already includes n
    # CustomBusinessHour subclasses BusinessHour
    if isinstance(offset, _O.CustomBusinessHour):
        raise NotImplementedError(f"freq {original!r} is not supported by fill_gaps.")
    if isinstance(offset, _O.BusinessHour):
        return _business_hour(offset, n, original)
    # CustomBusinessDay subclasses BusinessDay; its calendar carries holidays and weekmask
    if isinstance(offset, _O.BusinessDay):
        return Step(
            "bday",
            n,
            offset.base,
            getattr(offset, "calendar", None) or np.busdaycalendar(),
        )
    # SemiMonthBegin/End don't subclass any offset checked above, so none of them catches it first
    if isinstance(offset, (_O.SemiMonthBegin, _O.SemiMonthEnd)):
        return Step(
            "semimonth",
            n,
            offset.base,
            dom=offset.day_of_month,
            end=isinstance(offset, _O.SemiMonthEnd),
        )
    # business month, quarter and year begin/end: a month step on the first or last business day
    begin = (
        _O.BusinessMonthBegin,
        _O.BQuarterBegin,
        _O.BYearBegin,
        _O.CustomBusinessMonthBegin,
    )
    end = (_O.BusinessMonthEnd, _O.BQuarterEnd, _O.BYearEnd, _O.CustomBusinessMonthEnd)
    if isinstance(offset, begin + end):
        months = 3 if isinstance(offset, (_O.BQuarterBegin, _O.BQuarterEnd)) else 1
        if isinstance(offset, (_O.BYearBegin, _O.BYearEnd)):
            months = 12
        cal = getattr(offset, "calendar", None) or np.busdaycalendar()
        roll: Literal["first", "last"] = (
            "first" if isinstance(offset, begin) else "last"
        )
        return Step("month", months * n, offset.base, cal, roll=roll)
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
    if isinstance(freq, pd.offsets.BaseOffset):
        raise TypeError(
            f"freq {freq!r} is a pandas offset, which doesn't work with a polars "
            "frame. Use a polars interval string such as '1d' or '1mo', or an integer."
        )
    if not isinstance(freq, str):
        raise TypeError(
            f"freq must be a string or an integer, got {type(freq).__name__}."
        )
    if _POLARS_RE.match(freq) is None:
        raise NotImplementedError(f"freq {freq!r} is not supported by fill_gaps.")
    sign = -1 if freq.startswith("-") else 1
    parts = [(int(n), _POLARS_UNITS[u]) for n, u in _POLARS_PART.findall(freq)]
    if len(parts) == 1:
        n, (kind, mult) = parts[0]
        return Step(kind, _positive(sign * n, freq) * mult)
    # a compound interval is one fixed step if it has no mo/q/y part; d and w
    # are 24h and 7*24h, which is only right on a column without a time zone
    if any(kind == "month" for _, (kind, _) in parts):
        raise NotImplementedError(
            f"freq {freq!r} is not supported by fill_gaps: a compound interval "
            "can't combine mo, q or y with other units."
        )
    total = sum(
        n * (DAY_NANOS * mult if kind == "day" else mult) for n, (kind, mult) in parts
    )
    naive_only = any(kind == "day" for _, (kind, _) in parts)
    return Step("fixed", _positive(sign * total, freq), naive_only=naive_only)


def parse_freq(
    freq: Union[str, int, np.integer], backend: Literal["pandas", "polars"]
) -> Step:
    """Translate `freq` into a backend-neutral `Step`. Pure: never looks at data."""
    if isinstance(freq, (int, np.integer)):
        return Step("int", _positive(int(freq), freq))
    if backend == "polars":
        return _parse_polars(freq)
    return _parse_pandas(freq, freq)


def check_step_fits_unit(
    step: Step, unit: str, freq: Union[str, int], is_date: bool = False
) -> None:
    """Raise if a fixed step isn't a whole multiple of the datetime `unit`, or of a
    day on a Date column."""
    if step.kind != "fixed":
        return
    if step.n % UNIT_NANOS[unit]:
        name = next(
            (
                f"{step.n // v}{k}"
                for k, v in reversed(UNIT_NANOS.items())
                if step.n % v == 0
            ),
            f"{step.n}ns",
        )
        raise ValueError(
            f"freq step {name} is finer than the {unit!r} resolution of the time column."
        )
    if is_date and step.n % DAY_NANOS:
        raise ValueError(
            f"freq {freq!r} isn't a whole number of days but the time column has type Date."
        )
