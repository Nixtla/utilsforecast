"""Parsing and resolution of the `start` and `end` bounds (private)."""

import re
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from ._freq import DAY_NANOS, I8, UNIT_NANOS
from ._tz import to_instants

_FULL_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _to_unit(value: int, src: str, dst: str, ceil: bool) -> int:
    """Convert an epoch value between units, rounding inexact ones as asked."""
    a, b = UNIT_NANOS[src], UNIT_NANOS[dst]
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
        if isinstance(bound, np.datetime64):
            whole_day = np.datetime_data(bound)[0] == "D"
        else:
            whole_day = not isinstance(bound, datetime)
    else:
        raise ValueError(
            f"Time column has a datetime type but `{which}` is {bound!r}. `{which}` "
            "must be 'per_serie', 'global', a string, date or datetime."
        )
    ts = pd.Timestamp(bound)
    is_start = which == "start"

    def checked(value: int) -> int:
        # int64 min is NaT; no clamping, like integer bounds
        if not I8.min < value <= I8.max:
            raise ValueError(
                f"`{which}` {bound!r} is outside the range of the time column's "
                f"type datetime[{unit}]."
            )
        return value

    if ts.tz is not None:
        if tz is None:
            raise ValueError(
                f"`{which}` {bound!r} is timezone-aware but the time column has no timezone."
            )
        ts = ts.tz_convert("UTC").tz_localize(None)
        return checked(
            _to_unit(int(ts.asm8.view(np.int64)), ts.unit, unit, ceil=is_start)
        )
    wall = _to_unit(int(ts.asm8.view(np.int64)), ts.unit, unit, ceil=is_start)
    if whole_day and not is_start:
        wall += DAY_NANOS // UNIT_NANOS[unit] - 1
    wall = checked(wall)
    if tz is None:
        return wall
    # a skipped wall time moves forward; a repeated one is the first occurrence,
    # the second for fold=1, and a whole-day end covers both
    first, second = to_instants(np.array([wall]), unit, tz)
    later = (whole_day and not is_start) or (not whole_day and ts.fold == 1)
    return int((second if later else first)[0])


def resolve_bound(
    bound, which: str, edge: np.ndarray, *, unit: Optional[str], tz
) -> np.ndarray:
    """Inclusive int64 bound per series; `edge` is each series' first or last time."""
    if isinstance(bound, str) and bound == "per_serie":
        return edge
    if isinstance(bound, str) and bound == "global":
        return np.full(edge.size, edge.min() if which == "start" else edge.max())
    return np.full(edge.size, _bound_to_i8(bound, which, unit=unit, tz=tz))


def check_int_bounds(times, start, end, starts, ends) -> None:
    """Raise if a resolved bound is outside the range of an integer time column."""
    # the grid stays within the bounds, so in-range bounds can't overflow
    dtype = np.asarray(times.head(0).to_numpy()).dtype
    info = np.iinfo(dtype)
    for which, bound, resolved in (("start", start, starts), ("end", end, ends)):
        if not info.min <= resolved[0] <= min(info.max, I8.max):
            raise ValueError(
                f"`{which}` {bound!r} is outside the range of the time "
                f"column's type {dtype}."
            )
