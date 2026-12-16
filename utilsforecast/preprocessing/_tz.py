"""Wall time <-> instant conversion on timezone-aware columns (private)."""

import numpy as np
import pandas as pd

from ._freq import DAY_NANOS, UNIT_NANOS


def per_distinct(fn, values: np.ndarray):
    """`fn(values)`, computed once per distinct value.

    Calendar and tz conversions are slow, and series share most of their times.
    """
    lo, hi = (int(values.min()), int(values.max())) if values.size else (0, -1)
    if hi - lo < values.size:
        # a dense range (days, months): index into it instead of hashing
        inv, uniq = values - lo, np.arange(lo, hi + 1)
    else:
        inv, uniq = pd.factorize(values)
    out = fn(uniq)
    return tuple(o[inv] for o in out) if isinstance(out, tuple) else out[inv]


def to_wall(times: np.ndarray, unit: str, tz) -> np.ndarray:
    """UTC instants -> wall times in `tz`."""

    def convert(uniq):
        idx = pd.DatetimeIndex(uniq.astype(f"M8[{unit}]")).tz_localize("UTC")
        return idx.tz_convert(tz).tz_localize(None).asi8

    return per_distinct(convert, times)


def to_instants(wall: np.ndarray, unit: str, tz) -> tuple[np.ndarray, np.ndarray]:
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

    return per_distinct(localize, wall)


def shift_targets(utc: np.ndarray, local: np.ndarray, unit: str, tz) -> np.ndarray:
    """Instants sitting where shift_forward puts the skipped wall times of their date.

    pandas sends every skipped time of one gap to the same instant, so localize
    the gap's first (skipped) wall time. Only dates with a forward gap are
    searched; the transition is found by bisection on UTC offsets.
    """
    day = DAY_NANOS // UNIT_NANOS[unit]
    d0 = local - local % day
    lo = to_instants(d0, unit, tz)[0]
    gap = np.flatnonzero(to_instants(d0 + day, unit, tz)[0] - lo < day)
    out = np.zeros(utc.size, dtype=bool)
    if gap.size == 0:
        return out
    # a day before the date's start is still on the old offset; hi is on the new one
    a, b = lo[gap] - day, lo[gap] + day
    new_offset = to_wall(b, unit, tz) - b
    while (b - a > 1).any():
        m = a + (b - a) // 2
        after = to_wall(m, unit, tz) - m == new_offset
        a, b = np.where(after, a, m), np.where(after, m, b)
    # `a` is the last instant on the old offset; one unit later on its wall is skipped
    landing = to_instants(to_wall(a, unit, tz) + 1, unit, tz)[0]
    out[gap] = utc[gap] == landing
    return out
