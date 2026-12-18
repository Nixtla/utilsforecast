"""Grid construction from an axis: ranges, expansion and row placement (private)."""

import numpy as np
import pandas as pd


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
    """Grid points sorted by (series, time): their series, k and time, and the number of points per series."""
    counts = np.maximum(k_hi - k_lo + 1, 0)
    codes = np.repeat(np.arange(counts.size), counts)
    k = np.arange(codes.size) + (k_lo - (np.cumsum(counts) - counts))[codes]
    return codes, k, axis.point(codes, k), counts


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
