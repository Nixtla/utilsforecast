import re

import numpy as np
import pandas as pd
import pytest

from utilsforecast._grid import build_grid, check_step_fits_unit, parse_freq


@pytest.mark.parametrize(
    "freq,backend,kind,n",
    [
        (3, "pandas", "int", 3),
        (np.int64(2), "polars", "int", 2),
        ("h", "pandas", "fixed", 3_600_000_000_000),
        ("24h", "polars", "fixed", 86_400_000_000_000),
        ("10min", "pandas", "fixed", 600_000_000_000),
        ("10m", "polars", "fixed", 600_000_000_000),
        ("D", "pandas", "day", 1),
        ("1d", "polars", "day", 1),
        ("W-SUN", "pandas", "day", 7),
        ("2w", "polars", "day", 14),
        ("MS", "pandas", "month", 1),
        ("3MS", "pandas", "month", 3),
        ("ME", "pandas", "month", 1),
        ("QS-NOV", "pandas", "month", 3),
        ("2QS", "pandas", "month", 6),
        ("1q", "polars", "month", 3),
        ("YS", "pandas", "month", 12),
        ("YE-FEB", "pandas", "month", 12),
        ("1y", "polars", "month", 12),
        ("B", "pandas", "bday", 1),
        ("2B", "pandas", "bday", 2),
        ("C", "pandas", "bday", 1),
    ],
)
def test_parse_freq(freq, backend, kind, n):
    step = parse_freq(freq, backend)
    assert (step.kind, step.n) == (kind, n)


def test_anchor_only_for_anchored_pandas():
    assert parse_freq("W-SUN", "pandas").anchor is not None
    assert parse_freq("D", "pandas").anchor is None
    assert parse_freq("1w", "polars").anchor is None


@pytest.mark.parametrize(
    "freq,backend",
    [
        ("SMS", "pandas"),
        ("SME", "pandas"),
        ("BMS", "pandas"),
        ("BME", "pandas"),
        ("BQS", "pandas"),
        ("BYS", "pandas"),
        ("bh", "pandas"),
        ("WOM-1MON", "pandas"),
        ("1d12h", "polars"),
    ],
)
def test_unsupported_freq(freq, backend):
    with pytest.raises(NotImplementedError, match=re.escape(freq)):
        parse_freq(freq, backend)


@pytest.mark.parametrize("freq", [0, -1, "0D", "0d"])
def test_non_positive_freq(freq):
    with pytest.raises(ValueError):
        parse_freq(freq, "polars" if freq == "0d" else "pandas")


def test_step_finer_than_unit():
    with pytest.raises(ValueError, match="ms"):
        check_step_fits_unit(parse_freq("1ms", "pandas"), "s")


def _to_int(v):
    return v if isinstance(v, int) else pd.Timestamp(v).value


def rows_to_arrays(rows):
    codes = np.array([c for c, _ in rows], dtype=np.int64)
    times = np.array([_to_int(t) for _, t in rows], dtype=np.int64)
    return codes, times


def _fmt(v, is_int):
    if is_int:
        return int(v)
    ts = pd.Timestamp(int(v))
    if ts == ts.normalize():
        return ts.strftime("%Y-%m-%d")
    if ts.second == 0 and ts.microsecond == 0 and ts.nanosecond == 0:
        return ts.strftime("%Y-%m-%d %H:%M")
    return str(ts)


def g(rows, freq, start=None, end=None, tz=None):
    codes, times = rows_to_arrays(rows)
    is_int = isinstance(rows[0][1], int)
    k = codes.max() + 1
    starts = np.array([times[codes == c].min() for c in range(k)], dtype=np.int64)
    ends = np.array([times[codes == c].max() for c in range(k)], dtype=np.int64)
    if start is not None:
        starts = np.array([_to_int(v) for v in start], dtype=np.int64)
    if end is not None:
        ends = np.array([_to_int(v) for v in end], dtype=np.int64)
    gc, gt = build_grid(
        codes,
        times,
        parse_freq(freq, "pandas"),
        unit=None if is_int else "ns",
        tz=tz,
        starts=starts,
        ends=ends,
    )
    return [(int(c), _fmt(t, is_int)) for c, t in zip(gc, gt)]


def test_int_phase_and_bounds():
    assert g([(0, 1), (0, 5), (1, 2), (1, 6)], 2, start=[0, 0], end=[6, 6]) == \
        [(0, 1), (0, 3), (0, 5), (1, 0), (1, 2), (1, 4), (1, 6)]


def test_int8_near_max_no_overflow():
    assert g([(0, 125), (0, 127)], 1) == [(0, 125), (0, 126), (0, 127)]


def test_fixed_keeps_phase():
    assert g([(0, "2024-01-01 00:07"), (0, "2024-01-01 00:27")], "10min") == \
        [(0, "2024-01-01 00:07"), (0, "2024-01-01 00:17"), (0, "2024-01-01 00:27")]


def test_day_time_of_day_from_most_rows():
    assert g([(0, "2024-01-01 10:00"), (0, "2024-01-02 09:00"), (0, "2024-01-04 09:00")], "D") == \
        [(0, "2024-01-02 09:00"), (0, "2024-01-03 09:00"), (0, "2024-01-04 09:00")]
    # 09:00 wins; Jan 1 09:00 is before the series' start (10:00), and the 10:00 row is off the grid (lost-row warning, Task 6)


def test_month_end_mode():
    assert g([(0, "2024-02-29"), (0, "2024-04-30")], "ME") == [(0, "2024-02-29"), (0, "2024-03-31"), (0, "2024-04-30")]


def test_month_day_28_not_month_end():
    assert g([(0, "2023-02-28"), (0, "2023-05-28")], "MS") == \
        [(0, "2023-02-28"), (0, "2023-03-28"), (0, "2023-04-28"), (0, "2023-05-28")]


def test_month_clamp_not_cumulative():
    assert g([(0, "2024-01-30"), (0, "2024-03-30")], "MS") == [(0, "2024-01-30"), (0, "2024-02-29"), (0, "2024-03-30")]


def test_quarter_and_week():
    assert g([(0, "2023-11-01"), (0, "2024-05-01")], "QS-NOV") == [(0, "2023-11-01"), (0, "2024-02-01"), (0, "2024-05-01")]
    assert g([(0, "2024-01-01"), (0, "2024-01-15")], "W-SUN") == [(0, "2024-01-01"), (0, "2024-01-08"), (0, "2024-01-15")]


def test_bday_weekend_phase_rolls_forward():
    assert g([(0, "2024-01-06"), (0, "2024-01-09")], "B") == [(0, "2024-01-08"), (0, "2024-01-09")]


def test_bound_extends_backwards_in_phase():
    assert g([(0, "2024-01-03 09:00")], "D", start=["2024-01-01"], end=["2024-01-03 23:59"]) == \
        [(0, "2024-01-01 09:00"), (0, "2024-01-02 09:00"), (0, "2024-01-03 09:00")]


def test_ns_precision_kept():
    assert g([(0, "2024-01-01 00:00:00.000000001"), (0, "2024-01-03 00:00:00.000000001")], "D")[-1] == \
        (0, "2024-01-03 00:00:00.000000001")


def test_unsorted_rows_and_codes():
    rows = [(1, "2024-01-03"), (0, "2024-01-02"), (1, "2024-01-01"), (0, "2024-01-01")]
    assert g(rows, "D") == [
        (0, "2024-01-01"), (0, "2024-01-02"),
        (1, "2024-01-01"), (1, "2024-01-02"), (1, "2024-01-03"),
    ]


def test_single_row_and_empty_series_dropped():
    assert g([(0, "2024-01-31"), (1, "2024-01-05")], "MS", start=["2024-01-01", "2024-03-06"], end=["2024-04-30", "2024-03-31"]) == \
        [(0, "2024-01-31"), (0, "2024-02-29"), (0, "2024-03-31"), (0, "2024-04-30")]
