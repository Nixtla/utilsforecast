import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from utilsforecast.preprocessing import fill_gaps
from utilsforecast.preprocessing._axes import (
    _group_max,
    _group_min,
    first_off_anchor,
    make_axis,
)
from utilsforecast.preprocessing._build import expand, k_range, place
from utilsforecast.preprocessing._freq import check_step_fits_unit, parse_freq


@pytest.mark.parametrize(
    "freq,backend,kind,n",
    [
        (3, "pandas", "int", 3),
        (np.int64(2), "polars", "int", 2),
        ("h", "pandas", "fixed", 3_600_000_000_000),
        ("24h", "polars", "fixed", 86_400_000_000_000),
        ("10min", "pandas", "fixed", 600_000_000_000),
        ("10m", "polars", "fixed", 600_000_000_000),
        ("1h30m", "polars", "fixed", 5_400_000_000_000),
        ("2m30s", "polars", "fixed", 150_000_000_000),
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
        ("1h1d", "polars"),
        ("1mo1h", "polars"),
        ("xyz", "pandas"),
    ],
)
def test_unsupported_freq(freq, backend):
    with pytest.raises(NotImplementedError, match=re.escape(freq)):
        parse_freq(freq, backend)


@pytest.mark.parametrize("freq", [0, -1, "0D", "0d", "-1d", "-1D"])
def test_non_positive_freq(freq):
    with pytest.raises(ValueError):
        parse_freq(freq, "polars" if freq in ("0d", "-1d") else "pandas")


def test_step_finer_than_unit():
    with pytest.raises(ValueError, match="ms"):
        check_step_fits_unit(parse_freq("1ms", "pandas"), "s")


def _to_int(v):
    return v if isinstance(v, int) else pd.Timestamp(v).value


def rows_to_arrays(rows):
    codes = np.array([c for c, _ in rows], dtype=np.int64)
    times = np.array([_to_int(t) for _, t in rows], dtype=np.int64)
    return codes, times


def _fmt(v, is_int, tz=None):
    if is_int:
        return int(v)
    if tz is not None:
        ts = pd.Timestamp(int(v), tz="UTC").tz_convert(tz)
        return ts.strftime("%Y-%m-%dT%H:%M") + ts.isoformat()[-6:]
    ts = pd.Timestamp(int(v))
    if ts == ts.normalize():
        return ts.strftime("%Y-%m-%d")
    if ts.second == 0 and ts.microsecond == 0 and ts.nanosecond == 0:
        return ts.strftime("%Y-%m-%d %H:%M")
    return str(ts)


def build_grid(codes, times, step, *, unit, tz, starts, ends):
    """Grid points of every series within its inclusive [starts, ends] bounds."""
    first = _group_min(codes, times, starts.size)
    axis = make_axis(codes, times, first, step, unit=unit, tz=tz)
    return expand(axis, *k_range(axis, starts, ends))[:2]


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
    return [(int(c), _fmt(t, is_int, tz)) for c, t in zip(gc, gt)]


def test_int_phase_and_bounds():
    assert g([(0, 1), (0, 5), (1, 2), (1, 6)], 2, start=[0, 0], end=[6, 6]) == [
        (0, 1),
        (0, 3),
        (0, 5),
        (1, 0),
        (1, 2),
        (1, 4),
        (1, 6),
    ]


def test_int8_near_max_no_overflow():
    assert g([(0, 125), (0, 127)], 1) == [(0, 125), (0, 126), (0, 127)]


def test_fixed_keeps_phase():
    assert g([(0, "2024-01-01 00:07"), (0, "2024-01-01 00:27")], "10min") == [
        (0, "2024-01-01 00:07"),
        (0, "2024-01-01 00:17"),
        (0, "2024-01-01 00:27"),
    ]


def test_day_time_of_day_from_most_rows():
    assert g(
        [(0, "2024-01-01 10:00"), (0, "2024-01-02 09:00"), (0, "2024-01-04 09:00")], "D"
    ) == [(0, "2024-01-02 09:00"), (0, "2024-01-03 09:00"), (0, "2024-01-04 09:00")]
    # 09:00 wins; Jan 1 09:00 is before the series' start (10:00), and the 10:00 row is off the grid (lost-row warning, Task 6)


def test_month_end_mode():
    assert g([(0, "2024-02-29"), (0, "2024-04-30")], "ME") == [
        (0, "2024-02-29"),
        (0, "2024-03-31"),
        (0, "2024-04-30"),
    ]


def test_month_day_28_not_month_end():
    assert g([(0, "2023-02-28"), (0, "2023-05-28")], "MS") == [
        (0, "2023-02-28"),
        (0, "2023-03-28"),
        (0, "2023-04-28"),
        (0, "2023-05-28"),
    ]


def test_month_clamp_not_cumulative():
    assert g([(0, "2024-01-30"), (0, "2024-03-30")], "MS") == [
        (0, "2024-01-30"),
        (0, "2024-02-29"),
        (0, "2024-03-30"),
    ]


def test_quarter_and_week():
    assert g([(0, "2023-11-01"), (0, "2024-05-01")], "QS-NOV") == [
        (0, "2023-11-01"),
        (0, "2024-02-01"),
        (0, "2024-05-01"),
    ]
    assert g([(0, "2024-01-01"), (0, "2024-01-15")], "W-SUN") == [
        (0, "2024-01-01"),
        (0, "2024-01-08"),
        (0, "2024-01-15"),
    ]


def test_bday_weekend_phase_rolls_forward():
    assert g([(0, "2024-01-06"), (0, "2024-01-09")], "B") == [
        (0, "2024-01-08"),
        (0, "2024-01-09"),
    ]


def test_bound_extends_backwards_in_phase():
    assert g(
        [(0, "2024-01-03 09:00")], "D", start=["2024-01-01"], end=["2024-01-03 23:59"]
    ) == [(0, "2024-01-01 09:00"), (0, "2024-01-02 09:00"), (0, "2024-01-03 09:00")]


def test_ns_precision_kept():
    assert g(
        [(0, "2024-01-01 00:00:00.000000001"), (0, "2024-01-03 00:00:00.000000001")],
        "D",
    )[-1] == (0, "2024-01-03 00:00:00.000000001")


def test_unsorted_rows_and_codes():
    rows = [(1, "2024-01-03"), (0, "2024-01-02"), (1, "2024-01-01"), (0, "2024-01-01")]
    assert g(rows, "D") == [
        (0, "2024-01-01"),
        (0, "2024-01-02"),
        (1, "2024-01-01"),
        (1, "2024-01-02"),
        (1, "2024-01-03"),
    ]


def test_single_row_and_empty_series_dropped():
    assert g(
        [(0, "2024-01-31"), (1, "2024-01-05")],
        "MS",
        start=["2024-01-01", "2024-03-06"],
        end=["2024-04-30", "2024-03-31"],
    ) == [(0, "2024-01-31"), (0, "2024-02-29"), (0, "2024-03-31"), (0, "2024-04-30")]


def test_santiago_skipped_midnight_first_row():
    assert g(
        [
            (0, "2024-09-08T01:00-03:00"),
            (0, "2024-09-09T00:00-03:00"),
            (0, "2024-09-11T00:00-03:00"),
        ],
        "D",
        tz="America/Santiago",
    ) == [
        (0, "2024-09-08T01:00-03:00"),
        (0, "2024-09-09T00:00-03:00"),
        (0, "2024-09-10T00:00-03:00"),
        (0, "2024-09-11T00:00-03:00"),
    ]


def test_repeated_wall_time_uses_data_occurrence():
    out = g(
        [
            (0, "2024-11-02T01:30-04:00"),
            (0, "2024-11-03T01:30-05:00"),
            (0, "2024-11-05T01:30-05:00"),
        ],
        "D",
        tz="America/New_York",
    )
    assert out[1] == (0, "2024-11-03T01:30-05:00")


def test_utc_clock_series_in_local_column():
    out = g(
        [(0, f"2024-03-{d:02d}T00:00+00:00") for d in (8, 9, 11, 12)],
        "D",
        tz="America/New_York",
    )
    assert [pd.Timestamp(ts) for _, ts in out] == [
        pd.Timestamp(f"2024-03-{d:02d}T00:00+00:00") for d in range(8, 13)
    ]


def test_mixed_clocks_per_series():
    local = [
        (
            0,
            f"2024-03-{d:02d}T00:00-05:00"
            if d < 10
            else f"2024-03-{d:02d}T00:00-04:00",
        )
        for d in (8, 9, 11)
    ]
    utc = [(1, f"2024-03-{d:02d}T00:00+00:00") for d in (8, 9, 11)]
    out = g(local + utc, "D", tz="America/New_York")
    assert (
        len([r for r in out if r[0] == 0]) == 4
        and len([r for r in out if r[0] == 1]) == 4
    )


def test_lord_howe_daily_0215_across_30min_skip():
    rows = [(0, "2024-10-05T02:15+10:30"), (0, "2024-10-07T02:15+11:00")]
    # pandas shift_forward moves the skipped 02:15 to 03:00+11:00, matching stored rows
    assert g(rows, "D", tz="Australia/Lord_Howe") == [
        (0, "2024-10-05T02:15+10:30"),
        (0, "2024-10-06T03:00+11:00"),
        (0, "2024-10-07T02:15+11:00"),
    ]


def test_24h_is_absolute_1d_is_wall():
    rows = [(0, "2024-03-09T00:00-05:00"), (0, "2024-03-11T00:00-04:00")]
    assert g(rows, "D", tz="America/New_York")[1] == (0, "2024-03-10T00:00-05:00")
    assert g(rows, "24h", tz="America/New_York")[1] == (0, "2024-03-10T00:00-05:00")
    assert len(g(rows, "D", tz="America/New_York")) == 3
    assert (
        len(g(rows, "24h", tz="America/New_York")) == 2
    )  # next 24h point is Mar 11 01:00-04:00, after the series' end


@pytest.mark.parametrize(
    "tz", [ZoneInfo("Asia/Tokyo"), timezone(timedelta(hours=9))]
)  # Review Focus 3
def test_tz_objects(tz):
    assert (
        len(
            g(
                [(0, "2024-01-01T00:00+09:00"), (0, "2024-01-03T00:00+09:00")],
                "D",
                tz=tz,
            )
        )
        == 3
    )


# shift-target rows must not vote in the time-of-day mode (spec rule 1)
def test_santiago_shifted_row_does_not_win_tie():
    assert g(
        [(0, "2024-09-08T01:00-03:00"), (0, "2024-09-09T00:00-03:00")],
        "D",
        tz="America/Santiago",
    ) == [(0, "2024-09-08T01:00-03:00"), (0, "2024-09-09T00:00-03:00")]


def test_santiago_shifted_row_does_not_set_phase_time():
    assert g(
        [(0, "2024-09-08T01:00-03:00"), (0, "2024-09-10T00:00-03:00")],
        "D",
        tz="America/Santiago",
    ) == [
        (0, "2024-09-08T01:00-03:00"),
        (0, "2024-09-09T00:00-03:00"),
        (0, "2024-09-10T00:00-03:00"),
    ]


def test_lord_howe_shifted_row_does_not_win_tie():
    assert g(
        [(0, "2024-10-06T03:00+11:00"), (0, "2024-10-08T02:15+11:00")],
        "D",
        tz="Australia/Lord_Howe",
    ) == [
        (0, "2024-10-06T03:00+11:00"),
        (0, "2024-10-07T02:15+11:00"),
        (0, "2024-10-08T02:15+11:00"),
    ]


def _first(rows):
    codes, times = rows_to_arrays(rows)
    return _group_min(codes, times, codes.max() + 1)


def test_off_anchor_detected():
    first = _first([(0, "2024-01-07"), (1, "2024-01-01")])  # Sun, Mon
    assert (
        first_off_anchor(first, parse_freq("W-SUN", "pandas"), unit="ns", tz=None) == 1
    )


def test_on_anchor_and_unanchored():
    first = _first([(0, "2024-01-01")])
    assert (
        first_off_anchor(first, parse_freq("MS", "pandas"), unit="ns", tz=None) is None
    )
    assert (
        first_off_anchor(first, parse_freq("1w", "polars"), unit="ns", tz=None) is None
    )


def test_off_anchor_uses_earliest_row_wall_time_smallest_code():
    # code 1: earliest row is Sun (on), later Mon ignored; codes 2 and 3 off, code 0 on
    rows = [
        (3, "2024-01-01"),
        (1, "2024-01-08"),
        (1, "2024-01-07"),
        (2, "2024-01-02"),
        (0, "2024-01-07"),
    ]
    assert (
        first_off_anchor(
            _first(rows), parse_freq("W-SUN", "pandas"), unit="ns", tz=None
        )
        == 2
    )
    # 2024-01-01 02:00 UTC is Sun 2023-12-31 21:00 in Bogota: on W-SUN in wall time
    first = _first([(0, "2024-01-01 02:00")])
    assert (
        first_off_anchor(
            first, parse_freq("W-SUN", "pandas"), unit="ns", tz="America/Bogota"
        )
        is None
    )


@pytest.mark.parametrize("freq", [2, "90min", "D", "2W", "MS", "ME", "QS", "2B"])
@pytest.mark.parametrize("tz", [None, "America/New_York", "Australia/Lord_Howe"])
@pytest.mark.parametrize("seed", range(5))
def test_place_matches_brute_force(freq, tz, seed):
    # rows on and off the grid, in any order, land on the grid row holding their exact time
    rng = np.random.default_rng(seed)
    is_int = isinstance(freq, int)
    if is_int and tz is not None:
        pytest.skip("integer times have no tz")
    span = 60 if is_int else 400 * 86_400 * 10**9
    origin = 0 if is_int else pd.Timestamp("2024-01-15").value
    noise = 1 if is_int else 1800 * 10**9
    codes = rng.integers(0, 4, 60)
    codes[:4] = np.arange(4)
    times = origin + rng.integers(0, span // noise, 60) * noise
    step = parse_freq(freq, "pandas")
    unit = None if is_int else "ns"
    first = _group_min(codes, times, 4)
    axis = make_axis(codes, times, first, step, unit=unit, tz=tz)
    k_lo, k_hi = k_range(axis, first, _group_max(codes, times, 4))
    grid_codes, grid_times, counts = expand(axis, k_lo, k_hi)
    # put some rows exactly on grid points
    on = rng.integers(0, grid_codes.size, 30)
    codes, times = np.r_[codes, grid_codes[on]], np.r_[times, grid_times[on]]
    src, lost, dup = place(axis, codes, times, k_lo, counts, grid_times)
    pairs = list(zip(codes.tolist(), times.tolist()))
    assert dup == (len(set(pairs)) < len(pairs))
    slot = {p: i for i, p in enumerate(zip(grid_codes.tolist(), grid_times.tolist()))}
    assert len(slot) == grid_codes.size  # grid points are unique
    assert sorted(slot) == list(slot)  # and sorted by (code, time)
    assert set(lost.tolist()) == {i for i, p in enumerate(pairs) if p not in slot}
    if not dup:
        expected = np.full(grid_codes.size, -1)
        for i, p in enumerate(pairs):
            if p in slot:
                expected[slot[p]] = i
        np.testing.assert_array_equal(src, expected)


@pytest.mark.parametrize(
    "freq,points",
    [
        ("h", ["2024-01-15 00:00", "2024-01-15 01:00", "2024-01-15 02:00"]),  # fixed
        ("D", ["2024-01-15", "2024-01-16", "2024-01-17"]),  # day
        ("ME", ["2024-01-15", "2024-02-15", "2024-03-15"]),  # month, on the 15th
        ("MS", ["2024-01-15", "2024-02-15", "2024-03-15"]),  # month, on the 15th
        ("B", ["2024-01-15", "2024-01-16", "2024-01-17"]),  # bday
    ],
)
def test_k_range_bounds_inclusive(freq, points):
    # a bound exactly on a grid point keeps it; 1 ns inside drops it, 1 ns outside keeps it
    codes, times = rows_to_arrays([(0, p) for p in points])
    pts = times.tolist()
    step = parse_freq(freq, "pandas")
    axis = make_axis(
        codes, times, _group_min(codes, times, 1), step, unit="ns", tz=None
    )

    def grid(lo, hi):
        k_lo, k_hi = k_range(axis, np.array([lo]), np.array([hi]))
        return expand(axis, k_lo, k_hi)[1].tolist()

    assert grid(pts[0], pts[-1]) == pts
    for i, p in enumerate(pts):
        assert grid(p, pts[-1]) == pts[i:]
        assert grid(p - 1, pts[-1]) == pts[i:]
        assert grid(p + 1, pts[-1]) == pts[i + 1 :]
        assert grid(pts[0], p) == pts[: i + 1]
        assert grid(pts[0], p + 1) == pts[: i + 1]
        assert grid(pts[0], p - 1) == pts[:i]


@pytest.mark.parametrize(
    "freq,tz,rows",
    [
        # Berlin 02:30 daily across both 2024 transitions (spring skip, autumn repeat)
        (
            "D",
            "Europe/Berlin",
            [
                "2024-03-29 02:30",
                "2024-03-30 02:30",
                "2024-10-25 02:30",
                "2024-10-26 02:30",
                "2024-10-28 02:30",
            ],
        ),
        # day-31 phase clamps in short months and comes back
        ("MS", None, ["2024-01-31", "2024-03-31", "2024-05-31"]),
    ],
)
def test_k_range_matches_filtering_the_grid(freq, tz, rows):
    # rule: a series keeps every grid point p with start <= p <= end, compared by instant
    ts = pd.DatetimeIndex(rows)
    ts = ts.tz_localize(tz).tz_convert("UTC") if tz else ts
    codes = np.zeros(len(rows), dtype=np.int64)
    times = ts.asi8.astype(np.int64)
    axis = make_axis(
        codes,
        times,
        _group_min(codes, times, 1),
        parse_freq(freq, "pandas"),
        unit="ns",
        tz=tz,
    )
    wide = (times[0] - 400 * 86_400 * 10**9, times[-1] + 400 * 86_400 * 10**9)
    full = expand(axis, *k_range(axis, np.array([wide[0]]), np.array([wide[1]])))[1]
    hour = 3_600 * 10**9
    for p in full.tolist():
        for d in (-hour, -1, 0, 1, hour):
            b = np.array([p + d])
            lo = expand(axis, *k_range(axis, b, np.array([wide[1]])))[1]
            hi = expand(axis, *k_range(axis, np.array([wide[0]]), b))[1]
            np.testing.assert_array_equal(lo, full[full >= b[0]])
            np.testing.assert_array_equal(hi, full[full <= b[0]])


def _fold_df():
    ds = pd.DatetimeIndex(
        ["2024-10-25 02:30", "2024-10-26 02:30", "2024-10-28 02:30", "2024-10-29 02:30"]
    ).tz_localize("Europe/Berlin")
    return pd.DataFrame({"unique_id": 0, "ds": ds, "y": range(4)})


def _utc(frame, polars):
    ds = frame["ds"].to_list() if polars else frame["ds"].tolist()
    return [pd.Timestamp(x).tz_convert("UTC").strftime("%m-%d %H:%M") for x in ds]


@pytest.mark.parametrize("polars", [False, True])
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # the 10-27 point is 00:30 UTC; a bound at 01:15 UTC (02:15+01:00) is after it
        (
            dict(start=pd.Timestamp("2024-10-27 01:15", tz="UTC"), end="per_serie"),
            ["10-28 01:30", "10-29 01:30"],
        ),
        (
            dict(start="per_serie", end=pd.Timestamp("2024-10-27 01:15", tz="UTC")),
            ["10-25 00:30", "10-26 00:30", "10-27 00:30"],
        ),
        (
            dict(start="per_serie", end=datetime(2024, 10, 27, 2, 15, fold=1)),
            ["10-25 00:30", "10-26 00:30", "10-27 00:30"],
        ),
    ],
)
def test_fill_gaps_bound_in_repeated_hour(polars, kwargs, expected):
    df = _fold_df()
    freq = "D"
    if polars:
        import polars as pl

        df, freq = pl.from_pandas(df), "1d"
        kwargs = {
            k: (v.to_pydatetime() if isinstance(v, pd.Timestamp) else v)
            for k, v in kwargs.items()
        }
    with pytest.warns(UserWarning, match="outside start/end"):
        out = fill_gaps(df, freq=freq, **kwargs)
    assert _utc(out, polars) == expected


def test_fill_gaps_global_end_in_repeated_hour():
    # another series ends at 02:15+01:00 on the fall-back day; series 0 keeps its 10-27 point
    df = _fold_df().iloc[:2]
    ds2 = (
        pd.DatetimeIndex(["2024-10-26 02:15"])
        .tz_localize("Europe/Berlin")
        .append(
            pd.DatetimeIndex([pd.Timestamp("2024-10-27 01:15", tz="UTC")]).tz_convert(
                "Europe/Berlin"
            )
        )
    )
    df = pd.concat([df, pd.DataFrame({"unique_id": 1, "ds": ds2, "y": [9, 9]})])
    out = fill_gaps(df, freq="D", end="global")
    got = out[out.unique_id == 0]
    assert _utc(got, False) == ["10-25 00:30", "10-26 00:30", "10-27 00:30"]
