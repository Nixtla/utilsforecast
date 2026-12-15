"""Expected-behavior corpus for utilsforecast.preprocessing.fill_gaps.

Each case states what fill_gaps SHOULD return per the redesign spec, independently
of how the current implementation behaves. No xfail marks: a red case is a real gap.
A case is skipped only when its freq is None for a backend (not expressible).

Run: uv run pytest tests/test_fill_gaps_contract.py -q --no-cov -p no:cacheprovider
"""

import re
import warnings
from datetime import date, datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from utilsforecast.preprocessing import fill_gaps

BACKENDS = ["pandas", "polars"]


# ---------------------------------------------------------------- helpers
def make(backend, rows, tz=None, unit=None, int_dtype=None, extra=None):
    """rows: list of (uid, ds). y is 0.0, 1.0, ... in row order."""
    uids = [r[0] for r in rows]
    ds = [r[1] for r in rows]
    if ds and isinstance(ds[0], str):
        ds = pd.to_datetime(ds, format="ISO8601")
        if tz is not None:
            ds = ds.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward")
        if unit is not None:
            ds = ds.as_unit(unit)
    elif not ds:
        ds = pd.DatetimeIndex([], tz=tz)
    else:
        ds = np.array(ds, dtype=int_dtype or np.int64)
    df = pd.DataFrame({"unique_id": uids, "ds": ds, "y": np.arange(len(rows), dtype=float)})
    for k, v in (extra or {}).items():
        df[k] = v
    return df if backend == "pandas" else pl.from_pandas(df)


def to_rows(res):
    if isinstance(res, pl.DataFrame):
        res = res.to_pandas()
    out = []
    for uid, ds, y in zip(res["unique_id"], res["ds"], res["y"]):
        out.append((uid, ds, None if pd.isna(y) else float(y)))
    return out


def norm_expected(expected, tz=None):
    out = []
    for uid, ds, y in expected:
        if isinstance(ds, str):
            ts = pd.Timestamp(ds)
            if tz is not None:
                ts = ts.tz_convert(tz) if ts.tz is not None else ts.tz_localize(tz)
            ds = ts
        out.append((uid, ds, y))
    return out


LOST = "lost"
DUP_MSG = "Series contain duplicate timestamps. Each (`unique_id`, `ds`) pair must be unique."


def run(backend, df, freqs, expect_lost=False, **kw):
    pd_freq, pl_freq = freqs if isinstance(freqs, tuple) else (freqs, freqs)
    freq = pd_freq if backend == "pandas" else pl_freq
    if freq is None:
        pytest.skip(f"frequency not expressible on {backend}")
    if expect_lost:
        with warnings.catch_warnings():
            # an off-anchor phase also warns; only the lost-row warning is asserted here
            warnings.filterwarnings("ignore", message=".*anchor.*")
            with pytest.warns(UserWarning, match=LOST):
                return fill_gaps(df, freq=freq, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fill_gaps(df, freq=freq, **kw)


# ---------------------------------------------------------------- grid cases
# (id, rows, freqs (pandas, polars), kwargs, tz, expected rows)
GRID = [
    # --- plain cases that must keep working
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-01-03")], ("D", "1d"), {}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-01-02", None), ("a", "2024-01-03", 1.0)], id="daily_gap"),
    pytest.param(None, [("a", 1), ("a", 3)], (1, 1), {}, None,
                 [("a", 1, 0.0), ("a", 2, None), ("a", 3, 1.0)], id="int_gap"),
    pytest.param(None, [("a", -3), ("a", 0)], (1, 1), {}, None,
                 [("a", -3, 0.0), ("a", -2, None), ("a", -1, None), ("a", 0, 1.0)], id="int_negative"),
    pytest.param(None, [("a", "2024-01-01")], ("D", "1d"), {}, None,
                 [("a", "2024-01-01", 0.0)], id="single_row"),
    pytest.param(None, [("a", "2024-01-01")], ("D", "1d"), {"end": "2024-01-03"}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-01-02", None), ("a", "2024-01-03", None)], id="single_row_explicit_end"),
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-03-01")], ("MS", "1mo"), {}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-02-01", None), ("a", "2024-03-01", 1.0)], id="MS"),
    pytest.param(None, [("a", "2024-01-31"), ("a", "2024-02-29"), ("a", "2024-04-30")], ("ME", "1mo"), {}, None,
                 [("a", "2024-01-31", 0.0), ("a", "2024-02-29", 1.0), ("a", "2024-03-31", None), ("a", "2024-04-30", 2.0)], id="ME_from_jan31"),
    pytest.param(None, [("a", "2023-11-01"), ("a", "2024-05-01")], ("QS-NOV", "1q"), {}, None,
                 [("a", "2023-11-01", 0.0), ("a", "2024-02-01", None), ("a", "2024-05-01", 1.0)], id="QS-NOV"),
    pytest.param(None, [("a", "2020-01-01"), ("a", "2021-01-01")], ("2QS", "2q"), {}, None,
                 [("a", "2020-01-01", 0.0), ("a", "2020-07-01", None), ("a", "2021-01-01", 1.0)], id="2QS"),
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-07-01")], ("3MS", "3mo"), {}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-04-01", None), ("a", "2024-07-01", 1.0)], id="3MS"),
    pytest.param(None, [("a", "2024-01-01 01:00"), ("a", "2024-01-01 05:00")], ("2h", "2h"), {}, None,
                 [("a", "2024-01-01 01:00", 0.0), ("a", "2024-01-01 03:00", None), ("a", "2024-01-01 05:00", 1.0)], id="2h_odd_phase"),
    pytest.param(None, [("a", "2024-01-02"), ("a", "2024-01-16")], ("W-TUE", "1w"), {}, None,
                 [("a", "2024-01-02", 0.0), ("a", "2024-01-09", None), ("a", "2024-01-16", 1.0)], id="W-TUE_on_tuesdays"),
    pytest.param(None, [("a", "2024-01-05"), ("a", "2024-01-09")], ("B", None), {}, None,
                 [("a", "2024-01-05", 0.0), ("a", "2024-01-08", None), ("a", "2024-01-09", 1.0)], id="B_skips_weekend"),
    pytest.param(None, [("a", "2024-01-01 00:07"), ("a", "2024-01-01 00:27")], ("10min", "10m"), {}, None,
                 [("a", "2024-01-01 00:07", 0.0), ("a", "2024-01-01 00:17", None), ("a", "2024-01-01 00:27", 1.0)], id="10min_at_07"),
    # --- tz / DST that must keep working
    pytest.param(None, [("a", "2024-03-10 00:00"), ("a", "2024-03-10 01:00"), ("a", "2024-03-10 04:00")], ("h", "1h"), {}, "America/New_York",
                 [("a", "2024-03-10T00:00-05:00", 0.0), ("a", "2024-03-10T01:00-05:00", 1.0), ("a", "2024-03-10T03:00-04:00", None), ("a", "2024-03-10T04:00-04:00", 2.0)], id="hourly_spring_forward"),
    pytest.param(None, [("a", "2024-01-01 00:00"), ("a", "2024-01-01 02:00")], ("h", "1h"), {}, "Asia/Kolkata",
                 [("a", "2024-01-01T00:00+05:30", 0.0), ("a", "2024-01-01T01:00+05:30", None), ("a", "2024-01-01T02:00+05:30", 1.0)], id="hourly_kolkata"),
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-02-01"), ("a", "2024-04-01")], ("MS", "1mo"), {}, "America/New_York",
                 [("a", "2024-01-01T00:00-05:00", 0.0), ("a", "2024-02-01T00:00-05:00", 1.0), ("a", "2024-03-01T00:00-05:00", None), ("a", "2024-04-01T00:00-04:00", 2.0)], id="MS_tz_across_dst"),
    pytest.param(None, [("a", "2024-11-03T01:00-05:00"), ("a", "2024-11-03T03:00-05:00")], ("h", "1h"), {"start": "2024-11-03T01:00"}, "America/New_York",
                 [("a", "2024-11-03T01:00-04:00", None), ("a", "2024-11-03T01:00-05:00", 0.0), ("a", "2024-11-03T02:00-05:00", None), ("a", "2024-11-03T03:00-05:00", 1.0)], id="ambiguous_naive_start_is_first_occurrence"),
    # --- BUGS: phase not preserved on pandas (#329, open; PR #369)
    pytest.param(None, [("a", "2024-01-01 09:00"), ("a", "2024-01-03 09:00")], ("D", "1d"), {}, None,
                 [("a", "2024-01-01 09:00", 0.0), ("a", "2024-01-02 09:00", None), ("a", "2024-01-03 09:00", 1.0)], id="bug329_daily_at_0900"),
    pytest.param(None, [("a", "2024-01-01 00:30"), ("a", "2024-01-01 02:30")], ("h", "1h"), {}, None,
                 [("a", "2024-01-01 00:30", 0.0), ("a", "2024-01-01 01:30", None), ("a", "2024-01-01 02:30", 1.0)], id="bug329_hourly_at_30"),
    pytest.param(None, [("a", "2024-01-01 00:00:07"), ("a", "2024-01-01 00:02:07")], ("min", "1m"), {}, None,
                 [("a", "2024-01-01 00:00:07", 0.0), ("a", "2024-01-01 00:01:07", None), ("a", "2024-01-01 00:02:07", 1.0)], id="new_minutely_at_07s"),
    pytest.param(None, [("a", "2024-01-05 09:00"), ("a", "2024-01-09 09:00")], ("B", None), {}, None,
                 [("a", "2024-01-05 09:00", 0.0), ("a", "2024-01-08 09:00", None), ("a", "2024-01-09 09:00", 1.0)], id="new_B_at_0900"),
    pytest.param(None, [("a", "2024-01-01 09:00"), ("a", "2024-01-03 09:00"), ("b", "2024-01-01"), ("b", "2024-01-03")], ("D", "1d"), {}, None,
                 [("a", "2024-01-01 09:00", 0.0), ("a", "2024-01-02 09:00", None), ("a", "2024-01-03 09:00", 1.0),
                  ("b", "2024-01-01", 2.0), ("b", "2024-01-02", None), ("b", "2024-01-03", 3.0)], id="bug329_two_phases"),
    pytest.param(None, [("a", "2024-03-08 09:00"), ("a", "2024-03-10 09:00"), ("a", "2024-03-11 09:00")], ("D", "1d"), {}, "America/New_York",
                 [("a", "2024-03-08T09:00-05:00", 0.0), ("a", "2024-03-09T09:00-05:00", None), ("a", "2024-03-10T09:00-04:00", 1.0), ("a", "2024-03-11T09:00-04:00", 2.0)], id="bug329_daily_0900_tz_across_dst"),
    pytest.param(None, [("a", "2024-01-01T00:00-05:00"), ("a", "2024-01-03T00:00-05:00"), ("b", "2024-01-01T00:00Z"), ("b", "2024-01-03T00:00Z")], ("D", "1d"), {}, "America/New_York",
                 [("a", "2024-01-01T00:00-05:00", 0.0), ("a", "2024-01-02T00:00-05:00", None), ("a", "2024-01-03T00:00-05:00", 1.0),
                  ("b", "2024-01-01T00:00Z", 2.0), ("b", "2024-01-02T00:00Z", None), ("b", "2024-01-03T00:00Z", 3.0)], id="new_series_local_vs_utc_midnights"),
    pytest.param(None, [("a", "2024-01-01T00:00:00.0000005"), ("a", "2024-01-03T00:00:00.0000005")], ("D", "1d"), {}, None,
                 [("a", "2024-01-01T00:00:00.0000005", 0.0), ("a", "2024-01-02T00:00:00.0000005", None), ("a", "2024-01-03T00:00:00.0000005", 1.0)], id="new_ns_phase_global_end_truncated_pl"),
    pytest.param(None, [("a", "2024-01-01T00:00:00.000000001"), ("a", "2024-01-01T00:00:00.000000003")], ("ns", "1ns"), {}, None,
                 [("a", "2024-01-01T00:00:00.000000001", 0.0), ("a", "2024-01-01T00:00:00.000000002", None), ("a", "2024-01-01T00:00:00.000000003", 1.0)], id="new_ns_freq_pl_null_row"),
    # --- BUGS: DST skipped wall time on daily+ grids (#375 polars; #329 case 4 pandas)
    pytest.param(None, [("a", "2024-09-06"), ("a", "2024-09-08"), ("a", "2024-09-09")], ("D", "1d"), {}, "America/Santiago",
                 [("a", "2024-09-06T00:00-04:00", 0.0), ("a", "2024-09-07T00:00-04:00", None), ("a", "2024-09-08T01:00-03:00", 1.0), ("a", "2024-09-09T00:00-03:00", 2.0)], id="bug375_santiago_skipped_midnight"),
    pytest.param(None, [("a", "2024-10-04 02:15"), ("a", "2024-10-06 02:15"), ("a", "2024-10-07 02:15")], ("D", "1d"), {}, "Australia/Lord_Howe",
                 [("a", "2024-10-04T02:15+10:30", 0.0), ("a", "2024-10-05T02:15+10:30", None), ("a", "2024-10-06T03:00+11:00", 1.0), ("a", "2024-10-07T02:15+11:00", 2.0)], id="new_lord_howe_0215_daily_skip"),
    # --- BUGS: polars month arithmetic from a short month end (new)
    pytest.param(None, [("a", "2024-02-29"), ("a", "2024-03-31"), ("a", "2024-05-31")], ("ME", "1mo"), {}, None,
                 [("a", "2024-02-29", 0.0), ("a", "2024-03-31", 1.0), ("a", "2024-04-30", None), ("a", "2024-05-31", 2.0)], id="new_ME_from_feb29"),
    pytest.param(None, [("a", "2023-11-30"), ("a", "2024-05-31")], ("QE-NOV", "1q"), {}, None,
                 [("a", "2023-11-30", 0.0), ("a", "2024-02-29", None), ("a", "2024-05-31", 1.0)], id="new_QE-NOV_from_nov30"),
    pytest.param(None, [("a", "2023-02-28"), ("a", "2024-02-29"), ("a", "2026-02-28")], ("YE-FEB", "1y"), {}, None,
                 [("a", "2023-02-28", 0.0), ("a", "2024-02-29", 1.0), ("a", "2025-02-28", None), ("a", "2026-02-28", 2.0)], id="new_YE-FEB_leap"),
    # --- BUGS: integer grids (PR #352 polars, new overflow)
    pytest.param(None, [("a", 0), ("a", 6), ("b", 1), ("b", 3)], (2, 2), {}, None,
                 [("a", 0, 0.0), ("a", 2, None), ("a", 4, None), ("a", 6, 1.0), ("b", 1, 2.0), ("b", 3, 3.0), ("b", 5, None)], id="pr352_int_step2_global_end"),
    pytest.param(None, [("a", 0), ("a", 6), ("b", 1), ("b", 3)], (2, 2), {"end": 8}, None,
                 [("a", 0, 0.0), ("a", 2, None), ("a", 4, None), ("a", 6, 1.0), ("a", 8, None), ("b", 1, 2.0), ("b", 3, 3.0), ("b", 5, None), ("b", 7, None)], id="pr352_int_step2_explicit_end"),
    pytest.param("int8", [("a", 125), ("a", 127)], (1, 1), {}, None,
                 [("a", 125, 0.0), ("a", 126, None), ("a", 127, 1.0)], id="new_int8_at_max_pl"),
    pytest.param("uint8", [("a", 253), ("a", 255)], (1, 1), {}, None,
                 [("a", 253, 0.0), ("a", 254, None), ("a", 255, 1.0)], id="new_uint8_at_max_pl"),
    # --- UNDEFINED: anchor enforcement (does freq's anchor override the data's phase?)
    pytest.param(None, [("a", "2024-01-15"), ("a", "2024-03-15")], ("MS", "1mo"), {}, None,
                 [("a", "2024-01-15", 0.0), ("a", "2024-02-15", None), ("a", "2024-03-15", 1.0)], id="anchor_MS_mid_month"),
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-01-15")], ("W", "1w"), {}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-01-08", None), ("a", "2024-01-15", 1.0)], id="anchor_W-SUN_on_mondays"),
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-03-01")], ("ME", "1mo"), {}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-02-01", None), ("a", "2024-03-01", 1.0)], id="anchor_ME_on_month_starts"),
    pytest.param(None, [("a", "2024-01-31"), ("a", "2024-03-31"), ("b", "2024-01-01"), ("b", "2024-03-01")], ("ME", "1mo"), {}, None,
                 [("a", "2024-01-31", 0.0), ("a", "2024-02-29", None), ("a", "2024-03-31", 1.0),
                  ("b", "2024-01-01", 2.0), ("b", "2024-02-01", None), ("b", "2024-03-01", 3.0)], id="anchor_ME_mixed_anchors_per_serie"),
    # --- UNDEFINED: does an explicit/global start override each serie's phase?
    pytest.param(None, [("a", 0), ("a", 4), ("b", 1), ("b", 5)], (2, 2), {"start": "global"}, None,
                 [("a", 0, 0.0), ("a", 2, None), ("a", 4, 1.0), ("b", 1, 2.0), ("b", 3, None), ("b", 5, 3.0)], id="int_global_start_two_phases"),
    pytest.param(None, [("a", "2024-01-01 09:00"), ("a", "2024-01-03 09:00"), ("b", "2024-01-01"), ("b", "2024-01-03")], ("D", "1d"), {"start": "global"}, None,
                 [("a", "2024-01-01 09:00", 0.0), ("a", "2024-01-02 09:00", None), ("a", "2024-01-03 09:00", 1.0),
                  ("b", "2024-01-01", 2.0), ("b", "2024-01-02", None), ("b", "2024-01-03", 3.0)], id="daily_global_start_two_phases"),
    pytest.param(None, [("a", 2), ("a", 6)], (2, 2), {"start": 1}, None,
                 [("a", 2, 0.0), ("a", 4, None), ("a", 6, 1.0)], id="int_start_off_phase"),
    pytest.param(None, [("a", "2024-01-01"), ("a", "2024-01-05"), ("b", "2024-01-01 09:00"), ("b", "2024-01-03 09:00")], ("D", "1d"), {}, None,
                 [("a", "2024-01-01", 0.0), ("a", "2024-01-02", None), ("a", "2024-01-03", None), ("a", "2024-01-04", None), ("a", "2024-01-05", 1.0),
                  ("b", "2024-01-01 09:00", 2.0), ("b", "2024-01-02 09:00", None), ("b", "2024-01-03 09:00", 3.0), ("b", "2024-01-04 09:00", None)], id="global_end_is_timestamp_cap"),
    # --- UNDEFINED: explicit bound inside a period: exact timestamp vs period it falls in
    pytest.param(None, [("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": "2024-01-01 12:00"}, None,
                 [("a", "2024-01-02", 0.0), ("a", "2024-01-03", None), ("a", "2024-01-04", 1.0)], id="daily_start_midday_is_exact"),
    pytest.param(None, [("a", "2024-02-01"), ("a", "2024-03-01")], ("MS", "1mo"), {"start": "2024-01-15"}, None,
                 [("a", "2024-02-01", 0.0), ("a", "2024-03-01", 1.0)], id="MS_start_mid_month_is_exact"),
    pytest.param(None, [("a", "2024-01-31"), ("a", "2024-02-29")], ("ME", "1mo"), {"end": "2024-04-15"}, None,
                 [("a", "2024-01-31", 0.0), ("a", "2024-02-29", 1.0), ("a", "2024-03-31", None)], id="ME_end_mid_month_stops_at_bound"),
    pytest.param(None, [("a", "2024-01-01 01:00"), ("a", "2024-01-01 03:00")], ("h", "1h"), {"start": "2024-01-01 00:30"}, None,
                 [("a", "2024-01-01 01:00", 0.0), ("a", "2024-01-01 02:00", None), ("a", "2024-01-01 03:00", 1.0)], id="hourly_start_0030"),
    pytest.param(None, [("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": pd.Timestamp("2024-01-01", tz="Asia/Tokyo")}, "America/New_York",
                 [("a", "2024-01-01T00:00-05:00", None), ("a", "2024-01-02T00:00-05:00", 0.0), ("a", "2024-01-03T00:00-05:00", None), ("a", "2024-01-04T00:00-05:00", 1.0)], id="bound_in_other_tz_daily_is_exact_instant"),
    # --- UNDEFINED: which tz defines the calendar day for tz-aware data
    pytest.param(None, [("a", "2024-03-08T00:00Z"), ("a", "2024-03-10T00:00Z"), ("a", "2024-03-11T00:00Z")], ("D", "1d"), {}, "America/New_York",
                 [("a", "2024-03-08T00:00Z", 0.0), ("a", "2024-03-09T00:00Z", None), ("a", "2024-03-10T00:00Z", 1.0), ("a", "2024-03-11T00:00Z", 2.0)], id="utc_midnights_in_ny_across_dst"),
    pytest.param(None, [("a", "2024-03-08 00:00"), ("a", "2024-03-11 01:00")], ("24h", "24h"), {}, "America/New_York",
                 [("a", "2024-03-08T00:00-05:00", 0.0), ("a", "2024-03-09T00:00-05:00", None), ("a", "2024-03-10T00:00-05:00", None), ("a", "2024-03-11T01:00-04:00", 1.0)], id="24h_is_absolute_across_dst"),
    # --- new cases: per-series phase, clocks and bounds (spec sections Grid points, Which clock, Bounds)
    pytest.param(None, [("a", "2024-09-08T01:00-03:00"), ("a", "2024-09-09T00:00-03:00"), ("a", "2024-09-11T00:00-03:00")], ("D", "1d"), {}, "America/Santiago",
                 [("a", "2024-09-08T01:00-03:00", 0.0), ("a", "2024-09-09T00:00-03:00", 1.0), ("a", "2024-09-10T00:00-03:00", None), ("a", "2024-09-11T00:00-03:00", 2.0)], id="santiago_first_row_shifted"),
    pytest.param(None, [("a", "2024-11-02T01:30-04:00"), ("a", "2024-11-03T01:30-05:00"), ("a", "2024-11-05T01:30-05:00")], ("D", "1d"), {}, "America/New_York",
                 [("a", "2024-11-02T01:30-04:00", 0.0), ("a", "2024-11-03T01:30-05:00", 1.0), ("a", "2024-11-04T01:30-05:00", None), ("a", "2024-11-05T01:30-05:00", 2.0)], id="ny_repeated_second_occurrence"),
    pytest.param(None, [("a", "2023-02-28"), ("a", "2023-03-28"), ("a", "2023-05-28")], ("MS", "1mo"), {}, None,
                 [("a", "2023-02-28", 0.0), ("a", "2023-03-28", 1.0), ("a", "2023-04-28", None), ("a", "2023-05-28", 2.0)], id="monthly_28th_from_feb"),
    pytest.param(None, [("a", "2024-02-29"), ("a", "2024-04-30")], ("ME", "1mo"), {}, None,
                 [("a", "2024-02-29", 0.0), ("a", "2024-03-31", None), ("a", "2024-04-30", 1.0)], id="month_end_from_feb29"),
    pytest.param(None, [("a", "2024-01-30"), ("a", "2024-03-30")], ("MS", "1mo"), {}, None,
                 [("a", "2024-01-30", 0.0), ("a", "2024-02-29", None), ("a", "2024-03-30", 1.0)], id="day30_clamps_in_feb"),
    pytest.param(None, [("a", "2024-01-06"), ("a", "2024-01-09")], ("B", None), {}, None,
                 [("a", "2024-01-08", None), ("a", "2024-01-09", 1.0)], id="bday_weekend_phase"),
    pytest.param(None, [("a", "2024-03-08T00:00Z"), ("a", "2024-03-09T00:00Z"), ("a", "2024-03-11T00:00Z"), ("a", "2024-03-12T00:00Z")], ("D", "1d"), {}, "America/New_York",
                 [("a", "2024-03-08T00:00Z", 0.0), ("a", "2024-03-09T00:00Z", 1.0), ("a", "2024-03-10T00:00Z", None), ("a", "2024-03-11T00:00Z", 2.0), ("a", "2024-03-12T00:00Z", 3.0)], id="utc_midnights_in_ny"),
    pytest.param(None, [("a", "2024-03-08T00:00-05:00"), ("a", "2024-03-09T00:00-05:00"), ("a", "2024-03-11T00:00-04:00"),
                        ("b", "2024-03-08T00:00Z"), ("b", "2024-03-09T00:00Z"), ("b", "2024-03-11T00:00Z")], ("D", "1d"), {}, "America/New_York",
                 [("a", "2024-03-08T00:00-05:00", 0.0), ("a", "2024-03-09T00:00-05:00", 1.0), ("a", "2024-03-10T00:00-05:00", None), ("a", "2024-03-11T00:00-04:00", 2.0),
                  ("b", "2024-03-08T00:00Z", 3.0), ("b", "2024-03-09T00:00Z", 4.0), ("b", "2024-03-10T00:00Z", None), ("b", "2024-03-11T00:00Z", 5.0)], id="mixed_clock_series"),
    pytest.param(None, [("a", "2024-01-03 09:00"), ("a", "2024-01-04 09:00"), ("b", "2024-01-01"), ("b", "2024-01-04")], ("D", "1d"), {"start": "global"}, None,
                 [("a", "2024-01-01 09:00", None), ("a", "2024-01-02 09:00", None), ("a", "2024-01-03 09:00", 0.0), ("a", "2024-01-04 09:00", 1.0),
                  ("b", "2024-01-01", 2.0), ("b", "2024-01-02", None), ("b", "2024-01-03", None), ("b", "2024-01-04", 3.0)], id="global_start_keeps_phase"),
    pytest.param(None, [("a", "2024-01-01 09:00"), ("a", "2024-01-02 09:00")], ("D", "1d"), {"end": "2024-01-03"}, None,
                 [("a", "2024-01-01 09:00", 0.0), ("a", "2024-01-02 09:00", 1.0), ("a", "2024-01-03 09:00", None)], id="date_end_whole_day"),
    pytest.param(None, [("a", "2024-01-31"), ("a", "2024-02-29")], ("ME", "1mo"), {"end": "2024-04-15"}, None,
                 [("a", "2024-01-31", 0.0), ("a", "2024-02-29", 1.0), ("a", "2024-03-31", None)], id="me_end_inside_period"),
    pytest.param(None, [("a", "2024-01-01 00:00"), ("a", "2024-01-01 03:00")], ("h", "1h"), {"start": "2024-01-01 00:30"}, None,
                 [("a", "2024-01-01 01:00", None), ("a", "2024-01-01 02:00", None), ("a", "2024-01-01 03:00", 1.0)], id="hourly_start_inside"),
]

# grid cases whose input has a row that falls outside the grid: fill_gaps must warn "lost"
LOST_ROW_CASES = {"bday_weekend_phase", "hourly_start_inside"}


def _frame(backend, rows, tz, int_dtype):
    if isinstance(rows[0][1], str) and re.search(r"(Z|[+-]\d\d:\d\d)$", rows[0][1]):
        # rows given with explicit offsets
        ds = pd.DatetimeIndex([pd.Timestamp(r[1]).tz_convert(tz) for r in rows])
        df = pd.DataFrame({"unique_id": [r[0] for r in rows], "ds": ds, "y": np.arange(len(rows), dtype=float)})
        return df if backend == "pandas" else pl.from_pandas(df)
    return make(backend, rows, tz=tz, int_dtype=int_dtype)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("int_dtype,rows,freqs,kw,tz,expected", GRID)
def test_grid(request, backend, int_dtype, rows, freqs, kw, tz, expected):
    df = _frame(backend, rows, tz, int_dtype)
    lost = any(i in LOST_ROW_CASES for i in request.node.callspec.id.split("-"))
    res = run(backend, df, freqs, expect_lost=lost, **kw)
    assert to_rows(res) == norm_expected(expected, tz)


@pytest.mark.parametrize("int_dtype,rows,freqs,kw,tz,_expected", GRID)
def test_backend_parity(int_dtype, rows, freqs, kw, tz, _expected):
    out = {}
    for backend in BACKENDS:
        out[backend] = to_rows(run(backend, _frame(backend, rows, tz, int_dtype), freqs, **kw))
    assert out["pandas"] == out["polars"]


# ---------------------------------------------------------------- errors
ERRORS = [
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"end": "2024-01-01"}, ValueError, id="bug376_end_before_data"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": "2024-01-10"}, ValueError, id="bug376_start_after_data"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": "2024-01-05", "end": "2024-01-03"}, ValueError, id="bug376_start_gt_end"),
    pytest.param([("a", "2024-01-01"), ("a", "2024-01-02"), ("b", "2024-01-05"), ("b", "2024-01-06")], ("D", "1d"), {"start": "2024-01-04", "end": "per_serie"}, ValueError, id="bug376_one_series_empty"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": pd.Timestamp("2024-01-01", tz="Asia/Tokyo")}, ValueError, id="bug330_aware_bound_naive_col"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": "2024-01-01T00:00+09:00"}, ValueError, id="bug330_aware_str_bound_naive_col"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"end": 5}, ValueError, id="int_bound_datetime_col"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"end": "06/01/2024"}, ValueError, id="non_iso_bound"),
    pytest.param([("a", 1), ("a", 3)], (1, 1), {"end": "5"}, ValueError, id="new_str_bound_int_col"),
    pytest.param([("a", 1), ("a", 3)], (1, 1), {"end": 5.0}, ValueError, id="new_float_bound_int_col"),
    pytest.param([("a", 1), ("a", 3)], (-1, -1), {}, ValueError, id="new_negative_int_freq"),
    pytest.param([("a", 1), ("a", 3)], (0, 0), {}, ValueError, id="new_zero_int_freq"),
    pytest.param([("a", "2024-01-01"), ("a", "2024-01-03")], ("0D", "0d"), {}, ValueError, id="zero_datetime_freq"),
    pytest.param([("a", 1), ("a", 3)], ("D", "1d"), {}, ValueError, id="str_freq_int_col"),
    pytest.param([("a", "2024-01-01"), ("a", "2024-01-01"), ("a", "2024-01-03")], ("D", "1d"), {}, ValueError, id="duplicate_timestamps"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"end": "2024"}, ValueError, id="year_only_end"),
    pytest.param([("a", "2024-01-02"), ("a", "2024-01-04")], ("D", "1d"), {"start": "2024-06"}, ValueError, id="year_month_start"),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rows,freqs,kw,exc", ERRORS)
def test_errors(request, backend, rows, freqs, kw, exc):
    df = make(backend, rows)
    pd_freq, pl_freq = freqs
    freq = pd_freq if backend == "pandas" else pl_freq
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fill_gaps(df, freq=freq, **kw)
    except BaseException as e:  # polars panics are BaseException
        assert type(e) is exc or isinstance(e, exc), f"raised {type(e).__name__}: {e}"
        if "duplicate" in request.node.callspec.id:
            assert re.search(re.escape(DUP_MSG), str(e)), f"wrong message: {e}"
        return
    pytest.fail(f"did not raise {exc.__name__}")


# ---------------------------------------------------------------- properties
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "rows,freqs",
    [
        pytest.param([("a", "2024-01-31"), ("a", "2024-03-31"), ("b", "2024-01-01"), ("b", "2024-03-01")], ("ME", "1mo"), id="ME_mixed_anchor"),
        pytest.param([("a", "2024-01-01 09:00"), ("a", "2024-01-03 09:00"), ("b", "2024-01-01"), ("b", "2024-01-03")], ("D", "1d"), id="D_mixed_phase"),
        pytest.param([("a", 0), ("a", 4), ("b", 1), ("b", 5)], (2, 2), id="int_mixed_phase"),
    ],
)
def test_result_independent_of_row_order(backend, rows, freqs):
    """new: pandas decides the grid shift from df's first row only."""
    fwd = to_rows(run(backend, make(backend, rows), freqs))
    rev = to_rows(run(backend, make(backend, rows[::-1]), freqs))
    # y labels differ by construction; compare (id, ds, is_missing)
    strip = lambda rs: sorted((u, d, y is None) for u, d, y in rs)
    assert strip(fwd) == strip(rev)


@pytest.mark.parametrize("backend", BACKENDS)
def test_output_sorted_and_columns(backend):
    df = make(backend, [("b", "2024-01-05"), ("a", "2024-01-01"), ("b", "2024-01-03"), ("a", "2024-01-02")])
    res = run(backend, df, ("D", "1d"))
    rows = to_rows(res)
    assert [(u, d) for u, d, _ in rows] == sorted((u, d) for u, d, _ in rows)
    assert list(res.columns) == ["unique_id", "ds", "y"]
    if backend == "pandas":
        assert list(res.index) == list(range(len(res)))


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_input_returns_empty(backend):
    """bug(pandas): ValueError 'zero-size array to reduction'; polars returns empty."""
    df = make(backend, [], tz=None)
    res = run(backend, df, ("D", "1d"))
    assert len(res) == 0
    assert list(res.columns) == ["unique_id", "ds", "y"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_time_unit_preserved(backend, unit):
    """bug(pandas): output is always datetime64[ns]; polars keeps the unit (#112)."""
    df = make(backend, [("a", "2024-01-01"), ("a", "2024-01-03")], unit=unit)
    res = run(backend, df, ("D", "1d"))
    if backend == "pandas":
        assert res["ds"].dtype == df["ds"].dtype
    else:
        assert res.schema["ds"] == df.schema["ds"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_out_of_ns_range_seconds(backend):
    """new bug(pandas): year-2500 data stored as datetime64[s] raises OutOfBoundsDatetime."""
    ds = pd.DatetimeIndex(np.array(["2500-01-01", "2500-01-03"], dtype="datetime64[s]"))
    df = pd.DataFrame({"unique_id": "a", "ds": ds, "y": [0.0, 1.0]})
    df = df if backend == "pandas" else pl.from_pandas(df)
    res = run(backend, df, ("D", "1d"))
    assert len(res) == 3


@pytest.mark.parametrize("backend", BACKENDS)
def test_categorical_ids_keep_dtype_and_skip_unobserved(backend):
    ids = pd.Categorical(["b", "b", "a"], categories=["c", "b", "a"])
    df = pd.DataFrame({"unique_id": ids, "ds": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-01"]), "y": [0.0, 1.0, 2.0]})
    df = df if backend == "pandas" else pl.from_pandas(df)
    res = run(backend, df, ("D", "1d"))
    if backend == "pandas":
        assert isinstance(res["unique_id"].dtype, pd.CategoricalDtype)
        assert set(res["unique_id"]) == {"a", "b"}
    else:
        assert res.schema["unique_id"] == df.schema["unique_id"]
        assert set(res["unique_id"].to_list()) == {"a", "b"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_extra_column_dtypes(backend):
    """pandas follows reindex rules (int -> float64, bool -> object); polars keeps dtypes."""
    df = make(backend, [("a", "2024-01-01"), ("a", "2024-01-03")], extra={"i": np.array([1, 2]), "b": [True, False]})
    res = run(backend, df, ("D", "1d"))
    if backend == "pandas":
        assert res["i"].dtype == np.float64 and res["b"].dtype == object
    else:
        assert res.schema["i"] == pl.Int64 and res.schema["b"] == pl.Boolean


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "rows,freqs,extra",
    [
        pytest.param([("a", "2024-01-01 00:00"), ("a", "2024-01-01 05:00"), ("a", "2024-01-02 00:00")], ("D", "1d"), None, id="off_grid_row"),
        pytest.param([("a", "2024-01-01 05:00"), ("a", "2024-01-02 00:00")], ("D", "1d"), {"y": [np.nan, 1.0], "z": [1.0, 2.0]}, id="first_extra_col_nan"),
    ],
)
def test_warns_when_rows_are_dropped(backend, rows, freqs, extra):
    """bug: polars never warns (PR #374); pandas only checks the first extra column's non-null count."""
    df = make(backend, rows, extra=extra)
    pd_freq, pl_freq = freqs
    with pytest.warns(UserWarning, match="lost"):
        fill_gaps(df, freq=pd_freq if backend == "pandas" else pl_freq)


@pytest.mark.parametrize("backend", BACKENDS)
def test_numpy_int_freq(backend):
    """new: fill_gaps rejects np.int64 freq although id_time_grid supports it (pandas)."""
    df = make(backend, [("a", 1), ("a", 3)])
    assert len(run(backend, df, (np.int64(1), np.int64(1)))) == 3


@pytest.mark.parametrize("backend", BACKENDS)
def test_numpy_datetime_bound(backend):
    df = make(backend, [("a", "2024-01-02"), ("a", "2024-01-04")])
    assert len(run(backend, df, ("D", "1d"), end=np.datetime64("2024-01-06"))) == 5


def _unsupported_frame(freq):
    ds = pd.date_range("2024-01-01", periods=6, freq=freq)
    return ds, pd.DataFrame({"unique_id": "a", "ds": ds.delete(2), "y": np.arange(5.0)})


def test_2B_grid_is_correct():
    ds, df = _unsupported_frame("2B")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fill_gaps(df, freq="2B")
    assert res["ds"].tolist() == ds.tolist()


@pytest.mark.parametrize("freq", ["SMS", "SME", "BMS", "BME", "BQS", "bh", "WOM-1MON"])
def test_unsupported_pandas_offsets_are_rejected(freq):
    _, df = _unsupported_frame(freq)
    with pytest.raises(NotImplementedError):
        fill_gaps(df, freq=freq)


def test_anchor_warning_pandas():
    """W-SUN data on Mondays: every row is kept on the data's phase, with an anchor warning."""
    df = make("pandas", [("a", "2024-01-01"), ("a", "2024-01-15")])
    with pytest.warns(UserWarning, match="anchor"):
        res = fill_gaps(df, freq="W-SUN")
    assert to_rows(res) == norm_expected([("a", "2024-01-01", 0.0), ("a", "2024-01-08", None), ("a", "2024-01-15", 1.0)])


def test_anchor_warning_polars_silent():
    df = make("polars", [("a", "2024-01-01"), ("a", "2024-01-15")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fill_gaps(df, freq="1w")
    assert len(res) == 3


@pytest.mark.parametrize("backend", BACKENDS)
def test_lost_row_warning_without_extra_columns(backend):
    ds = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:30"])
    df = pd.DataFrame({"unique_id": "a", "ds": ds})
    df = df if backend == "pandas" else pl.from_pandas(df)
    with pytest.warns(UserWarning, match=LOST):
        fill_gaps(df, freq="h" if backend == "pandas" else "1h")


# ---------------------------------------------------------------- review focus
def test_polars_date_column():
    df = pl.DataFrame({"unique_id": ["a", "a"], "ds": [date(2024, 1, 1), date(2024, 1, 3)], "y": [0.0, 1.0]})
    res = fill_gaps(df, freq="1d")
    assert res["ds"].dtype == pl.Date and res["ds"].to_list() == [date(2024, 1, d) for d in (1, 2, 3)]
    with pytest.raises(ValueError):
        fill_gaps(df, freq="1h")


def test_pyarrow_timestamp_dtype_kept():
    ds = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-03"])).astype("timestamp[ns][pyarrow]")
    df = pd.DataFrame({"unique_id": "a", "ds": ds, "y": [0.0, 1.0]})
    assert fill_gaps(df, freq="D")["ds"].dtype == ds.dtype


def test_uint64_above_int64_max():
    df = pd.DataFrame({"unique_id": "a", "ds": np.array([2**63, 2**63 + 2], dtype=np.uint64), "y": [0.0, 1.0]})
    with pytest.raises(ValueError):
        fill_gaps(df, freq=1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_date_object_end_is_whole_day(backend):
    df = make(backend, [("a", "2024-01-01 09:00"), ("a", "2024-01-02 09:00")])
    res = run(backend, df, ("D", "1d"), end=date(2024, 1, 3))
    assert to_rows(res) == norm_expected(
        [("a", "2024-01-01 09:00", 0.0), ("a", "2024-01-02 09:00", 1.0), ("a", "2024-01-03 09:00", None)]
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("freq", [True, 1.0])
def test_bool_and_float_freq_rejected(backend, freq):
    df = make(backend, [("a", 1), ("a", 3)])
    with pytest.raises(ValueError):
        fill_gaps(df, freq=freq)


def test_polars_negative_freq_is_value_error():
    df = make("polars", [("a", "2024-01-01"), ("a", "2024-01-03")])
    with pytest.raises(ValueError):
        fill_gaps(df, freq="-1d")


def test_unparseable_pandas_freq_not_implemented():
    df = make("pandas", [("a", "2024-01-01"), ("a", "2024-01-03")])
    with pytest.raises(NotImplementedError, match="xyz"):
        fill_gaps(df, freq="xyz")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kw", [{"end": 200}, {"start": -200}], ids=["end_200", "start_-200"])
def test_int_bound_outside_dtype_range(backend, kw):
    df = make(backend, [("a", 1), ("a", 3)], int_dtype="int8")
    with pytest.raises(ValueError, match="int8"):
        fill_gaps(df, freq=1, **kw)


# ---------------------------------------------------------------- int64 edges and bounds
_I8_MAX = np.iinfo(np.int64).max


@pytest.mark.parametrize("backend", BACKENDS)
def test_int64_grid_at_max_does_not_wrap(backend):
    df = make(backend, [("a", _I8_MAX - 2), ("a", _I8_MAX)])
    res = run(backend, df, 1)
    assert [ds for _, ds, _ in to_rows(res)] == [_I8_MAX - 2, _I8_MAX - 1, _I8_MAX]


@pytest.mark.parametrize("backend", BACKENDS)
def test_ns_daily_grid_at_max_does_not_wrap(backend):
    df = make(backend, [("a", "2262-04-09"), ("a", "2262-04-11")])
    res = run(backend, df, ("D", "1d"))
    assert to_rows(res) == norm_expected(
        [("a", "2262-04-09", 0.0), ("a", "2262-04-10", None), ("a", "2262-04-11", 1.0)]
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "kw",
    [{"end": datetime(2300, 1, 1)}, {"end": "2262-04-11"}, {"start": "1600-01-01"}],
    ids=["end_2300", "end_whole_day_2262", "start_1600"],
)
def test_datetime_bound_outside_unit_range(backend, kw):
    df = make(backend, [("a", "2024-01-01"), ("a", "2024-01-03")])
    with pytest.raises(ValueError, match=r"outside the range .*datetime\[ns\]"):
        run(backend, df, ("D", "1d"), **kw)


# ---------------------------------------------------------------- polars compound intervals
def test_polars_compound_fixed_interval():
    df = make("polars", [("a", "2024-01-01 00:00"), ("a", "2024-01-01 03:00")])
    res = run("polars", df, "1h30m")
    assert to_rows(res) == norm_expected(
        [("a", "2024-01-01 00:00", 0.0), ("a", "2024-01-01 01:30", None), ("a", "2024-01-01 03:00", 1.0)]
    )


def test_polars_compound_calendar_interval_not_implemented():
    df = make("polars", [("a", "2024-01-01"), ("a", "2024-01-04")])
    with pytest.raises(NotImplementedError, match="1d12h"):
        fill_gaps(df, freq="1d12h")


def test_polars_date_column_non_whole_days():
    df = make("polars", [("a", "2024-01-01"), ("a", "2024-01-04")]).with_columns(pl.col("ds").cast(pl.Date))
    with pytest.raises(ValueError, match="whole number of days"):
        fill_gaps(df, freq="36h")


# ---------------------------------------------------------------- lost-row warning
@pytest.mark.parametrize("backend", BACKENDS)
def test_lost_rows_outside_bounds_not_blamed_on_freq(backend):
    df = make(backend, [("a", "2024-01-01"), ("a", "2024-01-02"), ("a", "2024-01-03")])
    with pytest.warns(UserWarning, match=LOST) as rec:
        fill_gaps(df, freq="D" if backend == "pandas" else "1d", start="2024-01-02")
    assert len(rec) == 1
    msg = str(rec[0].message)
    assert "1 input row(s) are outside start/end and were dropped" in msg
    assert "grid of freq" not in msg


@pytest.mark.parametrize("backend", BACKENDS)
def test_lost_rows_outside_bounds_and_off_grid(backend):
    rows = [("a", "2024-01-01"), ("a", "2024-01-02"), ("a", "2024-01-02 12:00"), ("a", "2024-01-03")]
    df = make(backend, rows)
    with pytest.warns(UserWarning, match=LOST) as rec:
        fill_gaps(df, freq="D" if backend == "pandas" else "1d", start="2024-01-02")
    assert len(rec) == 1
    msg = str(rec[0].message)
    assert "1 input row(s) are outside start/end" in msg
    assert "1 input row(s) not on the grid of freq" in msg
