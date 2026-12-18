"""Seeded property checks of `fill_gaps` / `id_time_grid`, through the public API only.

- bounds: a bound only filters the grid, inclusively, to the unit (spec "Bounds").
- random frames: rows on the grid keep their values, the lost-row warning counts
  the others, duplicates raise (G3, D9); pandas and polars agree (G1); a series
  doesn't depend on row order or on other series (G2).
"""

import re
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
from fill_gaps_cases import DUP_MSG, to_rows

from utilsforecast.preprocessing import fill_gaps, id_time_grid

# (pandas freq, polars freq, rough step for spans and noise)
FREQS = [
    ("D", "1d", pd.Timedelta("1D")),
    ("W", "1w", pd.Timedelta("7D")),
    ("MS", "1mo", pd.Timedelta("30D")),
    ("ME", "1mo", pd.Timedelta("30D")),
    ("SMS", None, pd.Timedelta("15D")),
    ("B", None, pd.Timedelta("1D")),
    (
        "bh",
        None,
        pd.Timedelta("4h"),
    ),  # spans reach back over the DST weekend; 4h/4 keeps rows on whole hours
    ("BMS", None, pd.Timedelta("30D")),
    ("BME", None, pd.Timedelta("30D")),
    ("h", "1h", pd.Timedelta("1h")),
    ("90min", "90m", pd.Timedelta("90min")),
    ("2YE", "2y", pd.Timedelta("730D")),
    ("3YS", "3y", pd.Timedelta("1095D")),
    ("20D", "20d", pd.Timedelta("20D")),
    ("30s", "30s", pd.Timedelta("30s")),
    ("s", "1s", pd.Timedelta("1s")),
    ("ms", "1ms", pd.Timedelta("1ms")),
    (2, 2, 2),
]
TZS = [None, "America/New_York", "Australia/Lord_Howe", "Europe/Berlin"]
# so that the generated times cross a DST change of each tz
# (bh: spans reach back over the DST weekend)
DST_DAY = {
    None: "2024-03-10",
    "America/New_York": "2024-03-10",
    "Australia/Lord_Howe": "2024-10-06",
    "Europe/Berlin": "2024-03-31",
}
WEEK_BEFORE = {
    None: "2024-03-03",
    "America/New_York": "2024-03-03",
    "Australia/Lord_Howe": "2024-09-29",
    "Europe/Berlin": "2024-03-24",
}
# every freq naive and in one DST tz, rotating through TZS[1:]
PARAMS = [
    pytest.param(pd_f, pl_f, step, tz, seed, id=f"{pd_f}-{tz}")
    for seed, ((pd_f, pl_f, step), tz) in enumerate(
        (f, tz) for i, f in enumerate(FREQS) for tz in (None, TZS[1 + i % 3])
    )
    if not (isinstance(pd_f, int) and tz is not None)
]


def quiet(fn, *args, **kwargs):
    """`fn(...)` and the warnings it raised."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in rec]


def origin_of(freq, step, tz):
    if isinstance(step, int):
        return 0
    if freq == "bh":
        # rows must fall in business hours: 09:00 on the Monday after the (Sunday) DST day
        return pd.Timestamp(DST_DAY[tz]) + pd.Timedelta("1D9h")
    return DST_DAY[tz] if step < pd.Timedelta("1D") else WEEK_BEFORE[tz]


def times_of(origin, step, offsets, tz):
    """origin + offsets * step, as ints or as instants of wall times in tz."""
    if isinstance(step, int):
        return [int(origin + o * step) for o in offsets]
    ts = pd.Timestamp(origin) + pd.to_timedelta(np.asarray(offsets) * step.value)
    return list(
        ts.tz_localize(tz, ambiguous=True, nonexistent="shift_forward") if tz else ts
    )


@pytest.mark.parametrize("pd_f,_pl_f,step,tz,seed", PARAMS)
def test_bounds_only_filter_the_grid(pd_f, _pl_f, step, tz, seed):
    rng = np.random.default_rng(seed)
    is_int = isinstance(step, int)
    one = 1 if is_int else pd.Timedelta(1, "ns")
    # one row at a random time; the grid extends from it in both directions
    quarter = 1 if is_int else pd.Timedelta("1h" if pd_f == "bh" else "15min")
    first = times_of(origin_of(pd_f, step, tz), quarter, [rng.integers(0, 288)], tz)[0]
    df = pd.DataFrame({"unique_id": ["a"], "ds": [first], "y": [0.0]})
    lo, hi = first - 12 * step, first + 12 * step
    full, _ = quiet(id_time_grid, df, pd_f, start=lo, end=hi)
    full = full["ds"]
    assert len(full) >= 8
    for p in full.iloc[rng.choice(len(full), 3, replace=False)]:
        for b in (p - one, p, p + one):
            for bounds, kept in (
                ((b, hi), full[full >= b]),
                ((lo, b), full[full <= b]),
            ):
                if kept.empty:
                    with pytest.raises(ValueError, match="don't have any times"):
                        quiet(id_time_grid, df, pd_f, start=bounds[0], end=bounds[1])
                    continue
                res, _ = quiet(id_time_grid, df, pd_f, start=bounds[0], end=bounds[1])
                assert res["ds"].tolist() == kept.tolist()


def lost_count(msgs):
    (msg,) = [m for m in msgs if "lost" in m] or ["0 input row(s)"]
    return sum(int(n) for n in re.findall(r"(\d+) input row\(s\)", msg))


@pytest.mark.parametrize("pd_f,pl_f,step,tz,seed", PARAMS)
def test_random_frames(pd_f, pl_f, step, tz, seed):
    rng = np.random.default_rng(100 + seed)
    origin = origin_of(pd_f, step, tz)
    # times on a fine lattice: some land on each series' grid, some don't
    noise = 1 if isinstance(step, int) else 4
    n = 30
    offsets = (
        rng.integers(0, 15 * noise, n) // 1
        if noise == 1
        else rng.integers(0, 15 * noise, n) / noise
    )
    ids = rng.choice(["s0", "s1", "s2"], n)
    df = pd.DataFrame({"unique_id": ids, "ds": times_of(origin, step, offsets, tz)})
    df = df.drop_duplicates(["unique_id", "ds"]).reset_index(drop=True)
    df["y"] = np.arange(len(df), dtype=float)

    res, msgs = quiet(fill_gaps, df, pd_f)
    out = to_rows(res)
    on_grid = {(u, d): y for u, d, y in out}
    # every input row on the grid keeps its value; the warning counts the rest
    kept = [
        i
        for i, (u, d) in enumerate(zip(df["unique_id"], df["ds"]))
        if (u, d) in on_grid
    ]
    assert all(on_grid[df["unique_id"][i], df["ds"][i]] == i for i in kept)
    assert sorted(y for y in on_grid.values() if y is not None) == kept
    assert lost_count(msgs) == len(df) - len(kept)
    assert out == sorted(out, key=lambda r: (r[0], r[1]))

    # G1: polars gives the same rows
    if pl_f is not None:
        res_pl, _ = quiet(fill_gaps, pl.from_pandas(df), pl_f)
        assert to_rows(res_pl) == out

    # G2: a series' grid ignores row order and other series (with its own end)
    alone = df[df["unique_id"] == "s0"].sample(frac=1, random_state=seed)
    shuffled = df.sample(frac=1, random_state=seed)
    a, _ = quiet(fill_gaps, alone, pd_f, end="per_serie")
    b, _ = quiet(fill_gaps, shuffled, pd_f, end="per_serie")
    assert to_rows(a) == [r for r in to_rows(b) if r[0] == "s0"]

    # duplicates raise, whether or not the row is on the grid
    dup = pd.concat([df, df.iloc[[int(rng.integers(len(df)))]]])
    with pytest.raises(ValueError, match=re.escape(DUP_MSG)):
        quiet(id_time_grid, dup, pd_f)
