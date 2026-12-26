"""Runs the tables in `fill_gaps_cases.py` on both backends, through `fill_gaps` and
`id_time_grid`, plus the output-shape and warning checks that aren't table rows."""

import ast
import re
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
from fill_gaps_cases import BACKENDS, CASES, DTYPES, ERRORS, make, norm, to_rows

from utilsforecast.preprocessing import (
    AnchorWarning,
    ClockWarning,
    DroppedRowsWarning,
    GridInferenceWarning,
    MixedPhaseWarning,
    fill_gaps,
    id_time_grid,
)
from utilsforecast.processing import _POLARS_SHARED_CATEGORIES

FNS = {"fill_gaps": fill_gaps, "id_time_grid": id_time_grid}
# one part of the lost-row warning: "<n> input row(s) ... e.g. (unique_id=<id>, ds=<time>)"
LOST_PART = re.compile(r"(\d+) input row\(s\) .*?e\.g\. \(unique_id=(.+?), ds=(.+?)\)")


def per_backend(table):
    """One param per backend that can express the row's freq."""
    return [
        pytest.param(b, p.values[0], id=f"{b}-{p.id}")
        for p in table
        for i, b in enumerate(BACKENDS)
        if p.values[0]["freqs"][i] is not None
    ]


def freq_of(c, backend):
    return c["freqs"][BACKENDS.index(backend)]


def call(fn, df, freq, kw):
    """`fn(df)` and the messages of the warnings it raised."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn(df, freq=freq, **kw)
    assert all(issubclass(w.category, UserWarning) for w in rec)
    return out, [str(w.message) for w in rec], [w.category for w in rec]


def dtypes(df, cols=("unique_id", "ds")):
    if isinstance(df, pl.DataFrame):
        return [df.schema[c] for c in cols]
    return [df[c].dtype for c in cols]


def check_warnings(msgs, cats, backend, freq, c, lost):
    """At most one warning of each class, and nothing else.

    `c["anchor"]` is the series the anchor warning must name (pandas only),
    `c["mixed"]` / `c["clock"]` the series the inference warnings must name (both
    backends; None: no warning) and `lost` the `(id, time)` of the input rows
    missing from the output.
    """
    anchor = c["anchor"]
    assert len(set(cats)) == len(cats), msgs
    for cat in (MixedPhaseWarning, ClockWarning):
        found = [m for m, k in zip(msgs, cats) if k is cat]
        uid = c[{MixedPhaseWarning: "mixed", ClockWarning: "clock"}[cat]]
        if uid is None:
            assert not found, found
        else:
            (msg,) = found
            assert f"unique_id={uid!r}" in msg and f"category={cat.__name__}" in msg
    anchors = [m for m, k in zip(msgs, cats) if k is AnchorWarning]
    losts = [m for m, k in zip(msgs, cats) if k is DroppedRowsWarning]
    assert len(anchors) + len(losts) + (c["mixed"] is not None) + (
        c["clock"] is not None
    ) == len(msgs), msgs
    if anchor is None or backend == "polars":
        assert not anchors
    else:
        (msg,) = anchors
        assert repr(freq) in msg and f"unique_id={anchor!r}" in msg
        assert "category=AnchorWarning" in msg  # says how to silence it
    if not lost:
        assert not losts
        return
    (msg,) = losts
    total = 0
    for part in msg.split("; "):
        m = LOST_PART.search(part)
        assert m, f"no count and example in {part!r}"
        total += int(m[1])
        ds = int(m[3]) if re.fullmatch(r"-?\d+", m[3]) else pd.Timestamp(m[3])
        assert (ast.literal_eval(m[2]), ds) in lost, part
    assert total == len(lost)


# ---------------------------------------------------------------- the tables
@pytest.mark.parametrize("backend,c", per_backend(CASES))
def test_case(backend, c):
    freq = freq_of(c, backend)
    df = make(backend, c["rows"], c["tz"], c["unit"], c["dtype"])
    expected = norm(c["expected"], c["tz"])
    kept = {y for *_, y in expected}
    inputs = norm(c["rows"], c["tz"])
    lost = [(u, d) for i, (u, d) in enumerate(inputs) if float(i) not in kept]

    res, msgs, cats = call(fill_gaps, df, freq, c["kw"])
    assert to_rows(res) == expected
    assert list(res.columns) == ["unique_id", "ds", "y"]
    assert dtypes(res) == dtypes(df)
    if backend == "pandas":
        assert res.index.equals(pd.RangeIndex(len(res)))
    check_warnings(msgs, cats, backend, freq, c, lost)

    grid, msgs, cats = call(id_time_grid, df, freq, c["kw"])
    assert to_rows(grid) == [(u, d) for u, d, _ in expected]
    assert list(grid.columns) == ["unique_id", "ds"]
    assert dtypes(grid) == dtypes(df)
    check_warnings(msgs, cats, backend, freq, c, lost=[])


@pytest.mark.parametrize("backend,c", per_backend(ERRORS))
def test_error(backend, c):
    df = make(backend, c["rows"], c["tz"], c["unit"], c["dtype"])
    for fn in FNS.values():
        with pytest.raises(c["exc"], match=c["match"]):
            fn(df, freq=freq_of(c, backend), **c["kw"])


@pytest.mark.parametrize("times,freq", DTYPES)
def test_dtype_kept(times, freq):
    ds = times()
    lib = pl if isinstance(ds, pl.Series) else pd
    df = lib.DataFrame({"unique_id": ["a", "a"], "ds": ds, "y": [0.0, 1.0]})
    # a 2-point input with a 1-step gap: first time, the next step, last time
    first, last = list(ds)
    for fn in FNS.values():
        out = fn(df, freq=freq)
        assert dtypes(out) == dtypes(df)
        assert list(out["ds"]) == [first, first + (last - first) / 2, last]


# ---------------------------------------------------------------- output shape
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "ds,freq,tz",
    [("2024-01-01", "D", None), ("2024-01-01", "D", "Asia/Tokyo"), (1, 1, None)],
)
def test_empty_input_keeps_schema(backend, ds, freq, tz):
    df = make(backend, [("a", ds)], tz).head(0)[["y", "ds", "unique_id"]]
    freq = freq if isinstance(freq, int) or backend == "pandas" else "1d"
    res = fill_gaps(df, freq=freq)
    assert len(res) == 0 and list(res.columns) == ["unique_id", "ds", "y"]
    assert dtypes(res, res.columns) == dtypes(df, ["unique_id", "ds", "y"])
    grid = id_time_grid(df, freq=freq)
    assert len(grid) == 0 and list(grid.columns) == ["unique_id", "ds"]
    assert dtypes(grid) == dtypes(df)


@pytest.mark.parametrize("backend", BACKENDS)
def test_columns_order_and_extra_dtypes(backend):
    df = pd.DataFrame(
        {
            "y": [0.0, 1.0, 2.0],
            "ds": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-01"]),
            "unique_id": ["b", "b", "a"],
            "i": np.array([1, 2, 3]),
            "flag": [True, False, True],
        },
        index=[7, 8, 9],
    )
    df = df if backend == "pandas" else pl.from_pandas(df)
    res = fill_gaps(df, freq="D" if backend == "pandas" else "1d")
    assert list(res.columns) == ["unique_id", "ds", "y", "i", "flag"]
    assert to_rows(res) == norm(
        [("a", "2024-01-01", 2.0), ("a", "2024-01-02", None), ("a", "2024-01-03", None),
         ("b", "2024-01-01", 1.0), ("b", "2024-01-02", None), ("b", "2024-01-03", 0.0)]
    )  # fmt: skip
    if backend == "pandas":
        assert res.index.equals(pd.RangeIndex(6))
        # pandas reindex rules: int -> float64, bool -> object
        assert res["i"].dtype == np.float64 and res["flag"].dtype == object
    else:
        assert res.schema["i"] == pl.Int64 and res.schema["flag"] == pl.Boolean


@pytest.mark.parametrize("backend", BACKENDS)
def test_categorical_ids_keep_dtype_and_drop_unobserved(backend):
    # first seen "a", category order "b" first: the output must follow the categories,
    # except for polars>=1.32, which has no category order and sorts them as strings
    ids = pd.Categorical(["a", "b", "b"], categories=["c", "b", "a"])
    ds = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-03"])
    df = pd.DataFrame({"unique_id": ids, "ds": ds, "y": [0.0, 1.0, 2.0]})
    df = df if backend == "pandas" else pl.from_pandas(df)
    freq = "D" if backend == "pandas" else "1d"
    lexical = backend == "polars" and _POLARS_SHARED_CATEGORIES
    expected = ["a"] * 3 + ["b"] * 3 if lexical else ["b"] * 3 + ["a"] * 3
    for fn in FNS.values():
        res = fn(df, freq=freq)
        assert dtypes(res) == dtypes(df)
        assert [str(u) for u, *_ in to_rows(res)] == expected


# ---------------------------------------------------------------- lost-row warning
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "times,kw,outside,off_grid",
    [
        (
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            {"start": "2024-01-02"},
            True,
            False,
        ),
        (
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            {"end": "2024-01-02"},
            True,
            False,
        ),
        (
            ["2024-01-01", "2024-01-01 12:00", "2024-01-02"],
            {"start": "per_serie"},
            False,
            True,
        ),
        (
            ["2024-01-01", "2024-01-02", "2024-01-02 12:00", "2024-01-03"],
            {"start": "2024-01-02"},
            True,
            True,
        ),
    ],
    ids=["outside", "outside_end", "off_grid", "both"],
)
def test_lost_warning_says_why(backend, times, kw, outside, off_grid):
    freq = "D" if backend == "pandas" else "1d"
    df = make(backend, [("a", t) for t in times])
    _, msgs, cats = call(fill_gaps, df, freq, kw)
    (msg,) = [m for m, c in zip(msgs, cats) if c is DroppedRowsWarning]
    assert ("outside start/end" in msg) is outside
    assert (f"not on the grid of freq {freq!r}" in msg) is off_grid


@pytest.mark.parametrize("backend", BACKENDS)
def test_messages_show_plain_ids(backend):
    df = make(backend, [(1, "2024-01-01 12:00"), (1, "2024-01-02"), (1, "2024-01-03")])
    _, msgs, _ = call(fill_gaps, df, "D" if backend == "pandas" else "1d", {})
    assert msgs and all("np.int64" not in m for m in msgs)
    assert any("unique_id=1:" in m for m in msgs)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "extra",
    [{}, {"y": [np.nan, 1.0], "z": [1.0, 2.0]}],
    ids=["no_extra_columns", "nan_in_first_extra"],
)
def test_lost_warning_checks_rows_not_values(backend, extra):
    ds = pd.to_datetime(["2024-01-01 05:00", "2024-01-02 00:00"])
    df = pd.DataFrame({"unique_id": "a", "ds": ds, **extra})
    df = df if backend == "pandas" else pl.from_pandas(df)
    _, msgs, cats = call(fill_gaps, df, "D" if backend == "pandas" else "1d", {})
    (msg,) = [m for m, c in zip(msgs, cats) if c is DroppedRowsWarning]
    assert "1 input row(s)" in msg and "ds=2024-01-02 00:00:00" in msg


@pytest.mark.parametrize("backend", BACKENDS)
def test_warning_classes_filter_independently(backend):
    pandas = backend == "pandas"
    # W-SUN grid on Mondays is off its anchor; the Tuesday-noon row is off the grid
    # and disagrees with the others on the weekday and time of day
    rows = [("a", "2024-01-01"), ("a", "2024-01-08"), ("a", "2024-01-09 12:00")]
    df = make(backend, rows)
    freq = "W-SUN" if pandas else "1w"

    def cats(ignore=None):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            if ignore:
                warnings.filterwarnings("ignore", category=ignore)
            fill_gaps(df, freq=freq)
        return {w.category for w in rec}

    every = {MixedPhaseWarning, DroppedRowsWarning} | (
        {AnchorWarning} if pandas else set()
    )
    assert cats() == every
    for cat in every:
        assert cats(cat) == every - {cat}
    # the base class silences every inference warning, not the dropped rows
    assert cats(GridInferenceWarning) == {DroppedRowsWarning}


@pytest.mark.parametrize("fn", FNS)
def test_warnings_point_at_the_caller(fn):
    # pandas W-SUN on Mondays: the anchor warning; the noon row is off the grid
    # (dropped) and disagrees with the others (mixed phase)
    rows = [("a", "2024-01-01"), ("a", "2024-01-08"), ("a", "2024-01-09 12:00")]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        FNS[fn](make("pandas", rows), freq="W-SUN")
    assert len(rec) == (3 if fn == "fill_gaps" else 2)
    assert all(w.filename == __file__ for w in rec)


# ---------------------------------------------------------------- fast paths
def _mode_by_hand(codes, values, times, k):
    out = []
    for c in range(k):
        rows = [(v, t) for cc, v, t in zip(codes, values, times) if cc == c]
        count = {v: sum(w == v for w, _ in rows) for v, _ in rows}
        best = max(count.values())
        out.append(min((t, v) for v, t in rows if count[v] == best)[1])
    return out


@pytest.mark.parametrize("n_values", [2, 40])  # dense table / pair factorize
def test_group_mode_ties_go_to_earliest_time(n_values):
    from utilsforecast.preprocessing._axes import _group_mode

    rng = np.random.default_rng(n_values)
    codes = rng.integers(0, 5, 400)
    values = rng.integers(0, n_values, 400)
    times = rng.permutation(400)
    got = _group_mode(codes, values, times, 5)
    assert list(got) == _mode_by_hand(codes, values, times, 5)


@pytest.mark.parametrize("fn,ref", [("group_min", np.min), ("group_max", np.max)])
@pytest.mark.parametrize("grouped", [True, False])
def test_group_reduce_grouped_and_shuffled_rows(fn, ref, grouped):
    from utilsforecast.preprocessing import _axes

    rng = np.random.default_rng(0)
    codes = rng.integers(0, 6, 100)
    codes = np.sort(codes) if grouped else codes
    values = rng.integers(-50, 50, 100)
    got = getattr(_axes, fn)(codes, values, 6)
    assert list(got) == [ref(values[codes == c]) for c in range(6)]


def test_per_distinct_dense_and_sparse_ranges_match_fn():
    from utilsforecast.preprocessing._tz import per_distinct

    # dense range (11 is not in the data but fn runs on it) and sparse range
    for values in (np.array([10, 12, 12, 13]), np.array([5, 10**9, 5])):
        assert list(per_distinct(lambda u: u * 2, values)) == list(values * 2)
    assert per_distinct(lambda u: u, np.array([], dtype=np.int64)).size == 0


def test_to_instants_dense_range_across_dst_gap():
    from utilsforecast.preprocessing._tz import to_instants

    # every second from 01:00 to 03:30 on 2024-03-10 in New York: 02:xx doesn't exist
    start = int(np.datetime64("2024-03-10T01:00:00", "s").astype("int64"))
    wall = np.arange(start, start + 9000)  # dense: per_distinct skips factorize
    first, second = to_instants(wall, "s", "America/New_York")
    ref = (
        pd.DatetimeIndex(wall.astype("M8[s]"))
        .tz_localize("America/New_York", nonexistent="shift_forward")
        .asi8
    )
    assert (first == ref).all() and (second == ref).all()
    assert len(np.unique(first)) < wall.size  # the skipped 02:xx hour collapsed


@pytest.mark.parametrize(
    "ids", [["b", "a", "b", "c"], [3, 1, 3, 2], pd.Categorical(["b", "a", "b", "c"])]
)
def test_series_codes_polars_matches_pandas(ids):
    from utilsforecast.preprocessing._frames import series_codes

    pdf = pd.DataFrame({"unique_id": ids})
    pl_uids, pl_codes = series_codes(pl.from_pandas(pdf), "unique_id")
    pd_uids, pd_codes = series_codes(pdf, "unique_id")
    assert list(pl_codes) == list(pd_codes)
    assert [str(u) for u in pl_uids.to_list()] == [str(u) for u in pd_uids.to_list()]


def test_polars_uint32_row_index_as_numpy_index():
    from utilsforecast.preprocessing._frames import series_codes

    # many series, reversed: codes come from polars' UInt32 row index
    n = 5000
    ids = [f"s{i:05d}" for i in range(n)]
    pdf = pd.DataFrame({"unique_id": ids[::-1] * 2, "ds": [1] * n + [3] * n, "y": 1.0})
    pl_uids, pl_codes = series_codes(pl.from_pandas(pdf), "unique_id")
    pd_uids, pd_codes = series_codes(pdf, "unique_id")
    assert (pl_codes == pd_codes).all() and pl_uids.to_list() == pd_uids.to_list()
    res = fill_gaps(pl.from_pandas(pdf), freq=1)
    assert to_rows(res) == to_rows(fill_gaps(pdf, freq=1))
