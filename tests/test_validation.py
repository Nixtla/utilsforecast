import datetime
import re

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest
from conftest import assert_raises_with_message

from utilsforecast.compat import POLARS_INSTALLED
from utilsforecast.validation import (
    _check_freq,
    _is_dt_dtype,
    _is_int_dtype,
    check_horizon,
    ensure_time_dtype,
    group_keys,
    validate_format,
    validate_freq,
)


def test_dtypes():
    assert _is_int_dtype(pd.Series([1, 2]))
    assert _is_int_dtype(pd.Index([1, 2], dtype="uint8"))
    assert not _is_int_dtype(pd.Series([1.0]))
    assert _is_dt_dtype(pd.to_datetime(["2000-01-01"]))
    assert _is_dt_dtype(pd.to_datetime(["2000-01-01"], utc=True))
    assert _is_dt_dtype(pd.to_datetime(["2000-01-01"]).tz_localize("America/New_York"))
    assert not _is_dt_dtype(pd.Series(pd.to_timedelta([1], unit="D")))


def test_dtypes_arrow():
    assert _is_dt_dtype(pd.to_datetime(["2000-01-01"]).astype("datetime64[s]"))
    assert _is_int_dtype(pd.Series([1, 2], dtype="int32[pyarrow]"))
    assert _is_dt_dtype(pd.to_datetime(["2000-01-01"]).astype("timestamp[ns][pyarrow]"))
    assert _is_int_dtype(pl.Series([1, 2]))
    assert _is_int_dtype(pl.Series([1, 2], dtype=pl.UInt8))


def test_dtypes_polars():
    assert not _is_int_dtype(pl.Series([1.0]))
    assert _is_dt_dtype(pl.Series([datetime.date(2000, 1, 1)]))
    assert _is_dt_dtype(pl.Series([datetime.datetime(2000, 1, 1)]))
    assert _is_dt_dtype(
        pl.Series([datetime.datetime(2000, 1, 1, tzinfo=datetime.timezone.utc)])
    )


def test_ensure_time_dtype():
    pd.testing.assert_frame_equal(
        ensure_time_dtype(pd.DataFrame({"ds": ["2000-01-01"]})),
        pd.DataFrame({"ds": pd.to_datetime(["2000-01-01"])}),
    )
    df = pd.DataFrame({"ds": [1, 2]})
    assert df is ensure_time_dtype(df)
    assert_raises_with_message(
        ensure_time_dtype,
        "Please make sure that it contains valid timestamps",
        pd.DataFrame({"ds": ["2000-14-14"]}),
    )
    pl.testing.assert_frame_equal(
        ensure_time_dtype(pl.DataFrame({"ds": ["2000-01-01"]})),
        pl.DataFrame().with_columns(ds=pl.datetime(2000, 1, 1)),
    )
    df = pl.DataFrame({"ds": [1, 2]})
    assert df is ensure_time_dtype(df)
    assert_raises_with_message(
        ensure_time_dtype,
        "Please make sure that it contains valid timestamps",
        pl.DataFrame({"ds": ["hello"]}),
    )


def test_validate_format():
    assert_raises_with_message(validate_format, "got <class 'int'>", 1)
    constructors = [pd.DataFrame]
    if POLARS_INSTALLED:
        constructors.append(pl.DataFrame)
    for constructor in constructors:
        df = constructor({"unique_id": [1]})
        assert_raises_with_message(validate_format, "missing: ['ds', 'y']", df)
        df = constructor({"unique_id": [1], "time": ["x"], "y": [1]})
        assert_raises_with_message(
            validate_format,
            "('time') should have either timestamps or integers",
            df,
            time_col="time",
        )
        for time in [1, datetime.datetime(2000, 1, 1)]:
            df = constructor({"unique_id": [1], "ds": [time], "sales": ["x"]})
            assert_raises_with_message(
                validate_format,
                "('sales') should have a numeric data type",
                df,
                target_col="sales",
            )


@pytest.mark.parametrize(
    "ids",
    [
        pd.Series(["a", None]),
        pd.Series(["a", np.nan]),
        pd.Series(["a", None], dtype="string[pyarrow]"),
        pd.Series(["a", np.nan], dtype="category"),
        pd.Series([1, None], dtype="Int64"),
        pd.Series([1.0, np.nan]),
        pl.Series(["a", None]),
        pl.Series(["a", None], dtype=pl.Categorical),
        pl.Series([1, None]),
    ],
)
@pytest.mark.parametrize("target_col", ["y", None])
def test_validate_format_null_ids(ids, target_col):
    constructor = pd.DataFrame if isinstance(ids, pd.Series) else pl.DataFrame
    df = constructor({"uid": ids, "ds": [1, 2], "y": [1.0, 2.0]})
    with pytest.raises(ValueError, match=r"The id column \('uid'\) contains null"):
        validate_format(df, id_col="uid", target_col=target_col)


@pytest.mark.parametrize(
    "times",
    [
        pd.Series(pd.to_datetime(["2000-01-01", None])),
        pd.Series([datetime.date(2000, 1, 1), None], dtype="date32[pyarrow]"),
        pd.Series([1, None], dtype="Int64"),
        pd.Series([1, None]),
        pl.Series([datetime.datetime(2000, 1, 1), None]),
        pl.Series([datetime.date(2000, 1, 1), None]),
        pl.Series([1, None]),
    ],
)
@pytest.mark.parametrize("target_col", ["y", None])
def test_validate_format_null_times(times, target_col):
    constructor = pd.DataFrame if isinstance(times, pd.Series) else pl.DataFrame
    df = constructor({"unique_id": [1, 1], "time": times, "y": [1.0, 2.0]})
    with pytest.raises(ValueError, match=r"The time column \('time'\) contains null"):
        validate_format(df, time_col="time", target_col=target_col)


def test_validate_freq():
    assert_raises_with_message(
        validate_freq, "provide a valid integer", pd.Series([1, 2]), "D"
    )
    assert_raises_with_message(
        validate_freq,
        "provide a valid pandas or polars offset",
        pd.to_datetime(["2000-01-01"]).to_series(),
        1,
    )
    assert_raises_with_message(
        validate_freq, "provide a valid integer", pl.Series([1, 2]), "1d"
    )
    assert_raises_with_message(
        validate_freq,
        "provide a valid pandas or polars offset",
        pl.Series([datetime.datetime(2000, 1, 1)]),
        1,
    )
    assert_raises_with_message(
        validate_freq,
        "valid polars offset",
        pl.Series([datetime.datetime(2000, 1, 1)]),
        "D",
    )


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize(
    "ds",
    [
        ["2020-01-01T00:00:00+01:00", "2020-01-02T00:00:00+02:00"],
        ["2020-01-01T00:00:00+01:00", "2020-01-02T00:00:00"],
    ],
)
def test_ensure_time_dtype_mixed_offsets(constructor, ds):
    with pytest.raises(ValueError, match="multiple UTC offsets"):
        ensure_time_dtype(constructor({"ds": ds}))


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("odd", ["2020-01-01 11:00+02:00", "2020-01-01 11:00"])
def test_ensure_time_dtype_odd_offset_among_repeats(constructor, odd):
    # offsets are checked on distinct values, so a single odd row must still raise
    ds = ["2020-01-01 10:00+01:00", None] * 500 + [odd]
    with pytest.raises(ValueError, match="multiple UTC offsets"):
        ensure_time_dtype(constructor({"ds": ds}))


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_ensure_time_dtype_offset_spellings_among_repeats(constructor):
    ds = ["2020-01-01 10:00+01:00", "2020-01-01 11:00+0100", None] * 500
    out = nw.from_native(ensure_time_dtype(constructor({"ds": ds})))["ds"]
    # backends spell the +01:00 zone differently, so check the wall clock and UTC
    assert out.dt.hour().drop_nulls().unique().sort().to_list() == [10, 11]
    utc = out.dt.convert_time_zone("UTC")
    assert utc.dt.hour().drop_nulls().unique().sort().to_list() == [9, 10]
    assert out.null_count() == 500


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize(
    "ds, tz",
    [
        (["2020-01-01 10:00+01:00", "2020-01-02 10:00+01:00"], 1),
        (["2020-01-01T10:00:00-0500", None], -5),
        (["2020-01-01T10:00:00-05", None], -5),
        (["2020-01-01T10:00:00Z"], 0),
        (["2020-01-01 10:00+01", "2020-01-02 10:00+01"], 1),
        (["2020-01-01 10:00:00 +01:00"], 1),
        (["2020-01-01T10:00:00"], None),
    ],
)
def test_ensure_time_dtype_keeps_offset(constructor, ds, tz):
    out = nw.from_native(ensure_time_dtype(constructor({"ds": ds})))["ds"]
    assert out.dt.hour().to_list()[0] == 10
    first = out.to_list()[0]
    if tz is None:
        assert first.tzinfo is None
    else:
        assert first.utcoffset() == datetime.timedelta(hours=tz)


def test_ensure_time_dtype_mixed_formats_polars():
    df = pl.DataFrame({"ds": ["2020-01-01", "01/02/2020"]})
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(df)


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_validate_format_bool_target(constructor):
    df = constructor({"unique_id": [1], "ds": [1], "y": [True]})
    with pytest.raises(ValueError, match=r"\('y'\) should have a numeric data type"):
        validate_format(df)


@pytest.mark.parametrize(
    "times, freq",
    [
        (pd.Series([1, 2]), True),
        (pl.Series([1, 2]), True),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "1"),
    ],
)
def test_validate_freq_rejects(times, freq):
    with pytest.raises(ValueError):
        validate_freq(times, freq)


@pytest.mark.parametrize("freq", ["1mo_saturating", "1d12h", "-1d"])
def test_validate_freq_polars_accepts(freq):
    validate_freq(pl.Series([datetime.datetime(2000, 1, 1)]), freq)


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_ensure_time_dtype_unknown_offset_spelling(constructor):
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(constructor({"ds": ["2020-01-01 10:00 UTC"]}))


def test_ensure_time_dtype_half_hour_offset():
    ds = ["2020-01-01T10:00:00+05:30"]
    out = ensure_time_dtype(pd.DataFrame({"ds": ds}))["ds"]
    assert out.dt.hour.tolist() == [10]
    assert out.iloc[0].utcoffset() == datetime.timedelta(hours=5, minutes=30)
    with pytest.raises(ValueError, match="named time zone such as 'Asia/Kolkata'"):
        ensure_time_dtype(pl.DataFrame({"ds": ds}))


def test_ensure_time_dtype_non_string_object_row():
    # the offset strip turns non-strings into nulls, which mustn't become NaT
    ds = ["2000-01-01 10:00+01:00"] * 1000
    ds[500] = datetime.datetime(2000, 1, 1)
    with pytest.raises(ValueError):
        ensure_time_dtype(pd.DataFrame({"ds": ds}))


_PARITY_DATA = {
    "int": {"unique_id": [1, 1], "ds": [1, 2], "y": [1.0, 2.0]},
    "dt": {
        "unique_id": [1, 1],
        "ds": [datetime.datetime(2000, 1, 1), datetime.datetime(2000, 1, 2)],
        "y": [1, 2],
    },
    "str_ds": {"unique_id": [1, 1], "ds": ["2000-01-01", "2000-01-02"], "y": [1, 2]},
    "offset_ds": {
        "unique_id": [1, 1],
        "ds": ["2000-01-01T10:00+01:00", "2000-01-02T10:00+01:00"],
        "y": [1, 2],
    },
    "mixed_offset_ds": {
        "unique_id": [1, 1],
        "ds": ["2000-01-01T10:00+01:00", "2000-01-02T10:00+02:00"],
        "y": [1, 2],
    },
    "dmy_ds": {"unique_id": [1, 1], "ds": ["31-12-2020", "01-01-2021"], "y": [1, 2]},
    "bad_str_ds": {"unique_id": [1, 1], "ds": ["hello", "x"], "y": [1, 2]},
    "float_ds": {"unique_id": [1, 1], "ds": [1.0, 2.0], "y": [1, 2]},
    "null_id": {"unique_id": ["a", None], "ds": [1, 2], "y": [1, 2]},
    "null_ds": {"unique_id": [1, 1], "ds": [1, None], "y": [1, 2]},
    "str_y": {"unique_id": [1, 1], "ds": [1, 2], "y": ["a", "b"]},
    "bool_y": {"unique_id": [1, 1], "ds": [1, 2], "y": [True, False]},
}


def _outcome(fn, *args):
    try:
        fn(*args)
    except Exception as e:
        return type(e)
    return None


@pytest.mark.parametrize(
    "data, fn",
    [(k, validate_format) for k in _PARITY_DATA]
    + [
        (k, ensure_time_dtype)
        for k in [
            "int",
            "dt",
            "str_ds",
            "offset_ds",
            "mixed_offset_ds",
            "dmy_ds",
            "bad_str_ds",
            "float_ds",
        ]
    ],
)
def test_backend_parity(data, fn):
    pd_out = _outcome(fn, pd.DataFrame(_PARITY_DATA[data]))
    pl_out = _outcome(fn, pl.DataFrame(_PARITY_DATA[data]))
    assert pd_out == pl_out


@pytest.mark.parametrize(
    "data, freq",
    [
        ("int", 1),
        ("int", "1d"),
        ("int", True),
        ("dt", 1),
        ("dt", "1d"),
        ("dt", True),
    ],
)
def test_validate_freq_parity(data, freq):
    df = _PARITY_DATA[data]
    pd_out = _outcome(validate_freq, pd.Series(df["ds"]), freq)
    pl_out = _outcome(validate_freq, pl.Series(df["ds"]), freq)
    assert pd_out == pl_out


@pytest.mark.parametrize(
    "constructor, ds",
    [
        (pd.DataFrame, ["31-12-2020", "01-01-2021"]),
        (pl.DataFrame, ["31-12-2020", "01-01-2021"]),
        # polars can't infer month-first dates, on main too
        (pd.DataFrame, ["12-31-2020", "01-01-2021"]),
    ],
)
def test_ensure_time_dtype_dash_dates(constructor, ds):
    out = nw.from_native(ensure_time_dtype(constructor({"ds": ds})))["ds"]
    assert out.dtype == nw.Datetime
    assert out.dt.year().to_list()[0] == 2020


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_ensure_time_dtype_unparsed_row_raises(constructor):
    # pandas reads "" as NaT instead of failing like polars
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(constructor({"ds": ["2000-01-01", ""]}))


_SHORTCUT_DS = [
    ["2020-01-01", "2020-01-02"],
    ["2020-01-01 10:00:00", "2020-01-02 11:30:00"],
    ["2020-01-01T10:00", "2020-01-02T11:30"],
    ["2020-01-01 10:00:00.123", "2020-01-02 11:30:00.456"],
    ["31-12-2020", "01-01-2021"],
    ["2020-01-01 10:00:00Z", "2020-01-02 11:30:00Z"],
    ["2020-01-01T10:00:00+01:00", "2020-01-02T11:30:00+01:00"],
    ["2020-01-01 10:00 -05", "2020-01-02 11:30 -05"],
    ["2020-01-01T10:00:00.123-0500", "2020-01-02T11:30:00.456-0500"],
]


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("ds", _SHORTCUT_DS)
def test_ensure_time_dtype_shortcuts_match_full_scan(constructor, ds):
    # the first string picks a shortcut; a leading null turns them off
    fast = nw.from_native(ensure_time_dtype(constructor({"ds": ds})))["ds"]
    slow = nw.from_native(ensure_time_dtype(constructor({"ds": [None] + ds})))["ds"]
    assert fast.dtype == slow.dtype
    assert fast.to_list() == slow.to_list()[1:]


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize(
    "odd",
    [
        "2020-03-01 10:00:00+02:00",  # another offset
        "2020-03-01 10:00:00-01:00",
        "2020-03-01 10:00:00",  # no offset
        "2020-03-01+01:00",  # no time of day
        "2020-03-01 10:00:0+01:00",
    ],
)
@pytest.mark.parametrize("first", [True, False])
def test_ensure_time_dtype_odd_offset_among_distinct(constructor, odd, first):
    # every string is distinct, but their tails aren't: one odd tail must raise
    ds = [f"2020-01-{d:02d} 10:00:00+01:00" for d in range(1, 29)]
    ds = [odd] + ds if first else ds + [odd]
    with pytest.raises(ValueError, match="multiple UTC offsets"):
        ensure_time_dtype(constructor({"ds": ds}))


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("offset", ["Z", "+01:00", " +01", "-0500"])
def test_ensure_time_dtype_offset_after_naive(constructor, offset):
    # the strings parse without looking for offsets only if none has one
    ds = [f"2020-01-{d:02d} 10:00:00" for d in range(1, 29)]
    ds.append("2020-03-01 10:00:00" + offset)
    with pytest.raises(ValueError, match="multiple UTC offsets"):
        ensure_time_dtype(constructor({"ds": ds}))


def test_ensure_time_dtype_lowercase_z_then_offset():
    # pandas reads `Z` as naive after a first string that ends in `z`
    ds = ["2020-01-01T10:00:00z", "2020-01-02T10:00:00Z"]
    with pytest.raises(ValueError, match="multiple UTC offsets"):
        ensure_time_dtype(pd.DataFrame({"ds": ds}))


def test_ensure_time_dtype_polars_mixed_iso_formats():
    # the first string's format is only a hint: polars still infers the rest
    ds = pl.Series("ds", ["2020-01-01 10:00:00", "2020-01-02", "2020-01-03T11:30"])
    out = ensure_time_dtype(ds.to_frame())["ds"]
    polars.testing.assert_series_equal(out, ds.str.to_datetime())


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("offset", ["", "Z", "+01:00"])
def test_ensure_time_dtype_corrupt_digit(constructor, offset):
    # polars < 1.29 reads `z` as a digit when it's given a format
    ds = ["2020-01-01 10:00:00" + offset, "20z0-01-02 10:00:00" + offset]
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(constructor({"ds": ds}))


# --- input contract: validate_format, group_keys, check_horizon, _check_freq ---

_D1, _D2, _D3 = (datetime.datetime(2000, 1, d) for d in (1, 2, 3))
_VALID = {
    "unique_id": ["a", "a", "b"],
    "ds": [1, 2, 1],
    "y": [1.0, 2.0, 3.0],
    "x": [1, 2, 3],
}
# name -> (data, validate_format kwargs, expected error fragment or None if valid)
_CONTRACT_CASES = {
    "valid": (_VALID, {}, None),
    "valid_dt": ({**_VALID, "ds": [_D1, _D2, _D1]}, {}, None),
    "valid_cutoff": (
        {**_VALID, "cutoff": [0, 0, 0]},
        {"cutoff_col": "cutoff", "unique": True, "sorted": True},
        None,
    ),
    "cutoff_absent": (_VALID, {"cutoff_col": "cutoff"}, None),
    "missing_time": ({"unique_id": [1], "y": [1.0]}, {}, "missing: ['ds']"),
    "missing_target": ({"unique_id": [1], "ds": [1]}, {}, "missing: ['y']"),
    "missing_value": (_VALID, {"value_cols": ["z"]}, "missing: ['z']"),
    "valid_value": (_VALID, {"value_cols": ["x"]}, None),
    "no_target": ({"unique_id": [1], "ds": [1]}, {"target_col": None}, None),
    "null_id": ({**_VALID, "unique_id": ["a", None, "b"]}, {}, "contains null"),
    "null_time": ({**_VALID, "ds": [1, None, 1]}, {}, "contains null"),
    "null_cutoff": (
        {**_VALID, "cutoff": [0, None, 0]},
        {"cutoff_col": "cutoff"},
        "column 'cutoff' contains null",
    ),
    "float_time": ({**_VALID, "ds": [1.0, 2.0, 1.0]}, {}, "timestamps or integers"),
    "str_time": ({**_VALID, "ds": ["1", "2", "1"]}, {}, "timestamps or integers"),
    "duration_time": (
        {**_VALID, "ds": [datetime.timedelta(days=d) for d in (1, 2, 1)]},
        {},
        "timestamps or integers",
    ),
    "cutoff_kind": (
        {**_VALID, "cutoff": [_D1, _D1, _D1]},
        {"cutoff_col": "cutoff"},
        "column 'cutoff' must have the same kind",
    ),
    "bool_target": ({**_VALID, "y": [True, False, True]}, {}, "numeric data type"),
    "str_target": ({**_VALID, "y": ["a", "b", "c"]}, {}, "numeric data type"),
    "bool_value": (
        {**_VALID, "x": [True, False, True]},
        {"value_cols": ["x"]},
        "column 'x' must be numeric",
    ),
    "str_value": (
        {**_VALID, "x": ["a", "b", "c"]},
        {"value_cols": ["x"]},
        "column 'x' must be numeric",
    ),
    "duplicates": (
        {**_VALID, "ds": [1, 1, 1]},
        {"unique": True},
        "duplicated rows",
    ),
    "duplicates_not_checked": ({**_VALID, "ds": [1, 1, 1]}, {}, None),
    # sorting is checked first; duplicates still get their own error
    "duplicates_sorted": (
        {**_VALID, "ds": [1, 1, 1]},
        {"unique": True, "sorted": True},
        "duplicated rows",
    ),
    "unsorted_unique": (
        {**_VALID, "ds": [2, 1, 1]},
        {"unique": True, "sorted": True},
        "must be sorted",
    ),
    "duplicates_across_cutoffs": (
        {"unique_id": [1, 1], "ds": [1, 1], "y": [1.0, 2.0], "cutoff": [0, 1]},
        {"cutoff_col": "cutoff", "unique": True},
        None,
    ),
    "unsorted_times": (
        {**_VALID, "ds": [2, 1, 1]},
        {"sorted": True},
        "must be sorted",
    ),
    "unsorted_ids": (
        {**_VALID, "unique_id": ["b", "b", "a"]},
        {"sorted": True},
        "must be sorted",
    ),
    "split_ids": (
        {"unique_id": ["a", "b", "a"], "ds": [1, 1, 2], "y": [1.0, 2.0, 3.0]},
        {"sorted": True},
        "must be sorted",
    ),
    "unsorted_cutoffs": (
        {**_VALID, "cutoff": [1, 1, 0]},
        {"cutoff_col": "cutoff", "sorted": True},
        "must be sorted",
    ),
    "sorted_singletons": (
        {"unique_id": ["a", "b", "c"], "ds": [3, 2, 1], "y": [1.0, 2.0, 3.0]},
        {"sorted": True},
        None,
    ),
    "sorted_dt": ({**_VALID, "ds": [_D1, _D3, _D2]}, {"sorted": True}, None),
}


def _check(df, kwargs):
    return validate_format(
        df, id_col="unique_id", time_col="ds", target_col="y", **kwargs
    )


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
@pytest.mark.parametrize("case", list(_CONTRACT_CASES))
def test_validate_format_contract(constructor, case):
    data, kwargs, err = _CONTRACT_CASES[case]
    kwargs = {"target_col": "y", **kwargs}
    df = constructor(data)
    if err is None:
        validate_format(df, id_col="unique_id", time_col="ds", **kwargs)
        return
    with pytest.raises(ValueError, match=re.escape(err)) as exc:
        validate_format(
            df, id_col="unique_id", time_col="ds", name="train_df", **kwargs
        )
    assert str(exc.value).startswith("`train_df`: ")


@pytest.mark.parametrize("case", list(_CONTRACT_CASES))
def test_validate_format_parity(case):
    data, kwargs, _ = _CONTRACT_CASES[case]
    pd_out = _outcome(lambda df: _check(df, kwargs), pd.DataFrame(data))
    pl_out = _outcome(lambda df: _check(df, kwargs), pl.DataFrame(data))
    assert pd_out == pl_out


def test_validate_format_not_a_frame():
    with pytest.raises(ValueError, match=r"^`df`: .*got <class 'dict'>"):
        validate_format(_VALID, id_col="unique_id", time_col="ds")


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_validate_format_returns_group_keys(constructor):
    df = constructor({**_VALID, "cutoff": [0, 0, 0]})
    assert _check(df, {}) == ["unique_id"]
    assert _check(df, {"cutoff_col": "cutoff"}) == ["cutoff", "unique_id"]
    assert _check(df, {"cutoff_col": "other"}) == ["unique_id"]


def test_validate_format_sorted_categorical_ids():
    # categories sort by their order, like counts_by_id does
    ids = pd.Categorical(["b", "b", "a"], categories=["b", "a"])
    df = pd.DataFrame({"unique_id": ids, "ds": [1, 2, 1], "y": [1.0, 2.0, 3.0]})
    _check(df, {"sorted": True})


@pytest.mark.parametrize("arrow", [False, True])
def test_validate_format_sorted_tz_aware(arrow):
    ds = pd.to_datetime(["2000-01-01", "2000-01-02"]).tz_localize("America/New_York")
    df = pd.DataFrame({"unique_id": [1, 1], "ds": ds, "y": [1.0, 2.0]})
    if arrow:
        df = df.convert_dtypes(dtype_backend="pyarrow")
    _check(df, {"sorted": True})
    with pytest.raises(ValueError, match="must be sorted"):
        _check(df.iloc[::-1], {"sorted": True})


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_group_keys(constructor):
    df = constructor({"unique_id": [1], "cutoff": [1]})
    assert group_keys(df, "unique_id", "cutoff") == ["cutoff", "unique_id"]
    assert group_keys(df, "unique_id", "other") == ["unique_id"]


def test_get_group_cols_is_group_keys():
    from utilsforecast.losses import _get_group_cols
    from utilsforecast.losses._spec import _get_group_cols as spec_get_group_cols

    assert _get_group_cols is group_keys
    assert spec_get_group_cols is group_keys
    df = pd.DataFrame({"unique_id": [1], "cutoff": [1]})
    assert _get_group_cols(df=df, id_col="unique_id", cutoff_col="cutoff") == [
        "cutoff",
        "unique_id",
    ]


@pytest.mark.parametrize("h", [0, 1, 12, np.int64(3)])
def test_check_horizon_accepts(h):
    check_horizon(h)


@pytest.mark.parametrize("h", [-1, 1.0, True, np.bool_(True), "1", None])
def test_check_horizon_rejects(h):
    with pytest.raises(ValueError, match=r"^`horizon`: "):
        check_horizon(h, name="horizon")


def test_check_horizon_allow_zero():
    with pytest.raises(ValueError, match=">= 1"):
        check_horizon(0, allow_zero=False)
    check_horizon(1, allow_zero=False)


@pytest.mark.parametrize(
    "times, freq",
    [
        (pd.Series([1, 2]), 1.0),
        (pd.Series([1, 2]), None),
        (pd.to_datetime(["2000-01-01"]).to_series(), "not_a_freq"),
        (pd.to_datetime(["2000-01-01"]).to_series(), None),
        (pd.Series(["2000-01-01"]), "D"),
        (pl.Series(["2000-01-01"]), "1d"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), pd.offsets.Day()),
        (pl.Series([1, 2]), 1.0),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "1i"),
        # units polars doesn't have, nor the `_saturating` suffix since polars 1.0
        (pl.Series([datetime.datetime(2000, 1, 1)]), "15min"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "1sec"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "1mo_saturating"),
        # steps finer than the column, which polars truncates
        (pl.Series([datetime.date(2000, 1, 1)]), "1h"),
        (pl.Series([datetime.date(2000, 1, 1)]), "1d1h"),
        (pl.Series([datetime.date(2000, 1, 1)]), "1mo1h"),
        (pl.Series([datetime.datetime(2000, 1, 1)]).cast(pl.Datetime("ms")), "1us"),
    ],
)
def test_check_freq_rejects(times, freq):
    with pytest.raises(ValueError):
        _check_freq(times, freq)


@pytest.mark.parametrize(
    "times, freq",
    [
        (pd.Series([1, 2]), 1),
        (pd.Series([1, 2]), np.int64(2)),
        (pd.to_datetime(["2000-01-01"]).to_series(), "D"),
        (pd.to_datetime(["2000-01-01"]).to_series(), pd.offsets.MonthEnd()),
        (pd.to_datetime(["2000-01-01"]), "D"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "1d"),
        (pl.Series([datetime.date(2000, 1, 1)]), "48h"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "-1h30m"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "2w3d"),
        (pl.Series([datetime.date(2000, 1, 1)]), "1mo1d"),
        (pl.Series([datetime.datetime(2000, 1, 1)]).cast(pl.Datetime("ms")), "1ms"),
        (pl.Series([1, 2]), 1),
    ],
)
def test_check_freq_accepts(times, freq):
    _check_freq(times, freq)


@pytest.mark.parametrize(
    "data, freq",
    [
        ("int", 1.0),
        ("int", None),
        ("dt", None),
        ("dt", 1.5),
        ("str_ds", "1d"),
    ],
)
def test_check_freq_parity(data, freq):
    ds = _PARITY_DATA[data]["ds"]
    assert _outcome(_check_freq, pd.Series(ds), freq) == _outcome(
        _check_freq, pl.Series(ds), freq
    )


def test_validate_format_caller_names():
    from utilsforecast.plotting import plot_series
    from utilsforecast.rectify import align_rectify_features, compute_rectify_residuals

    good = pd.DataFrame({"unique_id": [1], "ds": [1], "y": [1.0], "m": [1.0]})
    bad = pd.DataFrame({"unique_id": [1], "ds": [1.5], "m": [1.0]})
    with pytest.raises(ValueError, match=r"^`forecasts_df`: "):
        compute_rectify_residuals(good, bad, models=["m"])
    with pytest.raises(ValueError, match=r"^`residuals_df`: "):
        align_rectify_features(bad, np.zeros((1, 1)), models=["m"])
    with pytest.raises(ValueError, match=r"^`forecasts_df`: "):
        plot_series(forecasts_df=bad)


def test_validate_format_name():
    with pytest.raises(ValueError, match=r"^`forecasts_df`: "):
        validate_format(pd.DataFrame({"unique_id": [1]}), name="forecasts_df")


def test_validate_format_sorted_mixed_type_ids():
    df = pd.DataFrame({"id": [1, 1, "a"], "ds": [1, 2, 1]})
    with pytest.raises(ValueError, match=r"^`df`: column 'id' has mixed types"):
        validate_format(df, id_col="id", time_col="ds", target_col=None, sorted=True)


@pytest.mark.parametrize(
    "times, freq",
    [
        (pd.Series([1, 2]), 0),
        (pl.Series([1, 2]), 0),
        (pd.to_datetime(["2000-01-01"]).to_series(), "0D"),
        (pd.to_datetime(["2000-01-01"]).to_series(), pd.offsets.Day(0)),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "0d"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "0d0h"),
    ],
)
def test_check_freq_rejects_zero(times, freq):
    with pytest.raises(ValueError, match=r"^`freq`: .*zero"):
        _check_freq(times, freq)


@pytest.mark.parametrize(
    "times, freq",
    [
        (pd.Series([1, 2]), -1),
        (pd.to_datetime(["2000-01-01"]).to_series(), "-1D"),
        (pl.Series([datetime.datetime(2000, 1, 1)]), "-1d"),
    ],
)
def test_check_freq_accepts_negative(times, freq):
    _check_freq(times, freq)


def test_check_freq_name_prefix():
    with pytest.raises(ValueError, match=r"^`step`: "):
        _check_freq(pd.Series([1, 2]), "D", name="step")
