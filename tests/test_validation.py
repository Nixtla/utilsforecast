import datetime

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest
from conftest import assert_raises_with_message

from utilsforecast.compat import POLARS_INSTALLED
from utilsforecast.validation import (
    _is_dt_dtype,
    _is_int_dtype,
    ensure_time_dtype,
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
