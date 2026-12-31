import datetime
import re
from decimal import Decimal

import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pyarrow as pa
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
    assert _is_int_dtype(pd.Series(pd.arrays.SparseArray([1, 2])))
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


def test_dtypes_arrow_tz():
    times = pd.Series(pd.to_datetime(["2000-01-01"]))
    for tz in ["America/New_York", "Etc/GMT+1"]:
        assert _is_dt_dtype(times.astype(f"timestamp[ns, tz={tz}][pyarrow]"))
    assert not _is_dt_dtype(pd.Series([datetime.time(1)], dtype="time64[ns][pyarrow]"))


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
        (
            assert_raises_with_message(
                validate_format,
                "('time') should have either timestamps or integers",
                df,
                time_col="time",
            ),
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


@pytest.mark.parametrize("dtype", ["float16", "halffloat[pyarrow]"])
def test_validate_format_float16_target(dtype):
    # older narwhals versions report these dtypes as Unknown
    df = pd.DataFrame({"unique_id": [1, 1], "ds": [1, 2], "y": [1.0, 2.0]})
    validate_format(df.astype({"y": dtype}))


def test_validate_freq():
    assert_raises_with_message(
        validate_freq, "provide a valid integer", pd.Series([1, 2]), "D"
    )
    (
        assert_raises_with_message(
            validate_freq,
            "provide a valid pandas or polars offset",
            pd.to_datetime(["2000-01-01"]).to_series(),
            1,
        ),
    )
    assert_raises_with_message(
        validate_freq, "provide a valid integer", pl.Series([1, 2]), "1d"
    )
    (
        assert_raises_with_message(
            validate_freq,
            "provide a valid pandas or polars offset",
            pl.Series([datetime.datetime(2000, 1, 1)]),
            1,
        ),
    )
    (
        assert_raises_with_message(
            validate_freq,
            "valid polars offset",
            pl.Series([datetime.datetime(2000, 1, 1)]),
            "D",
        ),
    )


def test_ensure_time_dtype_mixed_formats_polars():
    df = pl.DataFrame({"ds": ["2020-01-01", "01/02/2020"]})
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(df)


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_validate_format_bool_target(constructor):
    df = constructor({"unique_id": [1], "ds": [1], "y": [True]})
    with pytest.raises(ValueError, match=r"\('y'\) should have a numeric data type"):
        validate_format(df)


def test_validate_format_arrow_decimal256_target():
    target = pd.Series([Decimal("1.5")], dtype=pd.ArrowDtype(pa.decimal256(10, 2)))
    validate_format(pd.DataFrame({"unique_id": [1], "ds": [1], "y": target}))


@pytest.mark.parametrize("dtype", ["float16", "float64", "int64"])
def test_validate_format_sparse_target(dtype):
    target = pd.Series(pd.arrays.SparseArray([1], dtype=dtype))
    validate_format(pd.DataFrame({"unique_id": [1], "ds": [1], "y": target}))


def test_validate_format_sparse_bool_target():
    target = pd.Series(pd.arrays.SparseArray([True], dtype="bool"))
    df = pd.DataFrame({"unique_id": [1], "ds": [1], "y": target})
    with pytest.raises(ValueError, match=r"\('y'\) should have a numeric data type"):
        validate_format(df)


@pytest.mark.parametrize(
    "values",
    [
        pd.Series(np.array([1.0], dtype=np.float16)),
        pd.Series([Decimal("1.5")], dtype=pd.ArrowDtype(pa.decimal256(10, 2))),
    ],
)
def test_validate_format_unknown_numeric_value_cols(values):
    df = pd.DataFrame({"unique_id": [1], "ds": [1], "y": [1.0], "x": values})
    validate_format(df, value_cols=["x"])


def test_validate_format_sparse_value_col():
    df = pd.DataFrame({"unique_id": [1], "ds": [1], "y": [1.0]})
    df["x"] = pd.arrays.SparseArray([1.0])
    with pytest.raises(ValueError, match="column 'x' must be numeric"):
        validate_format(df, value_cols=["x"])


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


_PARITY_DATA = {
    "int": {"unique_id": [1, 1], "ds": [1, 2], "y": [1.0, 2.0]},
    "dt": {
        "unique_id": [1, 1],
        "ds": [datetime.datetime(2000, 1, 1), datetime.datetime(2000, 1, 2)],
        "y": [1, 2],
    },
    "str_ds": {"unique_id": [1, 1], "ds": ["2000-01-01", "2000-01-02"], "y": [1, 2]},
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
        for k in ["int", "dt", "str_ds", "bad_str_ds", "float_ds"]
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


def test_ensure_time_dtype_mixed_offsets_pandas():
    # pandas < 3 returns an object column instead of raising
    ds = ["2020-01-01T00:00:00+01:00", "2020-01-02T00:00:00+02:00"]
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(pd.DataFrame({"ds": ds}))


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_ensure_time_dtype_offset_and_naive(constructor):
    # polars raises InvalidOperationError
    ds = ["2020-01-01T00:00:00+01:00", "2020-01-02T00:00:00"]
    with pytest.raises(ValueError, match="Failed to parse 'ds'"):
        ensure_time_dtype(constructor({"ds": ds}))


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_ensure_time_dtype_unparsable_polars_time(constructor):
    # pandas parses a one-digit hour; polars raises InvalidOperationError
    ds = ["2020-01-01 9:00+01:00"]
    if constructor is pd.DataFrame:
        out = ensure_time_dtype(constructor({"ds": ds}))["ds"]
        assert out.iloc[0] == pd.Timestamp("2020-01-01 08:00", tz="UTC")
    else:
        with pytest.raises(ValueError, match="Failed to parse 'ds'"):
            ensure_time_dtype(constructor({"ds": ds}))


@pytest.mark.parametrize("missing", [None, np.nan])
def test_ensure_time_dtype_object_strings_with_nulls(missing):
    df = pd.DataFrame({"ds": pd.Series(["2020-01-01", missing], dtype=object)})
    out = ensure_time_dtype(df)["ds"]
    assert pd.api.types.is_datetime64_dtype(out)
    assert out.isna().tolist() == [False, True]


def test_ensure_time_dtype_object_non_strings():
    df = pd.DataFrame({"ds": pd.Series(["2020-01-01", 1], dtype=object)})
    with pytest.raises(ValueError, match="should have valid timestamps"):
        ensure_time_dtype(df)


@pytest.mark.parametrize(
    "ds, offset",
    [
        (["2020-01-01 10:00+01:00", "2020-01-02 10:00+01:00"], 1),
        (["2020-01-01T10:00:00-05:00", None], -5),
        (["2020-01-01T10:00:00Z", "2020-01-02T10:00:00Z"], 0),
        (["20200101T100000Z"], 0),
        (["2020-01-01T10:00:00+05:30"], 5.5),
    ],
)
def test_ensure_time_dtype_offsets(ds, offset):
    # pandas keeps a single offset; polars converts to UTC
    utc = datetime.datetime(2020, 1, 1, 10) - datetime.timedelta(hours=offset)
    pd_out = ensure_time_dtype(pd.DataFrame({"ds": ds}))["ds"]
    assert pd_out.iloc[0].hour == 10
    assert pd_out.iloc[0].utcoffset() == datetime.timedelta(hours=offset)
    if ds[0] == "20200101T100000Z":
        return  # polars doesn't infer this format, on main too
    pl_out = ensure_time_dtype(pl.DataFrame({"ds": ds}))["ds"]
    assert pl_out.dtype == pl.Datetime("us", "UTC")
    assert pl_out[0].replace(tzinfo=None) == utc


def test_ensure_time_dtype_offsets_across_dst_polars():
    # polars gives UTC for any offsets, so frames from both sides of a DST change
    # share a dtype
    ds = ["2020-03-28 10:00+01:00", "2020-03-30 10:00+02:00"]
    out = ensure_time_dtype(pl.DataFrame({"ds": ds}))["ds"]
    assert out.dtype == pl.Datetime("us", "UTC")
    assert [t.hour for t in out] == [9, 8]


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"ds": [1, 2]}),
        pd.DataFrame({"ds": pd.to_datetime(["2020-01-01"])}),
        pd.DataFrame({"ds": pd.to_datetime(["2020-01-01"]).tz_localize("UTC")}),
        pd.DataFrame(
            {"ds": pd.Series([datetime.date(2020, 1, 1)], dtype="date32[pyarrow]")}
        ),
        pl.DataFrame({"ds": [1, 2]}),
        pl.DataFrame({"ds": [datetime.datetime(2020, 1, 1)]}),
        pl.DataFrame({"ds": [datetime.date(2020, 1, 1)]}),
    ],
)
def test_ensure_time_dtype_passthrough(df):
    assert ensure_time_dtype(df) is df


def test_ensure_time_dtype_categorical():
    # as on main: pandas parses categorical strings, polars rejects them
    ds = ["2020-01-01", "2020-01-02"]
    out = ensure_time_dtype(pd.DataFrame({"ds": pd.Categorical(ds)}))["ds"]
    assert out.tolist() == pd.to_datetime(ds).tolist()
    df = pl.DataFrame({"ds": pl.Series(ds, dtype=pl.Categorical)})
    with pytest.raises(ValueError, match="should have valid timestamps"):
        ensure_time_dtype(df)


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


@pytest.mark.parametrize("stored", [["a", "b"], ["b", "a"]])
def test_validate_format_sorted_arrow_dictionary_ids(stored):
    # what the pyarrow backend reads from categorical ids saved to parquet;
    # pyarrow can't sort dictionaries, so they compare by value
    ids = pd.Series(["a", "a", "b"], dtype=pd.CategoricalDtype(stored))
    dtype = pd.ArrowDtype(pa.dictionary(pa.int8(), pa.string()))
    df = pd.DataFrame({"unique_id": ids.astype(dtype), "ds": [1, 2, 1], "y": 1.0})
    _check(df, {"sorted": True})
    with pytest.raises(ValueError, match="must be sorted"):
        _check(df.iloc[[2, 0, 1]], {"sorted": True})


@pytest.mark.parametrize("arrow", [False, True])
def test_validate_format_sorted_tz_aware(arrow):
    ds = pd.to_datetime(["2000-01-01", "2000-01-02"]).tz_localize("America/New_York")
    df = pd.DataFrame({"unique_id": [1, 1], "ds": ds, "y": [1.0, 2.0]})
    if arrow:
        df = df.convert_dtypes(dtype_backend="pyarrow")
    _check(df, {"sorted": True})
    with pytest.raises(ValueError, match="must be sorted"):
        _check(df.iloc[::-1], {"sorted": True})


@pytest.mark.parametrize("use_polars", [False, True])
@pytest.mark.parametrize("date_cols", [["unique_id"], ["ds", "cutoff"]])
def test_validate_format_sorted_dates(use_polars, date_cols):
    # pyarrow can't cast date32 straight to int64
    dates = pd.to_datetime(["2000-01-01", "2000-01-02"])
    data = {"unique_id": [1, 1, 2], "ds": [1, 2, 1], "cutoff": [0, 0, 0], "y": 1.0}
    if date_cols == ["unique_id"]:
        data["unique_id"] = dates[[0, 0, 1]]
    else:
        data.update(ds=dates[[0, 1, 0]], cutoff=dates[[0, 0, 0]])
    if use_polars:
        df = pl.DataFrame(data).with_columns(pl.col(date_cols).cast(pl.Date))
    else:
        df = pd.DataFrame(data).astype(dict.fromkeys(date_cols, "date32[pyarrow]"))
    _check(df, {"sorted": True, "cutoff_col": "cutoff"})
    with pytest.raises(ValueError, match="must be sorted"):
        _check(df[::-1], {"sorted": True, "cutoff_col": "cutoff"})


@pytest.mark.parametrize("use_polars", [False, True])
@pytest.mark.parametrize("n", [0, 1])
def test_validate_format_sorted_short_frames(use_polars, n):
    df = pd.DataFrame({"unique_id": [1], "ds": [1], "y": [1.0]})[:n]
    df = pl.from_pandas(df) if use_polars else df
    _check(df, {"sorted": True, "unique": True})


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
