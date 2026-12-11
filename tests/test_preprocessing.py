import warnings
from datetime import date, datetime, timezone
from itertools import product

import numpy as np
import pandas as pd
import polars as pl
import pytest

from utilsforecast.preprocessing import fill_gaps, id_time_grid


@pytest.fixture
def pandas_datetime_df():
    """DataFrame with datetime ds column for pandas."""
    return pd.DataFrame(
        {
            "unique_id": [0, 0, 0, 1, 1],
            "ds": pd.to_datetime(["2020", "2021", "2023", "2021", "2022"]),
            "y": np.arange(5),
        }
    )


@pytest.fixture
def pandas_int_df():
    """DataFrame with integer ds column for pandas."""
    return pd.DataFrame(
        {
            "unique_id": [0, 0, 0, 1, 1],
            "ds": [2020, 2021, 2023, 2021, 2022],
            "y": np.arange(5),
        }
    )


@pytest.fixture
def polars_datetime_df():
    """DataFrame with datetime ds column for polars."""
    return pl.DataFrame(
        {
            "unique_id": [0, 0, 0, 1, 1],
            "ds": [
                datetime(2020, 1, 1),
                datetime(2022, 1, 1),
                datetime(2023, 1, 1),
                datetime(2021, 1, 1),
                datetime(2022, 1, 1),
            ],
            "y": np.arange(5),
        }
    )


@pytest.fixture
def polars_date_df():
    """DataFrame with date ds column for polars."""
    return pl.DataFrame(
        {
            "unique_id": [0, 0, 0, 1, 1],
            "ds": [
                date(2020, 1, 1),
                date(2022, 1, 1),
                date(2023, 1, 1),
                date(2021, 1, 1),
                date(2022, 1, 1),
            ],
            "y": np.arange(5),
        }
    )


@pytest.fixture
def polars_int_df():
    """DataFrame with integer ds column for polars."""
    return pl.DataFrame(
        {
            "unique_id": [0, 0, 0, 1, 1],
            "ds": [2020, 2021, 2023, 2021, 2022],
            "y": np.arange(5),
        }
    )


@pytest.fixture
def polars_ms_df(polars_datetime_df):
    """DataFrame with millisecond precision datetime for polars."""
    return polars_datetime_df.with_columns(pl.col("ds").cast(pl.Datetime(time_unit="ms")))


@pytest.fixture
def warning_df():
    """DataFrame where last value doesn't meet frequency (year start)."""
    return pd.DataFrame(
        {
            "unique_id": [0, 0, 0, 1, 1],
            "ds": pd.to_datetime(["2020-01", "2021-01", "2023-01", "2021-01", "2022-02"]),
            "y": np.arange(5),
        }
    )


# --- Helper functions ---


def get_pandas_freqs():
    """Get list of pandas frequency aliases."""
    return [
        "YE",
        "YS",
        "ME",
        "MS",
        "W",
        "W-TUE",
        "D",
        "s",
        "ms",
        1,
        2,
        "20D",
        "30s",
        "2YE",
        "3YS",
        "30min",
        "B",
        "1h",
        "QS-NOV",
        "QE",
    ]


def get_polars_freqs():
    """Get list of polars frequency aliases."""
    return ["1d", "1w", "1mo", "1q", "1y"]


def get_integer_freqs():
    """Get list of integer frequencies."""
    return list(range(1, 11))


# --- Basic fill_gaps tests ---


class TestFillGapsBasic:
    """Basic tests for fill_gaps function."""

    def test_fill_gaps_pandas_datetime_per_serie(self, pandas_datetime_df):
        """Test fill_gaps with pandas datetime and per_serie end."""
        result = fill_gaps(pandas_datetime_df, freq="YS", end="per_serie")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > len(pandas_datetime_df)

    def test_fill_gaps_pandas_datetime_specific_end(self, pandas_datetime_df):
        """Test fill_gaps with pandas datetime and specific end date."""
        result = fill_gaps(pandas_datetime_df, freq="YS", end="2024")
        assert isinstance(result, pd.DataFrame)

    def test_fill_gaps_pandas_datetime_global_start(self, pandas_datetime_df):
        """Test fill_gaps with pandas datetime and global start."""
        result = fill_gaps(pandas_datetime_df, freq="YS", start="global")
        assert isinstance(result, pd.DataFrame)

    def test_fill_gaps_pandas_datetime_specific_start(self, pandas_datetime_df):
        """Test fill_gaps with pandas datetime and specific start date."""
        result = fill_gaps(pandas_datetime_df, freq="YS", start="2019")
        assert isinstance(result, pd.DataFrame)

    def test_fill_gaps_pandas_int(self, pandas_int_df):
        """Test fill_gaps with pandas integer ds column."""
        result = fill_gaps(pandas_int_df, freq=1, start=2019, end=2024)
        assert isinstance(result, pd.DataFrame)

    def test_fill_gaps_polars_datetime(self, polars_datetime_df):
        """Test fill_gaps with polars datetime."""
        result = fill_gaps(
            polars_datetime_df,
            freq="1y",
            start=datetime(2019, 1, 1),
            end=datetime(2024, 1, 1),
        )
        assert isinstance(result, pl.DataFrame)

    def test_fill_gaps_polars_datetime_ms(self, polars_ms_df):
        """Test fill_gaps preserves millisecond precision for polars."""
        result = fill_gaps(
            polars_ms_df,
            freq="1y",
            start=datetime(2019, 1, 1),
            end=datetime(2024, 1, 1),
        )
        assert result.schema["ds"].time_unit == "ms"

    def test_fill_gaps_polars_date(self, polars_date_df):
        """Test fill_gaps with polars date type."""
        result = fill_gaps(
            polars_date_df,
            freq="1y",
            start=date(2020, 1, 1),
            end=date(2024, 1, 1),
        )
        assert isinstance(result, pl.DataFrame)

    def test_fill_gaps_polars_int(self, polars_int_df):
        """Test fill_gaps with polars integer ds column."""
        result = fill_gaps(polars_int_df, freq=1, start=2019, end=2024)
        assert isinstance(result, pl.DataFrame)


@pytest.mark.parametrize(
    "freq", ["2QE", "2QS", "3QE", "3QS", "2QE-FEB", "2QS-FEB"]
)
def test_fill_gaps_preserves_multiple_quarter_frequency(freq):
    """Test fill_gaps uses the multiplier in quarterly frequencies."""
    dates = pd.date_range("2020-01-01", periods=6, freq=freq)
    data = pd.DataFrame({"unique_id": "firm", "ds": dates, "y": np.arange(6.0)}).drop(
        index=2
    )

    filled = fill_gaps(data, freq=freq)

    expected = pd.date_range(dates[0], dates[-1], freq=freq)
    assert filled["ds"].tolist() == expected.tolist()
    assert filled["y"].isna().sum() == 1


class TestFillGapsWarning:
    """Test fill_gaps warning behavior."""

    def test_fill_gaps_warns_on_lost_values(self, warning_df):
        """Test that fill_gaps warns when values are lost due to frequency mismatch."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fill_gaps(warning_df, "YS")
            assert len(w) > 0
            assert "values were lost" in str(w[0].message)


# --- Comprehensive fill_gaps tests ---


N_PERIODS = 100


def generate_test_dates(freq, n_periods, tz=None):
    """Generate test dates for a given frequency."""
    if isinstance(freq, (pd.offsets.BaseOffset, str)):
        dates = pd.date_range("1950-01-01", periods=n_periods, freq=freq, tz=tz)
    else:
        dates = np.arange(0, freq * n_periods, freq, dtype=np.int64)
    return dates


def create_test_data(dates, n_periods, include_start, include_end):
    """Create test DataFrame with random date selections."""
    base_idxs = []
    if include_start:
        base_idxs.append(0)
    if include_end:
        base_idxs.append(dates.size - 1)
    base_idxs = np.array(base_idxs, dtype=np.int64)
    date_idxs = np.hstack(
        [
            np.append(
                base_idxs,
                np.random.choice(
                    np.arange(1, dates.size - 1),
                    size=n_periods // 2 - len(base_idxs),
                    replace=False,
                ),
            )
            for _ in range(2)
        ],
    )
    return pd.DataFrame(
        {
            "unique_id": np.repeat([1, 2], n_periods // 2),
            "ds": dates[date_idxs],
            "y": np.arange(n_periods, dtype=np.float64),
        }
    )


def verify_fill_results(data, filled, freq, start, end):
    """Verify fill_gaps results are correct."""
    data_starts_ends = data.groupby("unique_id", observed=True)["ds"].agg(["min", "max"])
    global_start = data_starts_ends["min"].min()
    global_end = data_starts_ends["max"].max()
    filled_starts_ends = filled.groupby("unique_id", observed=True)["ds"].agg(["min", "max"])

    # Inferred frequency is the expected
    first_serie = filled[filled["unique_id"] == 1]
    if isinstance(freq, str):
        inferred_freq = pd.infer_freq(first_serie["ds"].dt.tz_localize(None))
        assert inferred_freq == pd.tseries.frequencies.to_offset(freq)
    else:
        assert all(first_serie["ds"].diff().value_counts().index == [freq])

    # Fill keeps original data
    assert filled["y"].count() == N_PERIODS

    # Check starts
    if start == "per_serie":
        pd.testing.assert_series_equal(
            data_starts_ends["min"],
            filled_starts_ends["min"],
            check_dtype=False,
        )
    else:  # global or specific
        min_dates = filled_starts_ends["min"].unique()
        assert min_dates.size == 1
        expected_start = global_start if start == "global" else start
        assert min_dates[0] == expected_start

    # Check ends
    if end == "per_serie":
        pd.testing.assert_series_equal(
            data_starts_ends["max"],
            filled_starts_ends["max"],
            check_dtype=False,
        )
    else:  # global or specific
        max_dates = filled_starts_ends["max"].unique()
        assert max_dates.size == 1
        expected_end = global_end if end == "global" else end
        assert max_dates[0] == expected_end


class TestFillGapsComprehensive:
    """Comprehensive tests for fill_gaps with various frequencies and options."""

    @pytest.mark.parametrize("freq", get_pandas_freqs())
    @pytest.mark.parametrize("start_type", ["global", "per_serie", "specific"])
    @pytest.mark.parametrize("end_type", ["global", "per_serie", "specific"])
    @pytest.mark.parametrize("include_start", [True, False])
    @pytest.mark.parametrize("include_end", [True, False])
    @pytest.mark.parametrize("tz", [None, "Europe/Berlin"])
    def test_fill_gaps_comprehensive(self, freq, start_type, end_type, include_start, include_end, tz):
        """Test fill_gaps with various frequency, start, and end combinations."""
        dates = generate_test_dates(freq, N_PERIODS, tz)

        if isinstance(freq, (pd.offsets.BaseOffset, str)):
            offset = pd.tseries.frequencies.to_offset(freq)
        else:
            offset = freq

        global_start = dates[0]
        global_end = dates[-1]

        # Map start_type to actual start value
        if start_type == "global":
            start = "global"
        elif start_type == "per_serie":
            start = "per_serie"
        else:
            start = global_start - offset

        # Map end_type to actual end value
        if end_type == "global":
            end = "global"
        elif end_type == "per_serie":
            end = "per_serie"
        else:
            end = global_end + offset

        data = create_test_data(dates, N_PERIODS, include_start, include_end)
        filled = fill_gaps(data, freq, start=start, end=end)
        verify_fill_results(data, filled, freq, start, end)


# --- Error tests for incompatible frequency and time column ---


def create_error_test_data(dates, n_periods, include_start, include_end, lib):
    """Create test data for error tests."""
    base_idxs = []
    if include_start:
        base_idxs.append(0)
    if include_end:
        base_idxs.append(np.size(dates) - 1)
    base_idxs = np.array(base_idxs, dtype=np.int64)
    date_idxs = np.hstack(
        [
            np.append(
                base_idxs,
                np.random.choice(
                    np.arange(1, np.size(dates) - 1),
                    size=n_periods // 2 - len(base_idxs),
                    replace=False,
                ),
            )
            for _ in range(2)
        ],
    )
    if lib == "pandas":
        return pd.DataFrame(
            {
                "unique_id": np.repeat([1, 2], n_periods // 2),
                "ds": dates[date_idxs],
                "y": np.arange(n_periods, dtype=np.float64),
            }
        )
    else:  # polars
        return pl.DataFrame(
            {
                "unique_id": np.repeat([1, 2], n_periods // 2),
                "ds": dates[date_idxs],
                "y": np.arange(n_periods, dtype=np.float64),
            }
        )


class TestFillGapsIncompatibleFrequency:
    """Test fill_gaps raises errors for incompatible frequency and time column."""

    @pytest.fixture
    def pandas_freq_data(self):
        """Generate date data for pandas frequency tests."""
        return [
            "YE", "YS", "ME", "MS", "W", "W-TUE", "D", "s", "ms",
            "20D", "30s", "2YE", "3YS", "30min", "B", "1h", "QS-NOV", "QE",
        ]

    @pytest.fixture
    def polars_freq_data(self):
        """Generate date data for polars frequency tests."""
        return ["1d", "1w", "1mo", "1q", "1y"]

    @pytest.mark.parametrize("freq_int", list(range(1, 11)))
    @pytest.mark.parametrize("include_start", [True, False])
    @pytest.mark.parametrize("include_end", [True, False])
    def test_pandas_int_freq_with_datetime_data(self, pandas_freq_data, freq_int, include_start, include_end):
        """Test that integer freq with datetime data raises ValueError for pandas."""
        for freq_str in pandas_freq_data:
            dates_str = pd.date_range("1950-01-01", periods=N_PERIODS, freq=freq_str)
            offset = pd.tseries.frequencies.to_offset(freq_str)
            first_date = dates_str[0] - offset
            last_date = dates_str[-1] + offset

            starts = ["global", "per_serie", first_date]
            ends = ["global", "per_serie", last_date]

            for start, end in product(starts, ends):
                data = create_error_test_data(dates_str, N_PERIODS, include_start, include_end, "pandas")
                with pytest.raises(ValueError):
                    fill_gaps(data, freq_int, start=start, end=end)

    @pytest.mark.parametrize("freq_int", list(range(1, 11)))
    @pytest.mark.parametrize("include_start", [True, False])
    @pytest.mark.parametrize("include_end", [True, False])
    def test_pandas_str_freq_with_int_data(self, pandas_freq_data, freq_int, include_start, include_end):
        """Test that string freq with int data raises ValueError for pandas."""
        dates_int = np.arange(1, (N_PERIODS * freq_int) + 1, freq_int)

        for freq_str in pandas_freq_data:
            # Use integer boundaries for int data
            first_int = dates_int[0] - freq_int
            last_int = dates_int[-1] + freq_int

            starts = ["global", "per_serie", first_int]
            ends = ["global", "per_serie", last_int]

            for start, end in product(starts, ends):
                data = create_error_test_data(dates_int, N_PERIODS, include_start, include_end, "pandas")
                with pytest.raises(ValueError):
                    fill_gaps(data, freq_str, start=start, end=end)

    @pytest.mark.parametrize("freq_int", list(range(1, 11)))
    @pytest.mark.parametrize("include_start", [True, False])
    @pytest.mark.parametrize("include_end", [True, False])
    def test_polars_int_freq_with_datetime_data(self, polars_freq_data, freq_int, include_start, include_end):
        """Test that integer freq with datetime data raises ValueError for polars."""
        for freq_str in polars_freq_data:
            pl_dt = pl.date(1950, 1, 1)
            dates_str = pl.date_range(
                pl_dt,
                pl_dt.dt.offset_by(f"{N_PERIODS}{freq_str[1:]}"),
                interval=freq_str,
                eager=True,
            )
            first_date = dates_str.dt.offset_by(f"-{freq_str}")[0]
            last_date = dates_str.dt.offset_by(freq_str)[-1]

            starts = ["global", "per_serie", first_date]
            ends = ["global", "per_serie", last_date]

            for start, end in product(starts, ends):
                data = create_error_test_data(dates_str, N_PERIODS, include_start, include_end, "polars")
                with pytest.raises(ValueError):
                    fill_gaps(data, freq_int, start=start, end=end)

    @pytest.mark.parametrize("freq_int", list(range(1, 11)))
    @pytest.mark.parametrize("include_start", [True, False])
    @pytest.mark.parametrize("include_end", [True, False])
    def test_polars_str_freq_with_int_data(self, polars_freq_data, freq_int, include_start, include_end):
        """Test that string freq with int data raises ValueError for polars."""
        dates_int = np.arange(1, (N_PERIODS * freq_int) + 1, freq_int)

        for freq_str in polars_freq_data:
            # Use integer boundaries for int data
            first_int = dates_int[0] - freq_int
            last_int = dates_int[-1] + freq_int

            starts = ["global", "per_serie", first_int]
            ends = ["global", "per_serie", last_int]

            for start, end in product(starts, ends):
                data = create_error_test_data(dates_int, N_PERIODS, include_start, include_end, "polars")
                with pytest.raises(ValueError):
                    fill_gaps(data, freq_str, start=start, end=end)


def test_fill_gaps_polars_custom_bounds():
    df_date = pl.DataFrame(
        {
            "unique_id": [1, 1],
            "ds": [date(2020, 1, 2), date(2020, 1, 4)],
            "y": [1.0, 2.0],
        }
    )
    res_str = fill_gaps(df_date, freq="1d", start="2020-01-01", end="2020-01-05")
    assert res_str["ds"].to_list() == [
        date(2020, 1, 1),
        date(2020, 1, 2),
        date(2020, 1, 3),
        date(2020, 1, 4),
        date(2020, 1, 5),
    ]

    res_dt = fill_gaps(
        df_date,
        freq="1d",
        start=datetime(2020, 1, 1),
        end=datetime(2020, 1, 5),
    )
    assert res_dt["ds"].to_list() == [
        date(2020, 1, 1),
        date(2020, 1, 2),
        date(2020, 1, 3),
        date(2020, 1, 4),
        date(2020, 1, 5),
    ]

    df_datetime = pl.DataFrame(
        {
            "unique_id": [1, 1],
            "ds": [datetime(2020, 1, 2), datetime(2020, 1, 4)],
            "y": [1.0, 2.0],
        }
    )
    res_dt_str = fill_gaps(df_datetime, freq="1d", start="2020-01-01", end="2020-01-05")
    assert res_dt_str["ds"].to_list() == [
        datetime(2020, 1, 1),
        datetime(2020, 1, 2),
        datetime(2020, 1, 3),
        datetime(2020, 1, 4),
        datetime(2020, 1, 5),
    ]

    res_dt_date = fill_gaps(
        df_datetime,
        freq="1d",
        start=date(2020, 1, 1),
        end=date(2020, 1, 5),
    )
    assert res_dt_date["ds"].to_list() == [
        datetime(2020, 1, 1),
        datetime(2020, 1, 2),
        datetime(2020, 1, 3),
        datetime(2020, 1, 4),
        datetime(2020, 1, 5),
    ]

    res_date_dt_str = fill_gaps(df_date, freq="1d", start="2020-01-01 00:00:00")
    assert res_date_dt_str["ds"].to_list()[0] == date(2020, 1, 1)


@pytest.mark.parametrize(
    "start", ["2020-01-01", datetime(2020, 1, 1), date(2020, 1, 1)]
)
def test_fill_gaps_polars_naive_bound_tz_aware_column(start):
    df = pl.DataFrame(
        {
            "unique_id": [1, 1],
            "ds": [datetime(2020, 1, 2), datetime(2020, 1, 4)],
            "y": [1.0, 2.0],
        }
    ).with_columns(pl.col("ds").dt.replace_time_zone("America/New_York"))
    res = fill_gaps(df, freq="1d", start=start)
    expected = pl.datetime_range(
        datetime(2020, 1, 1),
        datetime(2020, 1, 4),
        "1d",
        time_unit="us",
        time_zone="America/New_York",
        eager=True,
    )
    assert res["ds"].to_list() == expected.to_list()
    assert res["y"].drop_nulls().to_list() == [1.0, 2.0]


@pytest.mark.parametrize(
    "ds, start",
    [
        ([2, 4], date(2020, 1, 1)),
        ([2, 4], "2020-01-01"),
        ([date(2020, 1, 2), date(2020, 1, 4)], 5),
        ([datetime(2020, 1, 2), datetime(2020, 1, 4)], 5),
        ([datetime(2020, 1, 2), datetime(2020, 1, 4)], "2020-01-01T00:00:00+02:00"),
    ],
)
def test_fill_gaps_polars_mismatched_bound(ds, start):
    df = pl.DataFrame({"unique_id": [1, 1], "ds": ds, "y": [1.0, 2.0]})
    freq = 1 if isinstance(ds[0], int) else "1d"
    with pytest.raises(ValueError):
        fill_gaps(df, freq=freq, start=start)


def assert_times_equal(actual, expected):
    expected = pd.DatetimeIndex(expected)
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(actual).astype(expected.dtype), expected, check_names=False
    )


@pytest.mark.parametrize("tz", ["America/New_York", "Asia/Tokyo", "Asia/Kolkata"])
@pytest.mark.parametrize(
    "freq",
    ["D", "1D", "2D", "B", "W-SUN", "MS", "ME", "QE", "YS", "h"],
)
def test_fill_gaps_pandas_tz_aware(tz, freq):
    n_periods = 8 if freq.startswith(("Q", "Y")) else 400
    dates = pd.date_range("2024-01-01", periods=n_periods, freq=freq, tz=tz)
    df = pd.DataFrame(
        {"unique_id": "a", "ds": dates, "y": np.arange(n_periods, dtype=float)}
    )
    res = fill_gaps(df.drop(index=2), freq=freq)
    assert_times_equal(res["ds"], dates)
    assert res["y"].isna().sum() == 1


@pytest.mark.parametrize(
    "pd_freq, pl_freq", [("D", "1d"), ("W-SUN", "1w"), ("MS", "1mo"), ("h", "1h")]
)
def test_fill_gaps_pandas_tz_aware_matches_polars(pd_freq, pl_freq):
    dates = pd.date_range("2024-03-01", periods=50, freq=pd_freq, tz="America/New_York")
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": np.arange(50, dtype=float)})
    df = df.drop(index=[2, 3])
    res = fill_gaps(df, freq=pd_freq)
    res_pl = fill_gaps(pl.from_pandas(df), freq=pl_freq).to_pandas()
    pd.testing.assert_frame_equal(res, res_pl, check_dtype=False)


@pytest.mark.parametrize(
    "start",
    [
        "2023-12-30",
        datetime(2023, 12, 30),
        pd.Timestamp("2023-12-30", tz="America/New_York"),
        pd.Timestamp("2023-12-30 14:00", tz="Asia/Tokyo"),
        pd.Timestamp("2023-12-30 05:00", tz="UTC"),
        datetime(2023, 12, 30, 5, tzinfo=timezone.utc),
        "2023-12-30T05:00Z",
    ],
)
def test_fill_gaps_pandas_tz_aware_daily_bounds(start):
    dates = pd.date_range("2024-01-01", periods=3, freq="D", tz="America/New_York")
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": [1.0, 2.0, 3.0]})
    res = fill_gaps(df, freq="D", start=start)
    expected = pd.date_range("2023-12-30", periods=5, freq="D", tz="America/New_York")
    assert_times_equal(res["ds"], expected)
    assert res["y"].count() == 3


def test_fill_gaps_pandas_tz_aware_naive_bound_is_wall_time():
    dates = pd.date_range("2024-01-01", periods=3, freq="h", tz="America/New_York")
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": [1.0, 2.0, 3.0]})
    res = fill_gaps(df, freq="h", start="2023-12-31 22:00")
    expected = pd.date_range(
        "2023-12-31 22:00", periods=5, freq="h", tz="America/New_York"
    )
    assert_times_equal(res["ds"], expected)


@pytest.mark.parametrize(
    "tz, start",
    [
        # midnight is ambiguous on 2024-11-03
        ("America/Havana", "2024-10-30"),
        # midnight doesn't exist on 2024-09-08
        ("America/Santiago", "2024-09-05"),
    ],
)
def test_fill_gaps_pandas_dst_at_midnight(tz, start):
    times = pd.date_range(start, periods=10 * 24, freq="h", tz=tz)
    df = pd.DataFrame({"unique_id": "a", "ds": times, "y": 1.0})
    df = df.set_index("ds").resample("D")["y"].sum().reset_index()
    df.insert(0, "unique_id", "a")
    res = fill_gaps(df.drop(index=2), freq="D")
    assert_times_equal(res["ds"], df["ds"])
    assert res["y"].isna().sum() == 1


@pytest.mark.parametrize("tz", ["America/New_York", "Europe/London"])
@pytest.mark.parametrize("freq", ["D", "MS"])
def test_fill_gaps_pandas_utc_midnights_in_other_tz(tz, freq):
    dates = pd.date_range("2024-01-01", periods=300, freq=freq, tz="UTC").tz_convert(tz)
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": np.arange(300.0)})
    res = fill_gaps(df.drop(index=3), freq=freq)
    assert_times_equal(res["ds"], dates)
    assert res["y"].isna().sum() == 1


@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize(
    "start, match",
    [
        (5, "datetime type"),
        (5.0, "datetime type"),
        ("01/02/2024", "parsing datetime"),
        ("12-11-10", "ISO date"),
    ],
)
def test_fill_gaps_pandas_invalid_bound_datetime_column(tz, start, match):
    dates = pd.date_range("2024-01-01", periods=3, freq="D", tz=tz)
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    with pytest.raises(ValueError, match=match):
        fill_gaps(df, freq="D", start=start)


@pytest.mark.parametrize(
    "tz, day",
    [("America/Havana", "2024-11-03"), ("America/Santiago", "2024-09-08")],
)
def test_fill_gaps_pandas_starts_on_dst_at_midnight(tz, day):
    dates = pd.date_range(day, periods=12, freq="D").tz_localize(
        tz, ambiguous=True, nonexistent="shift_forward"
    )
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    res = fill_gaps(df.drop(index=4), freq="D")
    assert res["ds"].tolist() == dates.tolist()
    assert res["y"].isna().sum() == 1


def test_fill_gaps_pandas_naive_bound_on_dst_at_midnight():
    dates = pd.date_range("2024-09-01", periods=12, freq="D").tz_localize(
        "America/Santiago", nonexistent="shift_forward"
    )
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    res = fill_gaps(df, freq="D", start="2024-09-08")
    assert res["ds"].iloc[0] == dates[7]
    assert res["y"].count() == 5


@pytest.mark.parametrize("freq", ["D", "MS"])
def test_fill_gaps_pandas_local_midnights_equal_to_utc(freq):
    start, end = "2023-09-01", "2024-06-01"
    # London is on UTC during the winter
    dates = pd.date_range("2024-01-01", "2024-03-01", freq=freq, tz="Europe/London")
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    res = fill_gaps(df, freq=freq, start=start, end=end)
    expected = pd.date_range(start, end, freq=freq, tz="Europe/London")
    assert res["ds"].tolist() == expected.tolist()
    assert res["y"].count() == dates.size


def test_fill_gaps_pandas_utc_midnights_with_misaligned_time():
    dates = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
    ds = dates.tz_convert("America/New_York").to_series(index=range(30))
    ds[10] += pd.Timedelta("1h")
    df = pd.DataFrame({"unique_id": "a", "ds": ds, "y": 1.0})
    with pytest.warns(UserWarning, match="Some values were lost"):
        res = fill_gaps(df, freq="D")
    assert res["ds"].tolist() == dates.tolist()
    assert res["y"].count() == 29


@pytest.mark.parametrize(
    "freq, tz, start, end",
    [
        ("D", "Asia/Tokyo", "2024-01-03", "2024-01-05"),
        ("D", "America/New_York", "2024-01-03", "2024-01-05"),
        ("2D", "Asia/Tokyo", "2024-01-03", "2024-01-09"),
        ("2D", "America/New_York", "2024-01-03", "2024-01-09"),
        ("MS", "Asia/Tokyo", "2024-03-01", "2024-05-01"),
        ("QS", "Asia/Tokyo", "2024-04-01", "2025-01-01"),
        ("QS", "America/New_York", "2024-04-01", "2025-01-01"),
        ("h", "Asia/Kolkata", "2024-01-01 07:00", "2024-01-01 10:00"),
        ("2h", "Asia/Kolkata", "2024-01-01 07:00", "2024-01-01 12:00"),
    ],
)
@pytest.mark.parametrize("bounds", [("start",), ("end",), ("start", "end")])
def test_fill_gaps_pandas_utc_grid_respects_bounds(freq, tz, start, end, bounds):
    dates = pd.date_range("2024-01-01", periods=8, freq=freq, tz="UTC").tz_convert(tz)
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    kwargs = {k: v for k, v in (("start", start), ("end", end)) if k in bounds}
    with pytest.warns(UserWarning, match="Some values were lost"):
        res = fill_gaps(df, freq=freq, **kwargs)
    expected = dates
    if "start" in bounds:
        expected = expected[expected >= pd.Timestamp(start, tz=tz)]
    if "end" in bounds:
        expected = expected[expected <= pd.Timestamp(end, tz=tz)]
    assert res["ds"].tolist() == expected.tolist()
    assert res["y"].notna().all()


def test_fill_gaps_pandas_multi_step_series_with_different_phases():
    a = pd.date_range("2024-01-01", periods=4, freq="2D")
    b = a + pd.Timedelta("1D")
    df = pd.DataFrame({"unique_id": ["a"] * 4 + ["b"] * 4, "ds": a.append(b), "y": 1.0})
    pd.testing.assert_frame_equal(fill_gaps(df, freq="2D"), df)


def test_id_time_grid_pandas_int_times_with_str_freq():
    df = pd.DataFrame({"unique_id": "a", "ds": [1, 2, 3]})
    with pytest.raises(ValueError):
        id_time_grid(df, freq="D")


@pytest.mark.parametrize("tz", ["America/New_York", "Asia/Tokyo"])
def test_fill_gaps_pandas_tz_aware_pyarrow(tz):
    pa = pytest.importorskip("pyarrow")
    dates = pd.date_range("2024-01-01", periods=5, freq="D", tz=tz)
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    df["ds"] = df["ds"].astype(pd.ArrowDtype(pa.timestamp("ns", tz)))
    res = fill_gaps(df.drop(index=2), freq="D")
    assert res["ds"].tolist() == dates.tolist()
    assert res["y"].isna().sum() == 1


@pytest.mark.parametrize(
    "ds, freq, start",
    [
        (pd.date_range("2024-01-01", periods=3), "D", "2024-01-04"),
        (pd.date_range("2024-01-01", periods=3), "D", "2025-01-01"),
        (pd.date_range("2024-01-01", periods=3, tz="Asia/Tokyo"), "D", "2024-01-04"),
        # the last time is 2024-01-02 19:00
        (
            pd.date_range("2024-01-01", periods=3, tz="UTC").tz_convert(
                "America/New_York"
            ),
            "D",
            "2024-01-03",
        ),
        ([1, 2, 4], 1, 5),
    ],
)
def test_fill_gaps_pandas_start_after_end(ds, freq, start):
    df = pd.DataFrame({"unique_id": "a", "ds": ds})
    with pytest.raises(ValueError, match="don't have any times"):
        fill_gaps(df, freq=freq, start=start)


def test_fill_gaps_pandas_int_times_at_dtype_max():
    df = pd.DataFrame({"unique_id": "a", "ds": np.array([125, 127], dtype=np.int8)})
    assert fill_gaps(df, freq=1)["ds"].tolist() == [125, 126, 127]


def test_id_time_grid_pandas_numpy_int_freq():
    df = pd.DataFrame({"unique_id": "a", "ds": [1, 2, 4]})
    assert id_time_grid(df, freq=np.int64(1))["ds"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("order", [None, [5, 0, 1, 2, 3, 4]])
def test_fill_gaps_pandas_hourly_fractional_dst(order):
    # the offset changes from +10:30 to +11:00
    dates = pd.date_range("2024-10-06", periods=6, freq="h", tz="Australia/Lord_Howe")
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": np.arange(6.0)})
    if order is not None:
        df = df.iloc[order]
    res = fill_gaps(df.drop(index=2), freq="h")
    assert res["ds"].tolist() == dates.tolist()
    assert res["y"].isna().sum() == 1


@pytest.mark.parametrize(
    "start, first",
    # 06:30 is an odd UTC hour, the data is on even ones
    [("2024-01-01 06:30", 1), ("2024-01-01 08:00", 2), ("2024-01-01 09:30", 2)],
)
def test_fill_gaps_pandas_utc_grid_start_keeps_multi_step_phase(start, first):
    dates = pd.date_range("2024-01-01", periods=10, freq="2h", tz="UTC").tz_convert(
        "Asia/Kolkata"
    )
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": 1.0})
    res = fill_gaps(df, freq="2h", start=start)
    assert res["ds"].tolist() == dates[first:].tolist()
    assert res["y"].notna().all()


@pytest.mark.parametrize(
    "dates, freq, start, end",
    [
        (["2024-01-01", "2024-01-03"], "D", "2024-01-03 12:00", "global"),
        (["2024-10-31", "2024-12-31"], "ME", "per_serie", "2024-12"),
    ],
)
def test_fill_gaps_pandas_bound_inside_last_period(dates, freq, start, end):
    df = pd.DataFrame({"unique_id": "a", "ds": pd.to_datetime(dates)})
    res = fill_gaps(df, freq=freq, start=start, end=end)
    assert res["ds"].iloc[-1] == pd.Timestamp(dates[-1])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize(
    "dates, pd_freq, pl_freq, start, expected_dates, expected_y",
    [
        # daily midnight, start at 23:00 selects Dec 31
        (
            ["2024-01-01", "2024-01-02", "2024-01-04"],
            "D",
            "1d",
            "2023-12-31T23:00",
            ["2023-12-31", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            [np.nan, 1.0, 2.0, np.nan, 3.0],
        ),
        # monthly, mid-month start selects Jan
        (
            ["2024-02-01", "2024-03-01", "2024-04-01"],
            "MS",
            "1mo",
            "2024-01-15",
            ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
            [np.nan, 1.0, 2.0, 3.0],
        ),
        # yearly, mid-year start selects 2020
        (
            ["2021-01-01", "2022-01-01", "2024-01-01"],
            "YS",
            "1y",
            "2020-06-15",
            ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"],
            [np.nan, 1.0, 2.0, np.nan, 3.0],
        ),
    ],
)
def test_fill_gaps_off_phase_explicit_start_parity(
    engine, dates, pd_freq, pl_freq, start, expected_dates, expected_y
):
    df = pd.DataFrame(
        {"unique_id": "a", "ds": pd.to_datetime(dates), "y": [1.0, 2.0, 3.0]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if engine == "polars":
            res = fill_gaps(pl.from_pandas(df), freq=pl_freq, start=start).to_pandas()
        else:
            res = fill_gaps(df, freq=pd_freq, start=start)
    expected = pd.DataFrame(
        {"unique_id": "a", "ds": pd.to_datetime(expected_dates), "y": expected_y}
    )
    pd.testing.assert_frame_equal(res, expected, check_dtype=False)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_fill_gaps_tz_aware_off_phase_start_parity(engine):
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"]).tz_localize(
        "America/New_York"
    )
    df = pd.DataFrame({"unique_id": "a", "ds": dates, "y": [1.0, 2.0, 3.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if engine == "polars":
            res = fill_gaps(
                pl.from_pandas(df), freq="1d", start="2023-12-31T23:00"
            ).to_pandas()
        else:
            res = fill_gaps(df, freq="D", start="2023-12-31T23:00")
    expected_dates = pd.date_range(
        "2023-12-31", "2024-01-04", freq="D", tz="America/New_York"
    )
    assert_times_equal(res["ds"], expected_dates)
    assert pd.isna(res["y"].iloc[0])
    assert pd.isna(res["y"].iloc[3])
    assert res["y"].dropna().to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_fill_gaps_warns_on_lost_values_parity(engine, warning_df):
    freq = "1y" if engine == "polars" else "YS"
    df = pl.from_pandas(warning_df) if engine == "polars" else warning_df
    with pytest.warns(UserWarning, match="Some values were lost during filling"):
        fill_gaps(df, freq=freq)


@pytest.mark.parametrize(
    "dates, freq, start, end, expected_dates, expected_y, warns",
    [
        # daily at 09:00, start at midnight keeps 09:00
        (
            [datetime(2024, 1, d, 9) for d in (2, 3, 4)],
            "1d",
            "2024-01-01",
            "global",
            [datetime(2024, 1, d, 9) for d in (1, 2, 3, 4)],
            [None, 1.0, 2.0, 3.0],
            False,
        ),
        # daily at 09:00, start later same day still selects Jan 1
        (
            [datetime(2024, 1, 1, 9), datetime(2024, 1, 2, 9)],
            "1d",
            "2024-01-01T12:00",
            "global",
            [datetime(2024, 1, 1, 9), datetime(2024, 1, 2, 9)],
            [1.0, 2.0],
            False,
        ),
        # hourly, exact bound snaps forward to first on-the-hour time >= 00:30
        (
            [datetime(2024, 1, 1, h) for h in (1, 2, 3)],
            "1h",
            "2024-01-01T00:30",
            "global",
            [datetime(2024, 1, 1, h) for h in (1, 2, 3)],
            [1.0, 2.0, 3.0],
            False,
        ),
        # hourly, exact bound past first time drops it and warns
        (
            [datetime(2024, 1, 1, h) for h in (1, 2, 3)],
            "1h",
            "2024-01-01T01:30",
            "global",
            [datetime(2024, 1, 1, h) for h in (2, 3)],
            [2.0, 3.0],
            True,
        ),
        # 2d multi-step, off-phase start snaps forward onto series phase
        (
            [datetime(2024, 1, 1), datetime(2024, 1, 3), datetime(2024, 1, 5)],
            "2d",
            "2023-12-31",
            "global",
            [datetime(2024, 1, 1), datetime(2024, 1, 3), datetime(2024, 1, 5)],
            [1.0, 2.0, 3.0],
            False,
        ),
        # 2mo multi-step, start selects period then snaps onto series phase
        (
            [datetime(2024, 3, 1), datetime(2024, 5, 1)],
            "2mo",
            "2024-01-15",
            "global",
            [datetime(2024, 1, 1), datetime(2024, 3, 1), datetime(2024, 5, 1)],
            [None, 1.0, 2.0],
            False,
        ),
        (
            [datetime(2024, 3, 1), datetime(2024, 5, 1)],
            "2mo",
            "2024-02-15",
            "global",
            [datetime(2024, 3, 1), datetime(2024, 5, 1)],
            [1.0, 2.0],
            False,
        ),
        # quarterly (3mo), start in Jan vs Feb
        (
            [datetime(2024, 4, 1), datetime(2024, 7, 1)],
            "1q",
            "2024-01-15",
            "global",
            [datetime(2024, 1, 1), datetime(2024, 4, 1), datetime(2024, 7, 1)],
            [None, 1.0, 2.0],
            False,
        ),
        (
            [datetime(2024, 4, 1), datetime(2024, 7, 1)],
            "1q",
            "2024-02-15",
            "global",
            [datetime(2024, 4, 1), datetime(2024, 7, 1)],
            [1.0, 2.0],
            False,
        ),
        # monthly end mid-month selects March and warns on dropped April value
        (
            [datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 4, 1)],
            "1mo",
            "per_serie",
            "2024-03-15",
            [datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 3, 1)],
            [1.0, 2.0, None],
            True,
        ),
        # weekly keeps series weekday
        (
            [datetime(2024, 1, 9, 9), datetime(2024, 1, 16, 9)],
            "1w",
            "2024-01-01",
            "global",
            [
                datetime(2024, 1, 2, 9),
                datetime(2024, 1, 9, 9),
                datetime(2024, 1, 16, 9),
            ],
            [None, 1.0, 2.0],
            False,
        ),
    ],
)
def test_fill_gaps_polars_explicit_bounds_keep_series_phase(
    dates, freq, start, end, expected_dates, expected_y, warns
):
    df = pl.DataFrame(
        {
            "unique_id": "a",
            "ds": dates,
            "y": [float(i + 1) for i in range(len(dates))],
        }
    )
    if warns:
        with pytest.warns(UserWarning, match="Some values were lost during filling"):
            res = fill_gaps(df, freq=freq, start=start, end=end)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = fill_gaps(df, freq=freq, start=start, end=end)
    assert res["ds"].to_list() == expected_dates
    assert res["y"].to_list() == expected_y


def test_fill_gaps_polars_date_monthly_and_month_end_keep_phase():
    monthly_date = pl.DataFrame(
        {
            "unique_id": "a",
            "ds": [date(2024, 2, 1), date(2024, 3, 1), date(2024, 4, 1)],
            "y": [1.0, 2.0, 3.0],
        }
    )
    res = fill_gaps(monthly_date, freq="1mo", start="2024-01-15")
    assert res["ds"].to_list() == [date(2024, m, 1) for m in (1, 2, 3, 4)]
    assert res["y"].to_list() == [None, 1.0, 2.0, 3.0]

    # month-end preserves day 31 even when snapped start lands in Feb
    month_end = pl.DataFrame(
        {
            "unique_id": "a",
            "ds": [date(2024, 1, 31), date(2024, 3, 31), date(2024, 4, 30)],
            "y": [1.0, 2.0, 3.0],
        }
    )
    with pytest.warns(UserWarning, match="Some values were lost during filling"):
        res_me = fill_gaps(month_end, freq="1mo", start="2024-02-15")
    assert res_me["ds"].to_list() == [
        date(2024, 2, 29),
        date(2024, 3, 31),
        date(2024, 4, 30),
    ]
    assert res_me["y"].to_list() == [None, 2.0, 3.0]


@pytest.mark.parametrize(
    "freq, a, b, expected_a, expected_b",
    [
        # hourly mixed phases (on the hour vs half past)
        (
            "1h",
            [datetime(2024, 1, 1, h) for h in (0, 1, 3, 4)],
            [datetime(2024, 1, 1, h, 30) for h in (0, 1, 3, 4)],
            [datetime(2024, 1, 1, h) for h in range(5)],
            [datetime(2024, 1, 1, h, 30) for h in range(5)],
        ),
        # 2h mixed phases (even vs odd hours)
        (
            "2h",
            [datetime(2024, 1, 1, h) for h in (0, 2, 6, 8)],
            [datetime(2024, 1, 1, h) for h in (1, 3, 7, 9)],
            [datetime(2024, 1, 1, h) for h in (0, 2, 4, 6, 8)],
            [datetime(2024, 1, 1, h) for h in (1, 3, 5, 7, 9)],
        ),
        # 2d mixed phases (odd vs even days)
        (
            "2d",
            [datetime(2024, 1, 1), datetime(2024, 1, 3), datetime(2024, 1, 7)],
            [datetime(2024, 1, 2), datetime(2024, 1, 6)],
            [datetime(2024, 1, d) for d in (1, 3, 5, 7)],
            [datetime(2024, 1, d) for d in (2, 4, 6)],
        ),
        # integer mixed phases (even vs odd)
        (
            2,
            [0, 2, 6, 8],
            [1, 3, 7, 9],
            [0, 2, 4, 6, 8],
            [1, 3, 5, 7, 9],
        ),
    ],
)
def test_fill_gaps_polars_global_start_keeps_series_phase(
    freq, a, b, expected_a, expected_b
):
    df = pl.DataFrame(
        {
            "unique_id": ["a"] * len(a) + ["b"] * len(b),
            "ds": a + b,
            "y": [float(i + 1) for i in range(len(a) + len(b))],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fill_gaps(df, freq=freq, start="global")
    assert res.filter(pl.col("unique_id") == "a")["ds"].to_list() == expected_a
    assert res.filter(pl.col("unique_id") == "b")["ds"].to_list() == expected_b
    assert res["y"].count() == len(a) + len(b)


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_fill_gaps_polars_global_end_does_not_exceed_data(tz):
    a = [datetime(2024, 1, 1, 9), datetime(2024, 1, 2, 9)]
    b = [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)]
    df = pl.DataFrame({"unique_id": ["a"] * 2 + ["b"] * 3, "ds": a + b, "y": [1.0] * 5})
    if tz is not None:
        df = df.with_columns(pl.col("ds").dt.replace_time_zone(tz))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fill_gaps(df, freq="1d")
    assert res.equals(df)


def test_fill_gaps_polars_int_explicit_start_and_dtype_limits():
    ints = pl.DataFrame({"unique_id": "a", "ds": [0, 2, 4], "y": [1.0, 2.0, 3.0]})
    with pytest.warns(UserWarning, match="Some values were lost during filling"):
        res = fill_gaps(ints, freq=2, start=1)
    assert res["ds"].to_list() == [2, 4]
    assert res["y"].to_list() == [2.0, 3.0]

    # preserves small int dtype without overflow
    df_i8 = pl.DataFrame(
        {"unique_id": "a", "ds": pl.Series([125, 127], dtype=pl.Int8), "y": [1.0, 2.0]}
    )
    res_i8 = fill_gaps(df_i8, freq=1)
    assert res_i8["ds"].dtype == pl.Int8
    assert res_i8["ds"].to_list() == [125, 126, 127]


@pytest.mark.parametrize(
    "ds, freq, start, end",
    [
        ([0, 2], 2, 1, 1),
        ([1, 2, 4], 1, 5, "global"),
        (
            [datetime(2024, 1, 1, 1), datetime(2024, 1, 1, 2)],
            "1h",
            "2024-01-01T03:00",
            "global",
        ),
        ([datetime(2024, 1, 1), datetime(2024, 1, 3)], "1d", "2024-01-04", "global"),
        ([date(2024, 1, 1), date(2024, 3, 1)], "1mo", "2024-04-01", "global"),
        ([date(2020, 1, 1), date(2022, 1, 1)], "1y", "2023-01-01", "global"),
    ],
)
def test_fill_gaps_polars_start_after_end(ds, freq, start, end):
    df = pl.DataFrame({"unique_id": "a", "ds": ds})
    with pytest.raises(ValueError, match="don't have any times"):
        fill_gaps(df, freq=freq, start=start, end=end)
