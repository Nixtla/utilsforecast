"""Utilities to validate input data"""

__all__ = [
    "ensure_time_dtype",
    "validate_format",
    "validate_freq",
]


import re
from datetime import timedelta
from typing import List, Optional, Tuple, Union

import narwhals.stable.v2 as nw
import pandas as pd

from .compat import DataFrame, DFType, Series, pl_DataFrame


def _nw_series(s: Union[pd.Index, Series]) -> nw.Series:
    if isinstance(s, pd.Index):
        # narwhals doesn't wrap pandas Index objects
        s = pd.Series(s, copy=False)
    return nw.from_native(s, series_only=True)


def _is_int_dtype(s: Union[pd.Index, Series]) -> bool:
    return _nw_series(s).dtype.is_integer()


def _is_dt_dtype(s: Union[pd.Index, Series]) -> bool:
    s = _nw_series(s)
    if s.dtype == nw.Unknown and s.implementation.is_pandas():
        # narwhals maps pandas tz names outside [a-zA-Z/], like 'America/New_York'
        # or 'Etc/GMT+1', to Unknown
        return pd.api.types.is_datetime64_any_dtype(s.to_native().dtype)
    # is_temporal() minus Duration and Time: only points in time qualify
    return isinstance(s.dtype, (nw.Date, nw.Datetime))


def _is_dt_or_int(s: Series) -> bool:
    return _is_dt_dtype(s) or _is_int_dtype(s)


def _has_nulls(s: Series) -> bool:
    return _nw_series(s).null_count() > 0


# a UTC offset counts only after a time of day, so dash dates like 31-12-2020 don't
_TIME = r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
_OFFSET = r"\s?(?:Z|[+-]\d{2}(?::?\d{2})?)$"
_TIME_WITH_OFFSET = _TIME + _OFFSET
_ISO = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:([ T])[0-9]{2}:[0-9]{2}(:[0-9]{2})?)?")


def _fixed_offset(code: str) -> str:
    """'P01', 'P0100', 'M0530' -> '+01:00', '+01:00', '-05:30'."""
    sign = "+" if code[0] == "P" else "-"
    digits = code[1:].ljust(4, "0")
    return f"{sign}{digits[:2]}:{digits[2:]}"


def _parse_naive(
    times: nw.Series, time_col: str, first: Optional[str] = None
) -> nw.Series:
    """Parse strings without UTC offsets; `first` is the first of them, if known."""
    formats: List[Optional[str]] = [None]
    iso = _ISO.fullmatch(first) if first else None
    if iso and times.implementation.is_polars():
        # polars parses a given format several times faster than it infers one.
        # Only for strings shaped like the first one, digit by digit: before
        # 1.29 polars reads other characters as digits when given a format.
        # The rest get the inferred parse
        shape = re.sub("[0-9]", "[0-9]", first)  # type: ignore[arg-type]
        if times.str.contains(f"^{shape}$").all():
            sep, seconds = iso.groups()
            time = f"{sep}%H:%M" + (":%S" if seconds else "") if sep else ""
            formats.insert(0, "%Y-%m-%d" + time)
    error = None
    for format in formats:
        try:
            parsed = times.str.to_datetime(format)
        except Exception as e:  # each backend raises its own parse error type
            error = e
            continue
        # pandas parses offset spellings the regex doesn't know (like ` UTC`) and
        # converts them to UTC, or returns an object column if they differ
        # (pandas 2); polars rejects them. Rows pandas couldn't read as strings
        # come back null.
        n_nulls = parsed.null_count()
        if (
            parsed.dtype == nw.Datetime
            and parsed.dtype.time_zone is None
            and (n_nulls == 0 or n_nulls == times.null_count())
        ):
            return parsed
    raise ValueError(
        f"Failed to parse '{time_col}' from string to datetime. "
        "Please make sure that it contains valid timestamps or integers."
    ) from error


def _split_offset(
    times: nw.Series, first: Optional[str], time_col: str
) -> Tuple[Optional[str], nw.Series, Optional[str]]:
    """The UTC offset shared by all strings, the strings without it, and the
    first of those if it's known."""
    multiple_offsets_msg = (
        f"The time column ('{time_col}') has multiple UTC offsets. "
        "Please convert it to a single time zone first."
    )
    values = None
    match = re.search(_TIME_WITH_OFFSET, first) if first else None
    if match:
        # the first string ends in a time of day and an offset. Strings usually
        # all spell these alike, so check the tails of that length instead of the
        # full strings: they repeat even when the timestamps don't
        suffix = re.search(_OFFSET, first).group()  # type: ignore
        tails = times.str.tail(len(match.group())).unique()
        if tails.null_count():
            pass  # nulls and non-strings take the full scan
        elif tails.str.contains(f"^{_TIME}{re.escape(suffix)}$").all():
            # one offset, spelled one way: cut it instead of using a regex
            native = times.to_native()
            if times.implementation.is_polars():
                native = native.str.strip_suffix(suffix)
            else:
                native = native.str.removesuffix(suffix)
            code = suffix.strip().replace("Z", "+00").replace(":", "")
            tz = _fixed_offset(code.replace("+", "P").replace("-", "M"))
            times = nw.from_native(native, series_only=True)
            return tz, times, first[: -len(suffix)]  # type: ignore
        elif tails.str.contains("^" + _TIME_WITH_OFFSET).all():
            values = tails  # offsets or spellings differ: sort them out below
    if values is None:
        # scan each distinct string once
        values = times.drop_nulls().unique()
    n_with_offset = values.str.contains(_TIME_WITH_OFFSET).fill_null(False).sum()
    if not n_with_offset:
        return None, times, None
    if n_with_offset < len(values):
        raise ValueError(multiple_offsets_msg)
    # every non-null row has an offset: encode its sign as P/M, since only
    # the last +/- of a timestamp can be the offset's
    codes = (
        values.str.replace(r"Z$", "+00")
        .str.replace(r"^.*\+", "P")
        .str.replace(r"^.*-", "M")
        .str.replace_all(r"[:\s]", "")
        .unique()
        .to_list()
    )
    offsets = {_fixed_offset(code) for code in codes}
    if len(offsets) > 1:
        raise ValueError(multiple_offsets_msg)
    return offsets.pop(), times.str.replace(_OFFSET, ""), None


def ensure_time_dtype(df: DFType, time_col: str = "ds") -> DFType:
    """Make sure that `time_col` contains timestamps or integers.

    If it contains strings, they are parsed as timestamps, the same way on
    pandas and polars:

    * strings without a UTC offset give naive timestamps.
    * strings that all carry the same UTC offset after the time of day
      (`+01:00`, `+0100`, `+01` or `Z`) keep that fixed offset, e.g.
      `"2020-01-01 10:00+01:00"` has hour 10. Polars only has whole-hour fixed
      offsets, so offsets like `+05:30` raise there: parse them with a named
      time zone such as 'Asia/Kolkata' first.
    * strings with different offsets, or with and without an offset, raise a
      ValueError: convert them to a single time zone first.
    """
    if _is_dt_or_int(df[time_col]):
        return df
    frame = nw.from_native(df, eager_only=True)
    times = frame[time_col]
    if times.dtype != nw.String:
        raise ValueError(f"'{time_col}' should have valid timestamps or integers.")
    # the first string tells which shortcut to try; nulls, non-strings and
    # strings with line breaks get none
    first = next(iter(times.head(1).to_list()), None)
    if not isinstance(first, str) or "\n" in first:
        first = None
    parsed = parse_error = None
    if first and "0" <= first[-1] <= "9" and not re.search(_TIME_WITH_OFFSET, first):
        # the first string has no offset and ends in a digit. A string with an
        # offset can't follow its format, so if they all parse there are no
        # offsets to look for. (Other endings don't qualify: pandas reads
        # `10:00Z` as naive after `10:00z`.)
        try:
            parsed = _parse_naive(times, time_col, first)
        except ValueError as e:
            parse_error = e
    if parsed is None:
        tz, times, first = _split_offset(times, first, time_col)
        if tz is None and parse_error is not None:
            raise parse_error
        # parse the wall clock, then attach the offset, so no backend shifts to UTC
        parsed = _parse_naive(times, time_col, first)
        if tz is not None:
            tz = "UTC" if tz == "+00:00" else tz
            try:
                if tz != "UTC" and parsed.implementation.is_polars():
                    # polars is slow to localize, even to a fixed offset: shift
                    # the wall clock to UTC and convert back, which is free
                    offset = timedelta(hours=int(tz[:3]), minutes=int(tz[0] + tz[4:]))
                    utc = (parsed - offset).dt.replace_time_zone("UTC")
                    parsed = utc.dt.convert_time_zone(tz)
                else:
                    parsed = parsed.dt.replace_time_zone(tz)
            except Exception as e:  # polars has no fixed offsets like +05:30
                raise ValueError(
                    f"The UTC offset '{tz}' in '{time_col}' isn't supported by this "
                    "backend. Please parse it with a named time zone such as "
                    "'Asia/Kolkata' first."
                ) from e
    return frame.with_columns(parsed.alias(time_col)).to_native()


def validate_format(
    df: DataFrame,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: Optional[str] = "y",
) -> None:
    """Ensure DataFrame has expected format.

    Args:
        df (pandas or polars DataFrame): DataFrame with time series in long format.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.

    Returns:
        None
    """
    if not isinstance(df, (pd.DataFrame, pl_DataFrame)):
        raise ValueError(
            f"`df` must be either pandas or polars dataframe, got {type(df)}"
        )

    # required columns
    expected_cols = {id_col, time_col}
    if target_col is not None:
        expected_cols.add(target_col)
    missing_cols = sorted(expected_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"The following columns are missing: {missing_cols}")

    # nulls
    if _has_nulls(df[id_col]):
        raise ValueError(f"The id column ('{id_col}') contains null values.")
    if _has_nulls(df[time_col]):
        raise ValueError(f"The time column ('{time_col}') contains null values.")

    # time col
    if not _is_dt_or_int(df[time_col]):
        times_dtype = df[time_col].dtype
        raise ValueError(
            f"The time column ('{time_col}') should have either timestamps or integers, got '{times_dtype}'."
        )

    # target col
    if target_col is None:
        return None
    target = df[target_col]
    # narwhals doesn't count booleans as numeric
    if not _nw_series(target).dtype.is_numeric():
        raise ValueError(
            f"The target column ('{target_col}') should have a numeric data type, got '{target.dtype}')"
        )


def validate_freq(
    times: Series,
    freq: Union[str, int],
) -> None:
    if _is_int_dtype(times) and (not isinstance(freq, int) or isinstance(freq, bool)):
        raise ValueError(
            "Time column contains integers but the specified frequency is not an integer. "
            "Please provide a valid integer, e.g. `freq=1`"
        )
    if _is_dt_dtype(times) and isinstance(freq, int):
        raise ValueError(
            "Time column contains timestamps but the specified frequency is an integer. "
            "Please provide a valid pandas or polars offset, e.g. `freq='D'` or `freq='1d'`."
        )
    # string freqs follow each backend's own grammar (pandas offsets, polars
    # durations): catch pandas aliases and unitless numbers in polars
    is_polars = _nw_series(times).implementation.is_polars()
    if is_polars and isinstance(freq, str):
        if re.fullmatch(r"-?(\d+[a-z_]+)+", freq) is None:
            raise ValueError(
                "You must specify a valid polars offset when using polars dataframes. "
                "You can find the available offsets in "
                "https://pola-rs.github.io/polars/py-polars/html/reference/expressions/api/polars.Expr.dt.offset_by.html"
            )
