"""Utilities to validate input data"""

__all__ = [
    "check_horizon",
    "ensure_time_dtype",
    "group_keys",
    "validate_format",
    "validate_freq",
]


import builtins
import numbers
import re
from datetime import timedelta
from typing import Any, List, Optional, Sequence, Tuple, Union

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BaseOffset

from .compat import DataFrame, DFType, Series, pl, pl_DataFrame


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


_sorted = builtins.sorted  # validate_format's `sorted` argument shadows it


def _increasing_in_runs(id_changed: np.ndarray, times: np.ndarray) -> bool:
    """Whether `times` strictly increase inside every run of equal ids."""
    return bool(((times[1:] > times[:-1]) | id_changed).all())


def group_keys(df: Any, id_col: str, cutoff_col: str) -> List[str]:
    """Columns that identify a group: `[cutoff_col, id_col]` if `df` has the
    cutoff column, else `[id_col]`."""
    return [cutoff_col, id_col] if cutoff_col in df.columns else [id_col]


def _is_sorted(frame: nw.DataFrame, keys: List[str], time_col: str, name: str) -> bool:
    if len(frame) < 2:
        return True
    id_changed = np.zeros(len(frame) - 1, dtype=bool)
    for k in keys:
        if frame.implementation.is_polars():  # compare natively, no Python objects
            native = frame[k].to_native()
            id_changed |= (native[1:] != native[:-1]).to_numpy()
        else:
            values = frame[k].to_numpy()
            id_changed |= values[1:] != values[:-1]
    times = frame[time_col]
    if _is_dt_dtype(times.to_native()):  # tz-aware pandas times become Timestamps
        times = times.cast(nw.Int64)
    if not _increasing_in_runs(id_changed, times.to_numpy()):
        return False
    # the runs follow the backend's sort order, so each group is a single run
    runs = frame.select(keys)[np.flatnonzero(np.append(True, id_changed))]
    row = "__ufl_row"
    try:
        return runs.with_row_index(row).sort(keys)[row].is_sorted()
    except TypeError as e:  # pandas can't order object columns of mixed types
        col = next((k for k in keys if frame.schema[k] == nw.Object), keys[-1])
        raise ValueError(
            f"`{name}`: column '{col}' has mixed types and can't be checked for sorting."
        ) from e


def validate_format(
    df: DataFrame,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: Optional[str] = "y",
    *,
    cutoff_col: Optional[str] = None,
    value_cols: Sequence[str] = (),
    unique: bool = False,
    sorted: bool = False,
    name: str = "df",
) -> List[str]:
    """Check that `df` is a valid long-format frame of time series.

    Args:
        df (pandas or polars DataFrame): DataFrame with time series in long format.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target, must be
            numeric. None skips it. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies each cutoff. Only
            checked when `df` has it. Defaults to None.
        value_cols (sequence of str): Other columns that must be numeric.
            Defaults to ().
        unique (bool): Reject repeated (cutoff, id, time) rows. Defaults to False.
        sorted (bool): Require the rows to be sorted by (cutoff, id, time),
            with increasing times in each group. Defaults to False.
        name (str): Name of the argument, used in the error messages.
            Defaults to 'df'.

    Returns:
        list of str: The group keys, see `group_keys`.

    Raises:
        ValueError: If any check fails.
    """
    if not isinstance(df, (pd.DataFrame, pl_DataFrame)):
        raise ValueError(
            f"`{name}`: must be either pandas or polars dataframe, got {type(df)}"
        )
    cutoff = cutoff_col if cutoff_col is not None and cutoff_col in df.columns else None
    keys = [id_col] if cutoff is None else [cutoff, id_col]

    # required columns
    required = [id_col, time_col, *value_cols]
    if target_col is not None:
        required.append(target_col)
    missing_cols = _sorted(set(required) - set(df.columns))
    if missing_cols:
        raise ValueError(f"`{name}`: The following columns are missing: {missing_cols}")

    # nulls
    if _has_nulls(df[id_col]):
        raise ValueError(f"`{name}`: The id column ('{id_col}') contains null values.")
    if _has_nulls(df[time_col]):
        raise ValueError(
            f"`{name}`: The time column ('{time_col}') contains null values."
        )
    if cutoff is not None and _has_nulls(df[cutoff]):
        raise ValueError(f"`{name}`: column '{cutoff}' contains null values.")

    # time and cutoff kinds
    times = df[time_col]
    time_is_dt = _is_dt_dtype(times)
    if not (time_is_dt or _is_int_dtype(times)):
        raise ValueError(
            f"`{name}`: The time column ('{time_col}') should have either timestamps "
            f"or integers, got '{times.dtype}'."
        )
    if cutoff is not None:
        cutoffs = df[cutoff]
        if not (_is_dt_dtype(cutoffs) if time_is_dt else _is_int_dtype(cutoffs)):
            kind = "timestamps" if time_is_dt else "integers"
            raise ValueError(
                f"`{name}`: column '{cutoff}' must have the same kind as the time "
                f"column '{time_col}' ({kind}), got '{cutoffs.dtype}'."
            )

    # numeric columns, narwhals doesn't count booleans as numeric
    if target_col is not None and not _nw_series(df[target_col]).dtype.is_numeric():
        raise ValueError(
            f"`{name}`: The target column ('{target_col}') should have a numeric "
            f"data type, got '{df[target_col].dtype}'."
        )
    for col in value_cols:
        if not _nw_series(df[col]).dtype.is_numeric():
            raise ValueError(
                f"`{name}`: column '{col}' must be numeric (not bool), "
                f"got '{df[col].dtype}'."
            )

    if not (unique or sorted):
        return keys
    frame = nw.from_native(df, eager_only=True)
    error = None
    if sorted:
        # sorted rows have no duplicates, so only look for them if this fails
        try:
            if _is_sorted(frame, keys, time_col, name):
                return keys
            error = ValueError(
                f"`{name}`: rows must be sorted by {[*keys, time_col]}, with "
                f"increasing times in each group."
            )
        except ValueError as e:  # mixed-type ids
            error = e
    if unique and frame.select(*keys, time_col).is_duplicated().any():
        raise ValueError(
            f"`{name}`: found duplicated rows for the columns {[*keys, time_col]}."
        )
    if error is not None:
        raise error
    return keys


def check_horizon(h: Any, *, name: str = "h", allow_zero: bool = True) -> None:
    """Check that `h` is an integer (not a bool), >= 0 or >= 1 if `allow_zero=False`."""
    lower = 0 if allow_zero else 1
    if not isinstance(h, numbers.Integral) or isinstance(h, bool) or h < lower:
        raise ValueError(f"`{name}`: must be an integer >= {lower}, got {h!r}.")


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


def _check_freq(
    times: Series,
    freq: Union[str, int, BaseOffset],
    *,
    name: str = "freq",
) -> None:
    """Check that `freq` is a valid frequency for `times`.

    Integer times need an integer `freq`. Timestamps need a pandas offset
    (an alias like 'D' or a `DateOffset`) on pandas and a polars duration string
    like '1d' on polars, with real polars units only and no step finer than the
    column's resolution (polars would truncate it). Zero steps are rejected;
    negative steps such as `-1` or '-1d' are allowed. Stricter than
    `validate_freq`, which lets other freq types, unknown pandas aliases or
    polars units and zero steps through.
    """
    try:
        _check_freq_unprefixed(times, freq)
    except ValueError as e:
        raise ValueError(f"`{name}`: {e}") from e


def _check_freq_unprefixed(times: Series, freq: Union[str, int, BaseOffset]) -> None:
    if isinstance(freq, np.integer):
        freq = int(freq)
    validate_freq(times, freq)
    if _is_int_dtype(times):
        if freq == 0:
            raise ValueError("the frequency can't be zero.")
        return
    if not _is_dt_dtype(times):
        raise ValueError(
            f"Time column should have either timestamps or integers, got '{times.dtype}'."
        )
    # lazy: preprocessing imports this module
    from .preprocessing._freq import _POLARS_RE, check_step_fits_unit, parse_freq

    is_polars = _nw_series(times).implementation.is_polars()
    if is_polars:  # real time units only, so no 'i' (index count)
        valid = isinstance(freq, str) and _POLARS_RE.match(freq) is not None
    else:
        valid = isinstance(freq, (str, BaseOffset))
    if valid and is_polars:
        step = [int(n) for n in re.findall(r"\d+", str(freq))]
    elif valid:
        try:
            step = [pd.tseries.frequencies.to_offset(freq).n]
        except ValueError:
            valid = False
    if not valid:
        backend = "polars duration like '1d'" if is_polars else "pandas offset like 'D'"
        raise ValueError(
            f"Time column contains timestamps but the frequency {freq!r} isn't a "
            f"valid {backend}."
        )
    if not any(step):
        raise ValueError(f"the frequency {freq!r} can't be zero.")
    if is_polars:  # polars truncates finer steps (pandas changes the resolution)
        # months are whole days, so only the other parts can be too fine
        rest = re.sub(r"\d+(mo|q|y)", "", str(freq).lstrip("-"))
        if not rest:
            return
        fixed = parse_freq(rest, "polars")
        dtype = times.dtype
        is_date = dtype == pl.Date
        check_step_fits_unit(fixed, "ms" if is_date else dtype.time_unit, freq, is_date)
