"""Utilities to validate input data"""

__all__ = [
    "check_frame",
    "check_freq",
    "check_horizon",
    "ensure_time_dtype",
    "group_keys",
    "validate_format",
    "validate_freq",
]


import builtins
import numbers
import re
from typing import Any, List, Optional, Sequence, Union

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BaseOffset

from .compat import DataFrame, DFType, Series, pl, pl_DataFrame, pl_Series


def _nw_series(s: Union[pd.Index, Series]) -> nw.Series:
    if isinstance(s, pd.Index):
        # narwhals doesn't wrap pandas Index objects
        s = pd.Series(s, copy=False)
    return nw.from_native(s, series_only=True)


def _is_int_dtype(s: Union[pd.Index, Series]) -> bool:
    return _nw_series(s).dtype.is_integer()


def _is_dt_dtype(s: Union[pd.Index, Series]) -> bool:
    s = _nw_series(s)
    if isinstance(s.dtype, (nw.Unknown, nw.Time)) and s.implementation.is_pandas():
        # narwhals maps pandas tz names outside [a-zA-Z/], like 'America/New_York'
        # or 'Etc/GMT+1', to Unknown, or to Time for pyarrow on narwhals < 2.20
        return pd.api.types.is_datetime64_any_dtype(s.to_native().dtype)
    # is_temporal() minus Duration and Time: only points in time qualify
    return isinstance(s.dtype, (nw.Date, nw.Datetime))


def _is_numeric_dtype(s: Series) -> bool:
    s = _nw_series(s)
    if isinstance(s.dtype, nw.Unknown) and s.implementation.is_pandas():
        # narwhals maps float16 (< 2.23) and some arrow decimals (>= 2.16) to
        # Unknown, as well as sparse dtypes, which stay rejected
        dtype = s.to_native().dtype
        return pd.api.types.is_numeric_dtype(dtype) and not isinstance(
            dtype, pd.SparseDtype
        )
    # narwhals doesn't count booleans as numeric
    return s.dtype.is_numeric()


def _is_dt_or_int(s: Series) -> bool:
    return _is_dt_dtype(s) or _is_int_dtype(s)


def _has_nulls(s: Series) -> bool:
    return _nw_series(s).null_count() > 0


def ensure_time_dtype(df: DFType, time_col: str = "ds") -> DFType:
    """Make sure that `time_col` contains timestamps or integers.
    If it contains strings, try to cast them as timestamps.

    Polars converts strings with UTC offsets to UTC. To keep a specific time
    zone, parse the column before calling this."""
    times = df[time_col]
    if _is_dt_or_int(times):
        return df
    parse_err_msg = (
        f"Failed to parse '{time_col}' from string to datetime. "
        "Please make sure that it contains valid timestamps or integers."
    )
    if isinstance(times, pd.Series) and (
        pd.api.types.is_string_dtype(times)
        # object columns with strings and nulls
        or pd.api.types.infer_dtype(times) == "string"
    ):
        try:
            times = pd.to_datetime(times)
        except ValueError:
            raise ValueError(parse_err_msg)
        # pandas 2 returns an object column for mixed offsets instead of raising
        if not pd.api.types.is_datetime64_any_dtype(times):
            raise ValueError(parse_err_msg)
        df = df.copy(deep=False)
        df[time_col] = times
    elif isinstance(times, pl_Series) and times.dtype == pl.Utf8:
        try:
            times = times.str.to_datetime()
        except (pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError):
            raise ValueError(parse_err_msg)
        df = df.with_columns(times)
    else:
        raise ValueError(f"'{time_col}' should have valid timestamps or integers.")
    return df


_sorted = builtins.sorted  # check_frame's `sorted` argument shadows it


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
        values = frame[k].to_numpy()
        id_changed |= values[1:] != values[:-1]
    if not _increasing_in_runs(id_changed, frame[time_col].to_numpy()):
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


def check_frame(
    df: DataFrame,
    *,
    id_col: str,
    time_col: str,
    target_col: Optional[str] = None,
    cutoff_col: Optional[str] = None,
    value_cols: Sequence[str] = (),
    unique: bool = False,
    sorted: bool = False,
    name: str = "df",
) -> List[str]:
    """Check that `df` is a valid long-format frame of time series.

    Args:
        df (pandas or polars DataFrame): DataFrame with time series in long format.
        id_col (str): Column that identifies each serie.
        time_col (str): Column that identifies each timestamp.
        target_col (str, optional): Column that contains the target, must be
            numeric. Defaults to None.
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
    if target_col is not None and not _is_numeric_dtype(df[target_col]):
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
    if unique and frame.select(*keys, time_col).is_duplicated().any():
        raise ValueError(
            f"`{name}`: found duplicated rows for the columns {[*keys, time_col]}."
        )
    if sorted and not _is_sorted(frame, keys, time_col, name):
        raise ValueError(
            f"`{name}`: rows must be sorted by {[*keys, time_col]}, with increasing "
            f"times in each group."
        )
    return keys


def validate_format(
    df: DataFrame,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: Optional[str] = "y",
    *,
    name: str = "df",
) -> None:
    """Ensure DataFrame has expected format.

    Args:
        df (pandas or polars DataFrame): DataFrame with time series in long format.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        name (str, optional): Name of the argument, used in the error messages.
            Defaults to 'df'.

    Returns:
        None
    """
    check_frame(df, id_col=id_col, time_col=time_col, target_col=target_col, name=name)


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


def check_freq(
    times: Series,
    freq: Union[str, int, BaseOffset],
    *,
    name: str = "freq",
) -> None:
    """Check that `freq` is a valid frequency for `times`.

    Integer times need an integer `freq`. Timestamps need a pandas offset
    (an alias like 'D' or a `DateOffset`) on pandas and a polars duration string
    like '1d' on polars. Zero steps are rejected; negative steps such as `-1` or
    '-1d' are allowed. Stricter than `validate_freq`, which lets other freq
    types, unknown pandas aliases and zero steps through.
    """
    try:
        _check_freq(times, freq)
    except ValueError as e:
        raise ValueError(f"`{name}`: {e}") from e


def _check_freq(times: Series, freq: Union[str, int, BaseOffset]) -> None:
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
    is_polars = _nw_series(times).implementation.is_polars()
    valid = isinstance(freq, str) if is_polars else isinstance(freq, (str, BaseOffset))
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
