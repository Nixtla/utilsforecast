"""Conversion between dataframes and int64 arrays (private)."""

from datetime import tzinfo
from typing import Optional, Union

import narwhals as nw
import numpy as np
import pandas as pd

from ..compat import pl, pl_DataFrame, pl_Series
from ._freq import I8


def time_to_i8(times) -> tuple[np.ndarray, Optional[str], Optional[Union[tzinfo, str]]]:
    """Times as int64: raw ints, or epoch values in their unit (UTC if tz-aware)."""
    if isinstance(times, pl_Series):
        if times.dtype == pl.Date:
            times = times.cast(pl.Datetime("ms"))
        if times.dtype == pl.Datetime:
            dtype = times.dtype
            return times.to_physical().to_numpy(), dtype.time_unit, dtype.time_zone
    elif pd.api.types.is_datetime64_any_dtype(times.dtype):
        idx = pd.DatetimeIndex(times)
        return idx.asi8, idx.unit, idx.tz
    values = np.asarray(times.to_numpy())
    if values.dtype.kind == "u" and values.size and values.max() > np.uint64(I8.max):
        raise ValueError(
            f"Time column {times.name!r} has values above the int64 maximum."
        )
    return values.astype(np.int64), None, None


def _i8_to_time(
    values: np.ndarray, like, unit: Optional[str], tz: Optional[Union[tzinfo, str]]
):
    """Inverse of `time_to_i8`, with the exact dtype of `like`."""
    if unit is not None:
        values = values.view(f"M8[{unit}]")
    if isinstance(like, pl_Series):
        out = pl_Series(like.name, values)
        if tz is not None:
            assert isinstance(tz, str)  # polars dtypes carry the zone name
            out = out.dt.replace_time_zone("UTC").dt.convert_time_zone(tz)
        return out.cast(like.dtype)
    out = pd.Series(values, name=like.name)
    if tz is not None:
        out = out.dt.tz_localize("UTC").dt.tz_convert(tz)
    return out.astype(like.dtype)


def series_codes(df, id_col: str):
    """Sorted unique ids and each row's position in them."""
    if isinstance(df, pl_DataFrame):
        ids = df[id_col]
        if ids.dtype.is_integer() and ids.null_count() == 0:
            # numpy factorizes ints faster than a polars group_by
            codes, uniques = pd.factorize(ids.to_numpy(), sort=True)
            uids = pl_Series(id_col, uniques, dtype=ids.dtype)
            return nw.from_native(uids, series_only=True), codes.astype(np.int64)
        # group_by runs on all cores; its row order isn't guaranteed, so map rows back
        groups = (
            df.select(id_col)
            .with_row_index("__row")
            .group_by(id_col)
            .agg("__row")
            .sort(id_col)
        )
        rows = groups["__row"]
        codes = np.empty(len(df), dtype=np.int64)
        codes[rows.explode().to_numpy()] = np.repeat(
            np.arange(len(groups)), rows.list.len().to_numpy()
        )
        return nw.from_native(groups[id_col], series_only=True), codes
    codes, uniques = pd.factorize(df[id_col], sort=True)
    uids = pd.Series(uniques, name=id_col, dtype=df[id_col].dtype)
    return nw.from_native(uids, series_only=True), codes.astype(np.int64, copy=False)


def grid_frame(
    uids,
    grid_codes,
    grid_times,
    times,
    id_col: str,
    time_col: str,
    unit: Optional[str],
    tz: Optional[Union[tzinfo, str]],
):
    """Grid frame with one row per (id, time), the time with the dtype of `times`."""
    # a fresh RangeIndex: narwhals<2.25 keeps the repeated labels of uids[grid_codes]
    grid_ids = nw.maybe_reset_index(uids[grid_codes])
    grid_ds = nw.from_native(_i8_to_time(grid_times, times, unit, tz), series_only=True)
    return nw.from_dict(
        {id_col: grid_ids.alias(id_col), time_col: grid_ds.alias(time_col)}
    )


def gather_others(others, src: np.ndarray):
    """Rows `src` of `others` (-1 gives nulls), with a fresh index."""
    if isinstance(others, pl_DataFrame):
        idx = pl.Series(src)
        return others.select(pl.all().gather(pl.when(idx >= 0).then(idx)))
    return others.reset_index(drop=True).reindex(src).reset_index(drop=True)
