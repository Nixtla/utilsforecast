"""Public `id_time_grid`: the grid of ids and times, without the data."""

from datetime import date, datetime
from typing import Union

import narwhals as nw

from ..compat import DFType
from ._pipeline import build_grid


def id_time_grid(
    df: DFType,
    freq: Union[str, int],
    start: Union[str, int, date, datetime] = "per_serie",
    end: Union[str, int, date, datetime] = "global",
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DFType:
    """Generate all expected combinations of ids and times.

    Each serie's grid starts from its own first timestamp and steps by `freq` in
    both directions. Bounds only limit the range, they never shift the grid.
    Hourly and finer frequencies are fixed durations. Daily and coarser ones
    follow the calendar on the wall clock, and a serie's grid sits where most of
    its rows are: time of day, day of the month and position within the step
    (e.g. which weekday for 'W', which month of the quarter for 'QS'), ties
    going to the earliest row; a serie whose rows are all on month ends stays
    on month ends. On a timezone-aware column these grids follow the local
    clock, or UTC for a serie whose rows agree on a UTC time of day but not on a
    local one. A serie whose rows never cross a DST change fits both clocks and
    uses the local one, so its filled rows can differ from a longer serie's that
    uses UTC. The anchor in `freq` (e.g. the 'SUN' in 'W-SUN') doesn't move the grid, a serie that doesn't start on it raises
    a warning.

    Args:
        df (pandas or polars DataFrame): Input data
        freq (str or int): Series' frequency. A pandas offset alias for pandas
            dataframes, a polars interval for polars ones, or a positive integer
            for integer time columns.
        start (str, int, date or datetime, optional): Earliest time of each serie's grid.
            * 'per_serie' uses each serie's first timestamp
            * 'global' uses the first timestamp seen in the data
            * A date, or a string with only a date such as '2000-01-01', is 00:00 of that day
            * A datetime, or a string with a time such as '2000-01-01 06:00', is that exact time
            * An integer, for integer time columns
            Strings must hold at least a full ISO date (YYYY-MM-DD).
            Timezone-naive values are wall times in the time column's timezone. A wall time
            the clock skips moves forward to the next valid time, and a repeated one is the
            first occurrence, or the second for a datetime with fold=1.
            A timezone-aware value requires a timezone-aware time column.
            Defaults to "per_serie".
        end (str, int, date or datetime, optional): Latest time of each serie's grid.
            * 'per_serie' uses each serie's last timestamp
            * 'global' uses the last timestamp seen in the data
            * A date, or a string with only a date such as '2000-01-01', is the whole day
            * A datetime, or a string with a time such as '2000-01-01 06:00', is that exact time
            * An integer, for integer time columns
            Same parsing rules as `start`.
            Defaults to "global".
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.

    Returns:
        pandas or polars DataFrame: Dataframe with expected ids and times, sorted by
            id and time. The id and time columns keep their types.

    Raises:
        ValueError: If the inputs are invalid, there are duplicate (id, time) pairs or
            a serie has no times between its start and end.
        NotImplementedError: If `freq` isn't supported.
    """
    frame, grid, _, _ = build_grid(df, freq, start, end, id_col, time_col)
    if grid is None:
        grid = frame.select(id_col, time_col)
    return nw.maybe_reset_index(grid).to_native()
