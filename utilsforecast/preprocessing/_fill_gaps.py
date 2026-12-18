"""Public `fill_gaps`: complete each serie's grid and gather the other columns onto it."""

import warnings
from datetime import date, datetime
from typing import Union

import narwhals as nw

from ..compat import DFType
from ._frames import gather_others
from ._pipeline import DroppedRowsWarning, build_grid, plain


def fill_gaps(
    df: DFType,
    freq: Union[str, int],
    start: Union[str, int, date, datetime] = "per_serie",
    end: Union[str, int, date, datetime] = "global",
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DFType:
    """Enforce start and end datetimes for dataframe.

    Each serie's grid steps by `freq` in both directions and sits where most of
    its rows are, ties going to the earliest row. Bounds only limit the range,
    they never shift the grid. Hourly and finer frequencies are fixed durations,
    except business hours ('bh'), which always follow the local clock. Daily and
    coarser ones follow the calendar on the wall clock, and their grid also sits
    on the most common time of day, day of the month and position within the
    step (e.g. which weekday for 'W', which month of the quarter for 'QS'); a
    serie stays on month ends when that places more of its rows than its most
    common day of the month, or as many with a month-end freq such as 'ME' or
    'QE'. Business and semi-month frequencies (e.g. 'BMS', 'BQE', 'BYS', 'SMS',
    'CBMS') take the day of the month from the rule, not from the rows. On a
    timezone-aware column these grids follow the local clock, or UTC for a serie
    whose rows agree on a UTC time of day but not on a local one. A serie whose
    rows never cross a DST change fits both clocks and uses the local one, so
    its filled rows can differ from a longer serie's that uses UTC. The anchor
    in `freq` (e.g. the 'SUN' in 'W-SUN') doesn't move the grid. A serie that
    doesn't start on it warns with an `AnchorWarning`. Input rows that aren't on
    the grid are dropped with a `DroppedRowsWarning`.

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
        pandas or polars DataFrame: Dataframe with gaps filled, sorted by id and time,
            with columns `[id_col, time_col, *other columns]` and, for pandas, a new
            RangeIndex. The id and time columns keep their types. New rows have nulls
            in the other columns, so pandas casts their ints to float and their bools
            to object.

    Raises:
        ValueError: If the inputs are invalid, there are duplicate (id, time) pairs or
            a serie has no times between its start and end, or, with business hours
            ('bh'), a grid time falls in a time the clock skips at a DST change.
        NotImplementedError: If `freq` isn't supported, or, with business hours
            ('bh'), a serie's rows aren't on whole hours from the opening.

    Warns:
        GridInferenceWarning: Base of the next three; filter it to mute them.
        MixedPhaseWarning: If a serie's rows disagree on where its grid sits.
        ClockWarning: If a serie's grid follows UTC, not the local clock.
        AnchorWarning: If a serie doesn't start on the anchor of `freq`.
        DroppedRowsWarning: If input rows are off the grid or outside start/end.
    """
    frame, grid, src, lost = build_grid(df, freq, start, end, id_col, time_col)
    if grid is None:
        frame = nw.maybe_reset_index(frame)
        return frame.select(
            id_col, time_col, *frame.drop(id_col, time_col).columns
        ).to_native()
    others = frame.drop(id_col, time_col).to_native()
    others = gather_others(others, src)
    res = nw.concat([grid, nw.from_native(others, eager_only=True)], how="horizontal")
    outside, off_grid = lost
    if outside.size or off_grid.size:
        parts = []
        if outside.size:
            uid, ds = frame.select(id_col, time_col).row(int(outside[0]))
            parts.append(
                f"{outside.size} input row(s) are outside start/end and were dropped, "
                f"e.g. ({id_col}={plain(uid)!r}, {time_col}={ds})"
            )
        if off_grid.size:
            uid, ds = frame.select(id_col, time_col).row(int(off_grid[0]))
            parts.append(
                f"{off_grid.size} input row(s) not on the grid of freq {freq!r}, "
                f"e.g. ({id_col}={plain(uid)!r}, {time_col}={ds}). "
                "Make sure all your times meet the specified frequency"
            )
        warnings.warn(
            f"Some values were lost during filling: {'; '.join(parts)}.",
            DroppedRowsWarning,
            stacklevel=2,
        )
    return nw.maybe_reset_index(res).to_native()
