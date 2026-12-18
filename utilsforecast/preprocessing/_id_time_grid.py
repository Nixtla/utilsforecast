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

    The grid, and the rules for `start` and `end`, are those of `fill_gaps`.
    Unlike `fill_gaps`, no other columns are carried.

    Args:
        df (pandas or polars DataFrame): Input data
        freq (str or int): Series' frequency. A pandas offset alias for pandas
            dataframes, a polars interval for polars ones, or a positive integer
            for integer time columns.
        start (str, int, date or datetime, optional): Same as in `fill_gaps`.
            Defaults to "per_serie".
        end (str, int, date or datetime, optional): Same as in `fill_gaps`.
            Defaults to "global".
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        time_col (str, optional): Column that identifies each timestamp. Defaults to 'ds'.

    Returns:
        pandas or polars DataFrame: Dataframe with expected ids and times, sorted by
            id and time. The id and time columns keep their types.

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
    """
    frame, grid, _, _ = build_grid(df, freq, start, end, id_col, time_col)
    if grid is None:
        grid = frame.select(id_col, time_col)
    return nw.maybe_reset_index(grid).to_native()
