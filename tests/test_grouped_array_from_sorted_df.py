import numpy as np
import pandas as pd
import polars as pl
import pytest

from utilsforecast.grouped_array import GroupedArray


@pytest.mark.parametrize(
    "frame", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
def test_from_sorted_df_supports_group_indexing(frame):
    df = frame({"unique_id": ["a", "a", "b"], "ds": [1, 2, 1], "y": [10.0, 20.0, 30.0]})
    groups = GroupedArray.from_sorted_df(df, "unique_id", "ds", "y")

    np.testing.assert_array_equal(groups[0], [[10.0], [20.0]])
    np.testing.assert_array_equal(groups[1], [[30.0]])
