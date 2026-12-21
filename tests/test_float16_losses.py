import math

import numpy as np
import pandas as pd
import pytest

import utilsforecast.losses as ufl


@pytest.mark.parametrize(
    "metric, expected", [(ufl.mse, 80000.0), (ufl.rmse, math.sqrt(80000))]
)
@pytest.mark.parametrize("skipna", [True, False])
def test_squared_losses_widen_float16_before_scoring(metric, expected, skipna):
    df = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "y": np.array([0, 400], dtype=np.float16),
            "worse": np.array([0, 0], dtype=np.float16),
            "better": np.array([1, 399], dtype=np.float16),
        }
    )
    original = df.copy()

    result = metric(df, ["worse", "better"], skipna=skipna).iloc[0]

    assert result["worse"] == pytest.approx(expected)
    assert result["better"] == pytest.approx(1.0)
    pd.testing.assert_frame_equal(df, original)


def test_mse_widens_float16_before_subtracting():
    df = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "y": np.array([60000, np.nan], dtype=np.float16),
            "model": np.array([-60000, 0], dtype=np.float16),
        }
    )
    assert ufl.mse(df, ["model"]).loc[0, "model"] == pytest.approx(120000.0**2)
    assert np.isnan(ufl.mse(df, ["model"], skipna=False).loc[0, "model"])
