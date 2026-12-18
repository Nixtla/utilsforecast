"""`fill_gaps` and `id_time_grid` against `pd.date_range`, which is the oracle here."""

import warnings

import numpy as np
import pandas as pd
import pytest

from utilsforecast.preprocessing import (
    DroppedRowsWarning,
    GridInferenceWarning,
    MixedPhaseWarning,
    fill_gaps,
    id_time_grid,
)

# out: business hours, which raise for rows off whole hours (starts are random)
FREQS = [
    "D", "3D", "W-SUN", "2W-MON", "MS", "2MS", "QS", "YS", "ME", "2ME", "QE",
    "QE-NOV", "SMS", "SME",
    "B", "2B", "BMS", "BME", "BQS", "h", "30min", "90min", "15s", "CBD",
]  # fmt: skip
N = 15


def grid_of(freq, tz, rng, pre_epoch):
    """N + 1 points of `freq` from a random start, around 1970 if `pre_epoch`."""
    base, span = ("1969-03-01", 200) if pre_epoch else ("1990-01-01", 12000)
    for _ in range(50):
        start = pd.Timestamp(base) + pd.Timedelta(
            days=int(rng.integers(0, span)),
            seconds=int(rng.integers(0, 86400)),
        )
        f = freq
        if freq == "CBD":
            # holidays inside the range, so they matter
            days = start.normalize() + pd.to_timedelta([3, 10], "D")
            f = pd.offsets.CustomBusinessDay(holidays=list(days))
        try:
            return f, pd.date_range(start, periods=N + 1, freq=f, tz=tz)
        except Exception:  # a wall time the clock skips or repeats (pytz on pandas 2)
            continue
    raise AssertionError(f"no valid start for {freq!r} in {tz}")


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize("freq", FREQS)
def test_grid_is_date_range(freq, tz, seed):
    rng = np.random.default_rng(seed)
    freq, full = grid_of(freq, tz, rng, pre_epoch=seed == 0)
    expected = full[1:]
    # the stray goes between full[k] and full[k + 1]: first row on seed 0, else inside
    k = 0 if seed == 0 else int(rng.integers(1, N))
    # drop a few rows, never the last (the end); the first only if the stray precedes it
    dropped = rng.choice(np.arange(1 if k == 0 else 2, N), 4, replace=False)
    kept = expected.delete(dropped - 1)
    gap = full[k + 1] - full[k]
    stray = full[k] + (gap * rng.uniform(0.1, 0.9)).floor("s")
    assert full[k] < stray < full[k + 1]
    ds = kept.append(pd.DatetimeIndex([stray])).sort_values()
    df = pd.DataFrame(
        {"unique_id": "a", "ds": ds, "y": np.arange(len(ds), dtype=float)}
    )

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fill_gaps(df, freq, start="per_serie", end="per_serie")
    lost = [str(w.message) for w in rec if w.category is DroppedRowsWarning]
    assert len(lost) == 1
    # the stray disagrees with the other rows: the grid was chosen by majority
    assert [w.category for w in rec].count(MixedPhaseWarning) == 1
    assert "1 input row(s) not on the grid" in lost[0]
    assert "outside start/end" not in lost[0]

    assert out["ds"].tolist() == expected.tolist()
    on_grid = df[df["ds"] != stray]
    got = out.set_index("ds").loc[on_grid["ds"], "y"]
    np.testing.assert_array_equal(got.to_numpy(), on_grid["y"].to_numpy())
    assert out["y"].notna().sum() == len(on_grid)

    # without the stray every row agrees: no inference warning (nor anything else)
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridInferenceWarning)
        warnings.simplefilter("error", DroppedRowsWarning)
        fill_gaps(on_grid, freq, start="per_serie", end="per_serie")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = id_time_grid(df, freq, start="per_serie", end="per_serie")
    assert grid["ds"].tolist() == expected.tolist()
