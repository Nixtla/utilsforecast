import re

import numpy as np
import pandas as pd
import pytest

from utilsforecast._grid import check_step_fits_unit, parse_freq


@pytest.mark.parametrize(
    "freq,backend,kind,n",
    [
        (3, "pandas", "int", 3),
        (np.int64(2), "polars", "int", 2),
        ("h", "pandas", "fixed", 3_600_000_000_000),
        ("24h", "polars", "fixed", 86_400_000_000_000),
        ("10min", "pandas", "fixed", 600_000_000_000),
        ("10m", "polars", "fixed", 600_000_000_000),
        ("D", "pandas", "day", 1),
        ("1d", "polars", "day", 1),
        ("W-SUN", "pandas", "day", 7),
        ("2w", "polars", "day", 14),
        ("MS", "pandas", "month", 1),
        ("3MS", "pandas", "month", 3),
        ("ME", "pandas", "month", 1),
        ("QS-NOV", "pandas", "month", 3),
        ("2QS", "pandas", "month", 6),
        ("1q", "polars", "month", 3),
        ("YS", "pandas", "month", 12),
        ("YE-FEB", "pandas", "month", 12),
        ("1y", "polars", "month", 12),
        ("B", "pandas", "bday", 1),
        ("2B", "pandas", "bday", 2),
        ("C", "pandas", "bday", 1),
    ],
)
def test_parse_freq(freq, backend, kind, n):
    step = parse_freq(freq, backend)
    assert (step.kind, step.n) == (kind, n)


def test_anchor_only_for_anchored_pandas():
    assert parse_freq("W-SUN", "pandas").anchor is not None
    assert parse_freq("D", "pandas").anchor is None
    assert parse_freq("1w", "polars").anchor is None


@pytest.mark.parametrize(
    "freq,backend",
    [
        ("SMS", "pandas"),
        ("SME", "pandas"),
        ("BMS", "pandas"),
        ("BME", "pandas"),
        ("BQS", "pandas"),
        ("BYS", "pandas"),
        ("bh", "pandas"),
        ("WOM-1MON", "pandas"),
        ("1d12h", "polars"),
    ],
)
def test_unsupported_freq(freq, backend):
    with pytest.raises(NotImplementedError, match=re.escape(freq)):
        parse_freq(freq, backend)


@pytest.mark.parametrize("freq", [0, -1, "0D", "0d"])
def test_non_positive_freq(freq):
    with pytest.raises(ValueError):
        parse_freq(freq, "polars" if freq == "0d" else "pandas")


def test_step_finer_than_unit():
    with pytest.raises(ValueError, match="ms"):
        check_step_fits_unit(parse_freq("1ms", "pandas"), "s")
