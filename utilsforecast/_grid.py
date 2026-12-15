"""Backend-neutral grid arithmetic for `fill_gaps` (private)."""

import re
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

StepKind = Literal["int", "fixed", "day", "month", "bday"]

_UNIT_NANOS = {"ns": 1, "us": 10**3, "ms": 10**6, "s": 10**9}
_POLARS_RE = re.compile(r"^(\d+)(ns|us|ms|s|m|h|d|w|mo|q|y)$")
# polars suffix -> (kind, n multiplier)
_POLARS_UNITS = {
    "ns": ("fixed", 1),
    "us": ("fixed", 10**3),
    "ms": ("fixed", 10**6),
    "s": ("fixed", 10**9),
    "m": ("fixed", 60 * 10**9),
    "h": ("fixed", 3600 * 10**9),
    "d": ("day", 1),
    "w": ("day", 7),
    "mo": ("month", 1),
    "q": ("month", 3),
    "y": ("month", 12),
}
_O = pd.offsets
_ANCHORED = (
    _O.Week,
    _O.MonthBegin,
    _O.MonthEnd,
    _O.QuarterBegin,
    _O.QuarterEnd,
    _O.YearBegin,
    _O.YearEnd,
    _O.BusinessDay,
)


@dataclass(frozen=True)
class Step:
    kind: StepKind
    # int: integer step | fixed: nanoseconds | day: days (week = 7n)
    # month: months (quarter 3n, year 12n) | bday: business days
    n: int
    # only for anchored pandas freqs: W-*, MS, ME, QS-*, QE-*, YS-*, YE-*, B
    anchor: Optional[pd.offsets.BaseOffset] = None


def _positive(n: int, freq) -> int:
    if n <= 0:
        raise ValueError(f"freq must be positive, got {freq!r}.")
    return n


def _parse_pandas(freq, original) -> Step:
    offset = to_offset(freq)
    n = _positive(offset.n, original)
    # Day is a Tick subclass in some pandas versions, so check it first
    if isinstance(offset, _O.Day):
        return Step("day", n)
    if isinstance(offset, _O.Tick):
        return Step("fixed", offset.nanos)  # nanos already includes n
    # a "C" string always has the default weekmask and no holidays
    if isinstance(offset, _O.BusinessDay):
        return Step("bday", n, offset.base)
    kind_n = None
    # exact class checks: the business variants subclass these
    cls = type(offset)
    if cls is _O.Week:
        kind_n = ("day", 7 * n)
    elif cls in (_O.MonthBegin, _O.MonthEnd):
        kind_n = ("month", n)
    elif cls in (_O.QuarterBegin, _O.QuarterEnd):
        kind_n = ("month", 3 * n)
    elif cls in (_O.YearBegin, _O.YearEnd):
        kind_n = ("month", 12 * n)
    if kind_n is None:
        raise NotImplementedError(f"freq {original!r} is not supported by fill_gaps.")
    return Step(kind_n[0], kind_n[1], offset.base)


def _parse_polars(freq: str) -> Step:
    m = _POLARS_RE.match(freq)
    if m is None:
        raise NotImplementedError(f"freq {freq!r} is not supported by fill_gaps.")
    kind, mult = _POLARS_UNITS[m.group(2)]
    return Step(kind, _positive(int(m.group(1)), freq) * mult)


def parse_freq(
    freq: Union[str, int, np.integer], backend: Literal["pandas", "polars"]
) -> Step:
    """Translate `freq` into a backend-neutral `Step`. Pure: never looks at data."""
    if isinstance(freq, (int, np.integer)):
        return Step("int", _positive(int(freq), freq))
    if backend == "polars":
        return _parse_polars(freq)
    return _parse_pandas(freq, freq)


def check_step_fits_unit(step: Step, unit: str) -> None:
    """Raise if a fixed step isn't a whole multiple of the datetime `unit`."""
    if step.kind != "fixed" or step.n % _UNIT_NANOS[unit] == 0:
        return
    name = next(
        (f"{step.n // v}{k}" for k, v in reversed(_UNIT_NANOS.items()) if step.n % v == 0),
        f"{step.n}ns",
    )
    raise ValueError(
        f"freq step {name} is finer than the {unit!r} resolution of the time column."
    )
