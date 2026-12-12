# ruff: noqa: ARG001
"""Checked by mypy, not collected by pytest: `@loss` keeps the signature."""

import pandas as pd

from utilsforecast.losses._spec import Spec, loss


@loss.point()
def abs_error(
    df: pd.DataFrame,
    models: list[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    *,
    skipna: bool = True,
) -> Spec:
    return Spec(rows=lambda y, p: (y - p).abs())


def _calls(df: pd.DataFrame) -> None:
    abs_error(df, ["m"], skipna=False)
    abs_error(df, ["m"], zero_division=0.0)  # type: ignore[call-arg]
