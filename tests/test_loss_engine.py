import pickle
from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest

import utilsforecast.losses as ufl
from utilsforecast._loss_base import safe_div
from utilsforecast.losses import Loss

MODELS = ["m1", "m2"]


class _AbsError(Loss):
    name = "abs_err"

    def __call__(
        self,
        df,
        models,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        *,
        skipna=None,
    ):
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (y - pred).abs()}


class _SumAbsError(_AbsError):
    name = "sum_abs_err"
    agg = "sum"


class _SqError(_AbsError):
    name = "sq_err"

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (y - pred) ** 2}


class _Ratio(Loss):
    name = "ratio"
    agg = "sum"
    ratio = True

    def __call__(
        self,
        df,
        models,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        *,
        skipna=None,
        zero_division=None,
    ):
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"num": (y - pred).abs(), "den": y.abs()}

    def _finalize(self, g, params):  # noqa: ARG002
        return safe_div(g["num"], g["den"], g.ctx.zero_division)


def _frame(engine, cutoff=True):
    rng = np.random.default_rng(0)
    rows = []
    for c in [1, 2] if cutoff else [None]:
        for uid in ["a", "b", "c"]:
            for t in range(4):
                rows.append({"unique_id": uid, "cutoff": c, "ds": t})
    df = pd.DataFrame(rows)
    if not cutoff:
        df = df.drop(columns="cutoff")
    df["y"] = rng.uniform(1, 10, len(df))
    df["m1"] = df["y"] + rng.normal(0, 1, len(df))
    df["m2"] = df["y"] * 1.1
    return df if engine == "pandas" else pl.from_pandas(df)


def _to_pd(df):
    return df if isinstance(df, pd.DataFrame) else df.to_pandas()


def _one_group(engine, m1, y=None):
    df = pd.DataFrame(
        {"unique_id": ["a"] * len(m1), "y": y or [1.0] * len(m1), "m1": m1}
    )
    return df if engine == "pandas" else pl.from_pandas(df)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_engine_matches_mae_on_complete_data(engine, cutoff):
    df = _frame(engine, cutoff)
    res = _AbsError()(df, MODELS)
    exp = ufl.mae(df, MODELS)
    if engine == "pandas":
        pd.testing.assert_frame_equal(res, exp.reset_index(drop=True))
    else:
        pl.testing.assert_frame_equal(res, exp)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_engine_sorts_and_resets_index(engine):
    df = _to_pd(_frame(engine)).sample(frac=1.0, random_state=1)
    if engine == "polars":
        df = pl.from_pandas(df)
    res = _to_pd(_AbsError()(df, MODELS))
    keys = res[["cutoff", "unique_id"]]
    pd.testing.assert_frame_equal(
        keys, keys.sort_values(["cutoff", "unique_id"]).reset_index(drop=True)
    )
    if engine == "pandas":
        assert isinstance(res.index, pd.RangeIndex)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_engine_casts_integers(engine):
    df = pd.DataFrame(
        {
            "unique_id": ["a"],
            "y": np.array([0], dtype="uint8"),
            "m1": np.array([255], dtype="uint8"),
        }
    )
    f32 = pd.DataFrame(
        {"unique_id": ["a"], "y": np.float32([0.0]), "m1": np.float32([2.0])}
    )
    if engine == "polars":
        df, f32 = pl.from_pandas(df), pl.from_pandas(f32)
    assert _to_pd(_SqError()(df, ["m1"]))["m1"].iloc[0] == 65025.0
    res = _SqError()(f32, ["m1"])
    assert str(res["m1"].dtype).lower() == "float32"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_skipna_true_skips_missing(engine):
    df = _one_group(engine, [2.0, 3.0, np.nan, 5.0])
    res = _to_pd(_AbsError()(df, ["m1"]))
    assert res["m1"].iloc[0] == pytest.approx((1 + 2 + 4) / 3)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_skipna_false_propagates(engine):
    df = _one_group(engine, [2.0, 3.0, np.nan, 5.0])
    res = _to_pd(_AbsError(skipna=False)(df, ["m1"]))
    assert pd.isna(res["m1"].iloc[0])


def test_skipna_pandas_equals_polars():
    for skipna in [True, False]:
        res = [
            _to_pd(
                _AbsError()(
                    _one_group(e, [2.0, 3.0, np.nan, 5.0]), ["m1"], skipna=skipna
                )
            )
            for e in ["pandas", "polars"]
        ]
        pd.testing.assert_frame_equal(*res)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cls", [_AbsError, _SumAbsError])
def test_all_missing_group_is_null(engine, cls):
    df = _one_group(engine, [np.nan, np.nan])
    res = _to_pd(cls()(df, ["m1"]))
    assert pd.isna(res["m1"].iloc[0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_safe_div_zero_division(engine):
    df = _one_group(engine, [1.0, 2.0], y=[0.0, 0.0])
    assert pd.isna(_to_pd(_Ratio()(df, ["m1"]))["m1"].iloc[0])
    assert _to_pd(_Ratio(zero_division=0.0)(df, ["m1"]))["m1"].iloc[0] == 0.0
    assert _to_pd(_Ratio()(df, ["m1"], zero_division=0.0))["m1"].iloc[0] == 0.0


def test_zero_division_rejected_on_non_ratio_loss():
    with pytest.raises(TypeError):
        _AbsError(zero_division=0.0)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_call_overrides_constructor(engine):
    df = _one_group(engine, [2.0, 3.0, np.nan, 5.0])
    res = _to_pd(_AbsError(skipna=False)(df, ["m1"], skipna=True))
    assert res["m1"].iloc[0] == pytest.approx((1 + 2 + 4) / 3)


def test_name_and_pickle():
    inst = _AbsError()
    assert inst.__name__ == "abs_err"
    fn = pickle.loads(pickle.dumps(partial(inst, skipna=False)))
    res = fn(_one_group("pandas", [2.0, np.nan]), ["m1"])
    assert pd.isna(res["m1"].iloc[0])
