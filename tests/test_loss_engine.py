import pickle
from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest

import utilsforecast.losses as ufl
from utilsforecast._loss_base import _DEFAULT, SeasonalNaive, safe_div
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
        skipna=_DEFAULT,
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
        skipna=_DEFAULT,
        zero_division=_DEFAULT,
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
    return df if engine == "pandas" else _pl(df)


def _pl(df):
    # keep NaN as NaN: pl.from_pandas turns NaN into null by default
    return pl.from_pandas(df, nan_to_null=False)


def _to_pd(df):
    return df if isinstance(df, pd.DataFrame) else df.to_pandas()


def _one_group(engine, m1, y=None):
    df = pd.DataFrame(
        {"unique_id": ["a"] * len(m1), "y": y or [1.0] * len(m1), "m1": m1}
    )
    return df if engine == "pandas" else _pl(df)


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
        df = _pl(df)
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
        df, f32 = _pl(df), _pl(f32)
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


def test_polars_frame_holds_nan():
    df = _one_group("polars", [2.0, np.nan])
    assert df["m1"].is_nan().sum() == 1 and df["m1"].null_count() == 0


@pytest.mark.parametrize("skipna", [True, False])
def test_polars_null_and_nan_agree(skipna):
    nan = _one_group("polars", [2.0, 3.0, np.nan, 5.0])
    null = pl.from_pandas(nan.to_pandas())  # NaN -> null
    assert null["m1"].null_count() == 1
    res = [_AbsError()(d, ["m1"], skipna=skipna) for d in (nan, null)]
    pl.testing.assert_frame_equal(*res)


def test_polars_nan_component_is_missing():
    # 0 * inf = NaN inside _rows, not in the inputs
    df = _pl(
        pd.DataFrame({"unique_id": ["a", "a"], "y": [np.inf, 1.0], "m1": [0.0, 2.0]})
    )

    class _Prod(_AbsError):
        def _rows(self, y, pred, params):  # noqa: ARG002
            return {"value": y * pred}

    assert _Prod()(df, ["m1"])["m1"][0] == 2.0
    assert _Prod()(df, ["m1"], skipna=False)["m1"][0] is None


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_call_none_overrides_constructor_zero_division(engine):
    df = _one_group(engine, [1.0, 2.0], y=[0.0, 0.0])
    res = _Ratio(zero_division=0.0)(df, ["m1"], zero_division=None)
    assert pd.isna(_to_pd(res)["m1"].iloc[0])


def test_explicit_none_zero_division_rejected_on_non_ratio_loss():
    with pytest.raises(TypeError):
        _AbsError(zero_division=None)


class _Mase(Loss):
    name = "mase"
    needs_train = True
    ratio = True
    scale = SeasonalNaive(_AbsError())

    def __call__(
        self,
        df,
        models,
        seasonality,
        train_df,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        time_col="ds",
        *,
        skipna=_DEFAULT,
        zero_division=_DEFAULT,
    ):
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
            seasonality=seasonality,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (y - pred).abs()}

    def _finalize(self, g, params):  # noqa: ARG002
        return safe_div(g["value"], g.scale, g.ctx.zero_division)


def _scale_data(cutoff=True):
    """Pandas forecast frame (cutoffs 5 and 7) and sorted train frame (ds 0..9)."""
    df = _to_pd(_frame("pandas", cutoff))
    if cutoff:
        df["cutoff"] = df["cutoff"].map({1: 5, 2: 7})
    rng = np.random.default_rng(1)
    train = pd.DataFrame(
        [{"unique_id": u, "ds": t} for u in ["a", "b", "c"] for t in range(10)]
    )
    train["y"] = rng.uniform(1, 10, len(train))
    return df, train


def _engine(engine, *dfs):
    return [d if engine == "pandas" else _pl(d) for d in dfs]


def _assert_eq(engine, res, exp):
    if engine == "pandas":
        pd.testing.assert_frame_equal(res, exp.reset_index(drop=True))
    else:
        pl.testing.assert_frame_equal(res, exp)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_seasonal_naive_matches_mase(engine, cutoff):
    df, train = _engine(engine, *_scale_data(cutoff))
    res = _Mase()(df, MODELS, 2, train)
    exp = ufl.mase(df, MODELS, seasonality=2, train_df=train)
    _assert_eq(engine, res, exp)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_seasonal_naive_sorts_train_by_time(engine, cutoff):
    df, train = _scale_data(cutoff)
    shuffled = train.sample(frac=1.0, random_state=0)
    df, train, shuffled = _engine(engine, df, train, shuffled)
    _assert_eq(engine, _Mase()(df, MODELS, 2, shuffled), _Mase()(df, MODELS, 2, train))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_seasonal_naive_train_with_cutoff_column(engine):
    df, train = _scale_data()
    windows = pd.concat(
        [train[train["ds"] <= c].assign(cutoff=c) for c in [5, 7]], ignore_index=True
    )
    df, train, windows = _engine(engine, df, train, windows)
    _assert_eq(engine, _Mase()(df, MODELS, 2, windows), _Mase()(df, MODELS, 2, train))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_missing_train_series_raises(engine):
    df, train = _scale_data()
    df, train = _engine(engine, df, train[train["unique_id"] != "b"])
    with pytest.raises(ValueError, match="missing from the train_df: {'b'}"):
        _Mase()(df, MODELS, 2, train)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_zero_scale_is_null(engine):
    df, train = _scale_data(cutoff=False)
    train["y"] = 3.0
    df, train = _engine(engine, df, train)
    res = _to_pd(_Mase()(df, MODELS, 2, train))
    assert res[MODELS].isna().all().all()
    res = _to_pd(_Mase()(df, MODELS, 2, train, zero_division=0.0))
    assert (res[MODELS] == 0.0).all().all()
