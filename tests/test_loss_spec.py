# ruff: noqa: ARG001, ARG005
import inspect
import pickle
import typing
import warnings
from functools import partial

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import polars.testing
import pytest

import utilsforecast.losses as ufl
from utilsforecast._loss_spec import (
    LossMeta,
    ScaleContext,
    Spec,
    in_sample_mean,
    loss,
    loss_meta,
    safe_div,
    seasonal_naive,
)

MODELS = ["m1", "m2"]


@loss.point()
def _abs_error(
    df, models, id_col="unique_id", target_col="y", cutoff_col="cutoff", *, skipna=True
):
    return Spec(rows=lambda y, p: (y - p).abs())


@loss.point()
def _sum_abs_error(
    df, models, id_col="unique_id", target_col="y", cutoff_col="cutoff", *, skipna=True
):
    return Spec(rows=lambda y, p: (y - p).abs(), agg="sum")


@loss.point()
def _sq_error(
    df, models, id_col="unique_id", target_col="y", cutoff_col="cutoff", *, skipna=True
):
    return Spec(rows=lambda y, p: (y - p) ** 2)


@loss.point()
def _ratio(
    df,
    models,
    id_col="unique_id",
    target_col="y",
    cutoff_col="cutoff",
    *,
    skipna=True,
    zero_division=None,
):
    return Spec(
        rows={"err": lambda y, p: (y - p).abs(), "scale": lambda y, p: y.abs()},
        agg="sum",
        combine=lambda g: safe_div(g["err"], g["scale"], zero_division),
    )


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
    res = _abs_error(df, MODELS)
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
    res = _to_pd(_abs_error(df, MODELS))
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
    assert _to_pd(_sq_error(df, ["m1"]))["m1"].iloc[0] == 65025.0
    res = _sq_error(f32, ["m1"])
    assert str(res["m1"].dtype).lower() == "float32"


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_skipna_true_skips_missing(engine):
    df = _one_group(engine, [2.0, 3.0, np.nan, 5.0])
    res = _to_pd(_abs_error(df, ["m1"]))
    assert res["m1"].iloc[0] == pytest.approx((1 + 2 + 4) / 3)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_skipna_false_propagates(engine):
    df = _one_group(engine, [2.0, 3.0, np.nan, 5.0])
    res = _to_pd(_abs_error(df, ["m1"], skipna=False))
    assert pd.isna(res["m1"].iloc[0])


def test_skipna_pandas_equals_polars():
    for skipna in [True, False]:
        res = [
            _to_pd(
                _abs_error(
                    _one_group(e, [2.0, 3.0, np.nan, 5.0]), ["m1"], skipna=skipna
                )
            )
            for e in ["pandas", "polars"]
        ]
        pd.testing.assert_frame_equal(*res)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("fn", [_abs_error, _sum_abs_error])
def test_all_missing_group_is_null(engine, fn):
    df = _one_group(engine, [np.nan, np.nan])
    res = _to_pd(fn(df, ["m1"]))
    assert pd.isna(res["m1"].iloc[0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_safe_div_zero_division(engine):
    df = _one_group(engine, [1.0, 2.0], y=[0.0, 0.0])
    assert pd.isna(_to_pd(_ratio(df, ["m1"]))["m1"].iloc[0])
    assert _to_pd(_ratio(df, ["m1"], zero_division=0.0))["m1"].iloc[0] == 0.0


def test_zero_division_rejected_on_non_ratio_loss():
    df = _one_group("pandas", [1.0])
    with pytest.raises(TypeError):
        _abs_error(df, ["m1"], zero_division=0.0)
    with pytest.raises(TypeError):
        _abs_error(df, ["m1"], zero_division=None)


def test_name_and_pickle():
    assert _abs_error.__name__ == "_abs_error"
    assert pickle.loads(pickle.dumps(_abs_error)) is _abs_error


def test_polars_frame_holds_nan():
    df = _one_group("polars", [2.0, np.nan])
    assert df["m1"].is_nan().sum() == 1 and df["m1"].null_count() == 0


@pytest.mark.parametrize("skipna", [True, False])
def test_polars_null_and_nan_agree(skipna):
    nan = _one_group("polars", [2.0, 3.0, np.nan, 5.0])
    null = pl.from_pandas(nan.to_pandas())  # NaN -> null
    assert null["m1"].null_count() == 1
    res = [_abs_error(d, ["m1"], skipna=skipna) for d in (nan, null)]
    pl.testing.assert_frame_equal(*res)


def test_polars_nan_component_is_missing():
    # 0 * inf = NaN inside _rows, not in the inputs
    df = _pl(
        pd.DataFrame({"unique_id": ["a", "a"], "y": [np.inf, 1.0], "m1": [0.0, 2.0]})
    )

    @loss.point()
    def _prod(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        return Spec(rows=lambda y, p: y * p)

    assert _prod(df, ["m1"])["m1"][0] == 2.0
    assert _prod(df, ["m1"], skipna=False)["m1"][0] is None


@loss.point(needs_train=True)
def _mase(
    df,
    models,
    seasonality,
    train_df,
    id_col="unique_id",
    target_col="y",
    cutoff_col="cutoff",
    time_col="ds",
    *,
    skipna=True,
    zero_division=None,
):
    return Spec(
        rows=lambda y, p: (y - p).abs(),
        scale=seasonal_naive(lambda y, naive: (y - naive).abs(), seasonality),
        combine=lambda g: safe_div(g["value"], g.scale, zero_division),
    )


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
    res = _mase(df, MODELS, 2, train)
    exp = ufl.mase(df, MODELS, seasonality=2, train_df=train)
    _assert_eq(engine, res, exp)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_seasonal_naive_sorts_train_by_time(engine, cutoff):
    df, train = _scale_data(cutoff)
    shuffled = train.sample(frac=1.0, random_state=0)
    df, train, shuffled = _engine(engine, df, train, shuffled)
    _assert_eq(engine, _mase(df, MODELS, 2, shuffled), _mase(df, MODELS, 2, train))


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("scale", ["seasonal_naive", "in_sample_mean"])
def test_train_scale_with_cutoff_column(engine, scale):
    df, train = _scale_data()
    windows = pd.concat(
        [train[train["ds"] <= c].assign(cutoff=c) for c in [5, 7]], ignore_index=True
    )
    exp_mean = _mae_over_mean_expected(df, train, ["cutoff", "unique_id"])
    df, train, windows = _engine(engine, df, train, windows)
    if scale == "seasonal_naive":
        _assert_eq(engine, _mase(df, MODELS, 2, windows), _mase(df, MODELS, 2, train))
    else:
        res = _to_pd(_mae_over_mean(df, MODELS, windows))
        keys = ["cutoff", "unique_id"]
        pd.testing.assert_frame_equal(res[keys + MODELS], exp_mean, check_dtype=False)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_missing_train_series_raises(engine):
    df, train = _scale_data()
    df, train = _engine(engine, df, train[train["unique_id"] != "b"])
    with pytest.raises(ValueError, match="missing from the train_df: {'b'}"):
        _mase(df, MODELS, 2, train)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_zero_scale_is_null(engine):
    df, train = _scale_data(cutoff=False)
    train["y"] = 3.0
    df, train = _engine(engine, df, train)
    res = _to_pd(_mase(df, MODELS, 2, train))
    assert res[MODELS].isna().all().all()
    res = _to_pd(_mase(df, MODELS, 2, train, zero_division=0.0))
    assert (res[MODELS] == 0.0).all().all()


@loss.point(needs_train=True)
def _mae_over_mean(
    df,
    models,
    train_df,
    id_col="unique_id",
    target_col="y",
    cutoff_col="cutoff",
    time_col="ds",
    *,
    skipna=True,
):
    return Spec(
        rows=lambda y, p: (y - p).abs(),
        scale=in_sample_mean(),
        combine=lambda g: safe_div(g["value"], g.scale, None),
    )


def _mae_over_mean_expected(df, train, keys):
    out = []
    for key, g in df.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        uid, cutoff = row["unique_id"], row.get("cutoff")
        tr = train[train["unique_id"] == uid]
        if cutoff is not None:
            tr = tr[tr["ds"] <= cutoff]
        for m in MODELS:
            row[m] = (g["y"] - g[m]).abs().mean() / tr["y"].mean()
        out.append(row)
    return pd.DataFrame(out)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_in_sample_mean_scale(engine, cutoff):
    df, train = _scale_data(cutoff)
    keys = ["cutoff", "unique_id"] if cutoff else ["unique_id"]
    exp = _mae_over_mean_expected(df, train, keys)
    df, train = _engine(engine, df, train)
    res = _to_pd(_mae_over_mean(df, MODELS, train))
    pd.testing.assert_frame_equal(res[keys + MODELS], exp, check_dtype=False)


def _train_mean(ctx: ScaleContext):
    """A user scale written only against ScaleContext: in_sample_mean without cutoffs."""
    return (
        ctx.train_df.group_by(ctx.id_col)
        .agg(nw.col(ctx.target_col).mean().alias("scale"))
        .join(ctx.df.select(*ctx.group_cols).unique(), on=ctx.id_col)
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_custom_scale_uses_public_context(engine):
    @loss.point(needs_train=True)
    def mae_over_train_mean(
        df,
        models,
        train_df,
        id_col="unique_id",
        target_col="y",
        time_col="ds",
        *,
        skipna=True,
    ):
        return Spec(
            rows=lambda y, p: (y - p).abs(),
            scale=_train_mean,
            combine=lambda g: safe_div(g["value"], g.scale, None),
        )

    df, train = _engine(engine, *_scale_data(cutoff=False))
    _assert_eq(
        engine,
        mae_over_train_mean(df, MODELS, train),
        _mae_over_mean(df, MODELS, train),
    )


def test_custom_scale_without_scale_column_raises():
    @loss.point()
    def bad(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        return Spec(
            rows=lambda y, p: (y - p).abs(),
            scale=lambda ctx: ctx.df.select(*ctx.group_cols).unique(),
            combine=lambda g: g["value"] / g.scale,
        )

    df, _ = _scale_data(cutoff=False)
    with pytest.raises(ValueError, match='"scale" column'):
        bad(df, MODELS)


@pytest.mark.parametrize("seasonality", [0, 1.5, "2"])
def test_seasonal_naive_rejects_bad_seasonality(seasonality):
    seasonal_naive(lambda y, naive: y, np.int64(2))  # numpy ints are fine
    with pytest.raises((TypeError, ValueError), match="seasonality"):
        seasonal_naive(lambda y, naive: (y - naive).abs(), seasonality)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_in_sample_mean_zero_is_null(engine, cutoff):
    df, train = _scale_data(cutoff)
    train["y"] = 0.0
    df, train = _engine(engine, df, train)
    res = _to_pd(_mae_over_mean(df, MODELS, train))
    assert res[MODELS].isna().all().all()


@loss.volatility(uses_target=False)
def _fpc(
    df,
    models,
    id_col="unique_id",
    time_col="ds",
    target_col="y",
    cutoff_col="cutoff",
    *,
    skipna=True,
    zero_division=None,
):
    def row(y, p):
        before, update = p
        den = update.abs() + before.abs()
        return safe_div(200 * (update - before).abs(), den, zero_division)

    return Spec(rows=row)


def _cv_frame(engine, drop_cutoff=None):
    """Overlapping windows: cutoffs 0..3, horizon 3, one 0/0 pair and one NaN."""
    rng = np.random.default_rng(2)
    rows = [
        {"unique_id": u, "cutoff": c, "ds": c + h}
        for u in ["a", "b", "c"]
        for c in range(4)
        for h in range(1, 4)
        if not (u == "b" and c == drop_cutoff)
    ]
    df = pd.DataFrame(rows)
    df["y"] = rng.uniform(1, 10, len(df))
    df["m1"] = df["y"] + rng.normal(0, 1, len(df))
    df["m2"] = df["y"] * rng.uniform(0.8, 1.2, len(df))
    zero = (df["unique_id"] == "a") & (df["ds"] == 3) & df["cutoff"].isin([1, 2])
    df.loc[zero, "m2"] = 0.0
    df.loc[(df["unique_id"] == "c") & (df["ds"] == 4), "m1"] = np.nan
    return df if engine == "pandas" else _pl(df)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_revision_matches_forecast_percentage_change(engine):
    df = _cv_frame(engine)
    res = _fpc(df, MODELS, zero_division=0.0)
    _assert_eq(engine, res, ufl.forecast_percentage_change(df, MODELS))
    first = _to_pd(res).query("cutoff == 0")
    assert first[MODELS].isna().all().all()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_revision_keeps_uneven_cutoff_warning(engine):
    df = _cv_frame(engine, drop_cutoff=2)
    with pytest.warns(UserWarning, match="not evenly spaced"):
        res = _fpc(df, MODELS, zero_division=0.0)
    with pytest.warns(UserWarning, match="not evenly spaced"):
        exp = ufl.forecast_percentage_change(df, MODELS)
    _assert_eq(engine, res, exp)


@pytest.mark.parametrize("fn", [_fpc, ufl.forecast_percentage_change])
def test_uneven_cutoff_warning_points_at_caller(fn):
    df = _cv_frame("polars", drop_cutoff=2)
    with pytest.warns(UserWarning, match="not evenly spaced") as record:
        fn(df, MODELS)
    assert record[0].filename == __file__


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_revision_requires_cutoff(engine):
    df = _frame(engine, cutoff=False)
    with pytest.raises(ValueError, match="Revision losses compare forecasts"):
        _fpc(df, MODELS)


def scored(df, models, id_col, target_col):
    """A whole-frame metric written the old way: returns rows in reverse order."""
    df = nw.from_native(df, eager_only=True)
    keys = [c for c in ["cutoff", id_col] if c in df.columns]
    res = (
        df.with_columns((nw.col(target_col) - nw.col(m)).abs().alias(m) for m in models)
        .group_by(keys)
        .agg(nw.col(*models).mean())
        .sort(keys, descending=True)
    )
    return res.to_native()


def test_input_kind_validated():
    with pytest.raises(ValueError, match="input_kind"):
        loss(input_kind="bogus")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_skipna_must_be_bool(engine):
    with pytest.raises(TypeError, match="skipna"):
        _abs_error(_one_group(engine, [2.0]), ["m1"], skipna=None)


def _lazy_cases():
    for cutoff in [True, False]:
        df, train = _engine("polars", *_scale_data(cutoff))
        yield "abs_error", cutoff, _abs_error, (df, MODELS), {}
        yield "ratio", cutoff, _ratio, (df, MODELS), {}
        yield "mase", cutoff, _mase, (df, MODELS, 2, train), {}
    yield "fpc", True, _fpc, (_cv_frame("polars"), MODELS), {"zero_division": 0.0}


@pytest.mark.parametrize(
    "fn, args, kwargs",
    [pytest.param(*c[2:], id=f"{c[0]}-cutoff={c[1]}") for c in _lazy_cases()],
)
def test_lazy_matches_eager(fn, args, kwargs):
    lazy_args = [a.lazy() if isinstance(a, pl.DataFrame) else a for a in args]
    res = fn(*lazy_args, **kwargs)
    assert isinstance(res, pl.LazyFrame)
    pl.testing.assert_frame_equal(res.collect(), fn(*args, **kwargs))


@pytest.mark.parametrize("cutoff", [True, False])
def test_lazy_unsorted_train_matches_sorted(cutoff):
    df, train = _scale_data(cutoff)
    shuffled = train.sample(frac=1.0, random_state=0)
    df, train, shuffled = _engine("polars", df, train, shuffled)
    res = _mase(df.lazy(), MODELS, 2, shuffled.lazy()).collect()
    pl.testing.assert_frame_equal(res, _mase(df, MODELS, 2, train))


def test_lazy_missing_train_series_raises():
    df, train = _scale_data()
    df, train = _engine("polars", df, train[train["unique_id"] != "b"])
    with pytest.raises(ValueError, match="missing from the train_df"):
        _mase(df.lazy(), MODELS, 2, train.lazy())


_BASE = ("df", "models", "id_col", "target_col")


def test_loss_requires_df_param():
    with pytest.raises(TypeError, match="f.*df"):

        @loss.point()
        def f(data, models, id_col="unique_id", target_col="y", *, skipna=True):
            return Spec(rows=lambda y, p: y - p)


def _decorate(params, **kwargs):
    src = f"@loss(**kw)\ndef f({params}, *, skipna=True):\n    return Spec(rows=lambda y, p: y)"
    exec(src, {"loss": loss, "Spec": Spec, "kw": kwargs})


_ALL = ", ".join(_BASE)


@pytest.mark.parametrize("missing", ["models", "id_col", "target_col"])
def test_loss_requires_models_id_target(missing):
    params = ", ".join(p for p in _BASE if p != missing)
    with pytest.raises(TypeError, match=f"f.*{missing}"):
        _decorate(params)


def test_interval_loss_requires_level():
    with pytest.raises(TypeError, match="f.*level"):
        _decorate(_ALL, input_kind="interval")
    _decorate(f"{_ALL}, level", input_kind="interval")


def test_quantile_loss_does_not_require_q():
    _decorate(_ALL, input_kind="quantile")


def test_train_loss_requires_train_df_and_time_col():
    with pytest.raises(TypeError, match="f.*train_df"):
        _decorate(f"{_ALL}, time_col", needs_train=True)
    with pytest.raises(TypeError, match="f.*time_col"):
        _decorate(f"{_ALL}, train_df", needs_train=True)
    _decorate(f"{_ALL}, train_df, time_col", needs_train=True)


def test_revision_loss_requires_time_col():
    with pytest.raises(TypeError, match="f.*time_col"):
        _decorate(_ALL, revision=True)
    _decorate(f"{_ALL}, time_col", revision=True)


def test_quantiles_loss_quantiles_param_is_optional():
    _decorate(_ALL, input_kind="quantiles")


def test_spec_agg_validated():
    with pytest.raises(ValueError, match="agg"):
        Spec(rows=lambda y, p: y - p, agg="median")


def test_spec_mask_validated():
    with pytest.raises(ValueError, match="mask"):
        Spec(rows=lambda y, p: y - p, mask="components")


@pytest.mark.parametrize("rows, exc", [(1, TypeError), ({}, ValueError)])
def test_spec_rows_validated(rows, exc):
    with pytest.raises(exc, match="rows"):
        Spec(rows=rows)


def test_spec_rows_components_must_be_callable():
    with pytest.raises(TypeError, match="rows"):
        Spec(rows={"a": 1}, combine=lambda g: g["a"])


@pytest.mark.parametrize("field", ["combine", "scale"])
def test_spec_combine_scale_must_be_callable(field):
    with pytest.raises(TypeError, match=field):
        Spec(rows=lambda y, p: y - p, **{field: 1})


def test_spec_multi_component_needs_combine():
    f = lambda y, p: y - p  # noqa: E731
    with pytest.raises(ValueError, match="combine"):
        Spec(rows={"a": f, "b": f})


@pytest.mark.parametrize("name", ["_n", "_ok", "_complete"])
def test_spec_rejects_reserved_component_names(name):
    f = lambda y, p: y - p  # noqa: E731
    with pytest.raises(ValueError, match=name):
        Spec(rows={name: f, "b": f}, combine=lambda g: g["b"])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_loss_must_return_spec(engine):
    @loss.point()
    def g(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        return df

    with pytest.raises(TypeError, match=r"(?s)g.*Spec.*from_function"):
        g(_one_group(engine, [2.0]), ["m1"])


def test_spec_single_component_dict_needs_no_combine():
    spec = Spec(rows={"a": lambda y, p: (y - p).abs()})
    assert spec.combine is None

    @loss.point()
    def _one(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        return spec

    df = _frame("pandas")
    pd.testing.assert_frame_equal(_one(df, MODELS), _abs_error(df, MODELS))


def test_lazy_revision_without_consecutive_cutoffs_is_null():
    df = _cv_frame("polars").filter(pl.col("cutoff") == 0)
    res = _fpc(df.lazy(), MODELS).collect()
    assert res.height == 3 and res.select(MODELS).null_count().sum_horizontal()[0] == 6


def test_lazy_revision_uneven_cutoffs_does_not_warn():
    df = _cv_frame("polars", drop_cutoff=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fpc(df.lazy(), MODELS, zero_division=0.0).collect()


def _with_cols(df, models, id_col, target_col, cutoff_col, time_col):
    assert (cutoff_col, time_col) == ("cutoff", "ds")
    return scored(df, models, id_col, target_col)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("cutoff", [True, False])
def test_from_function_runs_plain_metric_on_cv_data(engine, cutoff):
    df = _frame(engine, cutoff)
    fn = loss.from_function(scored)
    assert fn.__name__ == "scored" and fn.__doc__ == scored.__doc__
    assert loss_meta(fn) == LossMeta()
    _assert_eq(engine, fn(df, MODELS), ufl.mae(df, MODELS))


def test_from_function_options():
    df = _to_pd(_frame("pandas"))
    fn = loss.from_function(
        _with_cols, name="cols", pass_cols=["cutoff_col", "time_col"]
    )
    assert fn.__name__ == "cols"
    pd.testing.assert_frame_equal(
        fn(df, MODELS), ufl.mae(df, MODELS).reset_index(drop=True)
    )
    with pytest.raises(TypeError, match="skipna"):
        fn(df, MODELS, skipna=False)
    with pytest.raises(TypeError, match="zero_division"):
        fn(df, MODELS, zero_division=0.0)
    with pytest.raises(ValueError, match="pass_cols"):
        loss.from_function(scored, pass_cols=["weights"])
    with pytest.raises(ValueError, match="input_kind"):
        loss.from_function(scored, input_kind="bogus")
    restored = pickle.loads(pickle.dumps(fn))
    assert restored.__wrapped__ is _with_cols and loss_meta(restored) == LossMeta()


def test_from_function_passes_train_df():
    df, train = _scale_data()
    seen = {}

    def with_train(df, models, id_col, target_col, train_df):
        seen["train"] = train_df
        return scored(df, models, id_col, target_col)

    fn = loss.from_function(with_train, needs_train=True)
    assert loss_meta(fn) == LossMeta(needs_train=True)
    fn(df, MODELS, train_df=train)
    assert seen["train"] is train


def _with_k(df, models, id_col, target_col, k):
    res = nw.from_native(scored(df, models, id_col, target_col), eager_only=True)
    return res.with_columns(nw.col(*models) * k).to_native()


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_from_function_partial_forwards_params(engine):
    df = _frame(engine)
    res = partial(loss.from_function(_with_k), k=2)(df, MODELS)
    exp = nw.from_native(ufl.mae(df, MODELS)).with_columns(nw.col(*MODELS) * 2)
    _assert_eq(engine, res, exp.to_native())


def test_from_function_name_from_partial():
    fn = loss.from_function(partial(partial(_with_k), k=2))
    assert isinstance(fn, partial) and fn.func.__name__ == "_with_k"
    assert loss_meta(fn) == LossMeta()
    df = _frame("pandas")
    exp = nw.from_native(ufl.mae(df, MODELS)).with_columns(nw.col(*MODELS) * 2)
    _assert_eq("pandas", fn(df, MODELS), exp.to_native())

    class _NoName:
        def __call__(self, df, models, id_col, target_col):
            return scored(df, models, id_col, target_col)

    with pytest.raises(ValueError, match="name="):
        loss.from_function(_NoName())
    assert loss.from_function(_NoName(), name="x").__name__ == "x"


def test_loss_meta_unwraps_partial():
    assert loss_meta(partial(partial(_mase), seasonality=2)) == LossMeta(
        needs_train=True
    )
    assert loss_meta(len) is None


def test_signature_and_doc_preserved():
    @loss.point()
    def _documented(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        """Mean absolute error, for the test."""
        return Spec(rows=lambda y, p: (y - p).abs())

    sig = inspect.signature(_documented)
    assert sig.parameters["skipna"].default is True
    assert sig.return_annotation not in (Spec, "Spec", inspect.Signature.empty)
    assert _documented.__doc__ == "Mean absolute error, for the test."
    assert inspect.signature(_abs_error).parameters["skipna"].default is True
    assert _abs_error.__annotations__["return"] is not Spec
    assert _documented.__annotations__ is not _documented.__wrapped__.__annotations__


def test_typed_loss_return_hint_is_df_type():
    @loss.point()
    def _typed(
        df: pd.DataFrame,
        models: list,
        id_col: str = "unique_id",
        target_col: str = "y",
        *,
        skipna: bool = True,
    ) -> Spec:
        return Spec(rows=lambda y, p: (y - p).abs())

    assert typing.get_type_hints(_typed)["return"] is pd.DataFrame
    assert typing.get_type_hints(_typed.__wrapped__)["return"] is Spec


def test_loss_decorator_is_documented():
    assert loss.__name__ == "loss"
    assert "needs_train" in loss.__doc__


def test_get_group_cols_lives_in_loss_spec():
    import utilsforecast._loss_spec
    import utilsforecast.losses

    assert (
        utilsforecast.losses._get_group_cols is utilsforecast._loss_spec._get_group_cols
    )


def test_docs_examples_run():
    from utilsforecast.data import generate_series
    from utilsforecast.losses import Spec, loss, safe_div, seasonal_naive

    # --- docs/losses.html.md, "Writing a custom loss" (keep identical) ---
    @loss.point()
    def abs_error(
        df,
        models,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        *,
        skipna=True,
    ):
        return Spec(rows=lambda y, pred: (y - pred).abs())

    @loss.point()
    def wape2(
        df,
        models,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        *,
        skipna=True,
        zero_division=None,
    ):
        return Spec(
            rows={
                "err": lambda y, pred: (y - pred).abs(),
                "den": lambda y, pred: y.abs(),
            },
            agg="sum",
            combine=lambda g: safe_div(g["err"], g["den"], zero_division),
        )

    @loss.point(needs_train=True)
    def scaled_error(
        df,
        models,
        seasonality,
        train_df,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        time_col="ds",
        *,
        skipna=True,
        zero_division=None,
    ):
        return Spec(
            rows=lambda y, pred: (y - pred).abs(),
            scale=seasonal_naive(lambda y, naive: (y - naive).abs(), seasonality),
            combine=lambda g: safe_div(g["value"], g.scale, zero_division),
        )

    def max_abs_error(df, models, id_col, target_col):
        df = nw.from_native(df)
        errors = [(nw.col(target_col) - nw.col(m)).abs().alias(m) for m in models]
        return (
            df.with_columns(errors)
            .group_by(id_col)
            .agg(nw.col(*models).max())
            .to_native()
        )

    max_error = loss.from_function(max_abs_error)
    # --- end of docs examples ---

    df = generate_series(3, min_length=30, max_length=30, n_models=2)
    models = ["model0", "model1"]
    for res in (
        abs_error(df, models),
        wape2(df, models),
        scaled_error(df, models, seasonality=7, train_df=df),
        max_error(df, models),
    ):
        assert list(res.columns) == ["unique_id", "model0", "model1"]


@pytest.mark.parametrize(
    "kind, meta",
    [
        ("point", LossMeta("point")),
        ("quantile", LossMeta("quantile")),
        ("quantiles", LossMeta("quantiles")),
        ("interval", LossMeta("interval")),
        ("volatility", LossMeta("point", revision=True)),
    ],
)
def test_named_kinds_set_meta(kind, meta):
    def f(df, models, id_col, target_col, time_col, level, *, skipna=True):
        return Spec(rows=lambda y, p: y)

    assert loss_meta(getattr(loss, kind)()(f)) == meta


def test_train_scale_without_needs_train_raises():
    @loss.point()
    def bad(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        return Spec(
            rows=lambda y, p: (y - p).abs(),
            scale=in_sample_mean(),
            combine=lambda g: g["value"] / g.scale,
        )

    df, _ = _scale_data(cutoff=False)
    with pytest.raises(TypeError, match="needs_train=True"):
        bad(df, MODELS)
