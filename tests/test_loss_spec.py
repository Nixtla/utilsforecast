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
def _relx(
    df,
    models,
    id_col="unique_id",
    target_col="y",
    cutoff_col="cutoff",
    baseline="m1",
    *,
    skipna=True,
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


@pytest.mark.parametrize(
    "kind", ["point", "quantile", "quantiles", "interval", "volatility"]
)
def test_bare_decorator(kind):
    def define(
        df,
        models,
        id_col="unique_id",
        target_col="y",
        time_col="ds",
        level=80,
        *,
        skipna=True,
    ):
        return Spec(rows=lambda y, p: y)

    bare, called = getattr(loss, kind)(define), getattr(loss, kind)()(define)
    assert loss_meta(bare) == loss_meta(called)
    assert inspect.signature(bare) == inspect.signature(called)
    df = _one_group("pandas", [2.0, 3.0])
    pd.testing.assert_frame_equal(
        _abs_error(df, ["m1"]), loss.point(_abs_error.__wrapped__)(df, ["m1"])
    )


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


def test_missing_train_series_is_null():
    df, train = _scale_data()
    train = train[train["unique_id"] != "b"]
    res = _mase(df, MODELS, 2, train)
    assert res.loc[res["unique_id"] == "b", MODELS].isna().all().all()
    assert res.loc[res["unique_id"] != "b", MODELS].notna().all().all()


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


@pytest.mark.parametrize("fn", [_fpc, ufl.forecast_percentage_change])
def test_uneven_cutoff_warning_points_at_caller(fn):
    df = _cv_frame("polars", drop_cutoff=2)
    with pytest.warns(UserWarning, match="not evenly spaced") as record:
        fn(df, MODELS)
    assert record[0].filename == __file__


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_revision_without_target_column(engine):
    # uses_target=False: the target column is not read, so it can be absent
    df = _cv_frame(engine)
    no_target = nw.from_native(df).drop("y").to_native()
    _assert_eq(engine, _fpc(no_target, MODELS), _fpc(df, MODELS))


def test_revision_requires_cutoff():
    df = _frame("pandas", cutoff=False)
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


def test_skipna_must_be_bool():
    with pytest.raises(TypeError, match="skipna"):
        _abs_error(_one_group("pandas", [2.0]), ["m1"], skipna=None)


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


_BASE = ("df", "models", "id_col", "target_col")
_ALL = ", ".join(_BASE)


def _decorate(params, **kwargs):
    src = f"@loss(**kw)\ndef f({params}, *, skipna=True):\n    return Spec(rows=lambda y, p: y)"
    exec(src, {"loss": loss, "Spec": Spec, "kw": kwargs})


def _bad_df_param():
    @loss.point()
    def f(data, models, id_col="unique_id", target_col="y", *, skipna=True):
        return Spec(rows=lambda y, p: y - p)


_f = lambda y, p: y - p  # noqa: E731
_without = lambda m: ", ".join(p for p in _BASE if p != m)  # noqa: E731

_INVALID = [
    (_bad_df_param, TypeError, "f.*df"),
    *[
        (lambda m=m: _decorate(_without(m)), TypeError, f"f.*{m}")
        for m in ["models", "id_col", "target_col"]
    ],
    (lambda: _decorate(_ALL, input_kind="interval"), TypeError, "f.*level"),
    (
        lambda: _decorate(f"{_ALL}, time_col", needs_train=True),
        TypeError,
        "f.*train_df",
    ),
    (
        lambda: _decorate(f"{_ALL}, train_df", needs_train=True),
        TypeError,
        "f.*time_col",
    ),
    (lambda: _decorate(_ALL, revision=True), TypeError, "f.*time_col"),
    (lambda: loss(input_kind="bogus"), ValueError, "input_kind"),
    (lambda: Spec(rows=_f, agg="median"), ValueError, "agg"),
    (lambda: Spec(rows=_f, mask="components"), ValueError, "mask"),
    (lambda: Spec(rows={}), ValueError, "rows"),
    (lambda: Spec(rows={"a": _f, "b": _f}), ValueError, "combine"),
    *[
        (
            lambda n=n: Spec(rows={n: _f, "b": _f}, combine=lambda g: g["b"]),
            ValueError,
            n,
        )
        for n in ["_n", "_ok", "_complete"]
    ],
]


@pytest.mark.parametrize("build, exc, match", _INVALID)
def test_invalid_construction_raises(build, exc, match):
    with pytest.raises(exc, match=match):
        build()


def test_valid_decorations_accepted():
    _decorate(f"{_ALL}, level", input_kind="interval")
    _decorate(_ALL, input_kind="quantile")
    _decorate(_ALL, input_kind="quantiles")
    _decorate(f"{_ALL}, train_df, time_col", needs_train=True)
    _decorate(f"{_ALL}, time_col", revision=True)


def test_loss_must_return_spec():
    @loss.point()
    def g(df, models, id_col="unique_id", target_col="y", *, skipna=True):
        return df

    with pytest.raises(TypeError, match=r"(?s)g.*Spec"):
        g(_one_group("pandas", [2.0]), ["m1"])


def test_body_receives_var_args_unnested():
    seen = {}

    @loss.point()
    def g(df, models, /, id_col="unique_id", target_col="y", *rest, skipna=True, **kw):
        seen.update(rest=rest, kw=kw)
        return Spec(rows=lambda y, p: (y - p).abs())

    g(_frame("pandas"), MODELS, "unique_id", "y", 5, extra=1)
    assert seen == {"rest": (5,), "kw": {"extra": 1}}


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

    # --- end of docs examples ---

    df = generate_series(3, min_length=30, max_length=30, n_models=2)
    models = ["model0", "model1"]
    for res in (
        abs_error(df, models),
        wape2(df, models),
        scaled_error(df, models, seasonality=7, train_df=df),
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


@loss.point()
def _pred_only(df, models, id_col="unique_id", target_col="y", *, skipna=True):
    return Spec(rows=lambda y, p: p.abs())


@loss.interval()
def _cov(df, models, level, id_col="unique_id", target_col="y", *, skipna=True):
    return Spec(rows=lambda y, p: (y >= p[0]) & (y <= p[1]))


@loss.point()
def _raw_div(df, models, id_col="unique_id", target_col="y", *, skipna=True):
    return Spec(
        rows={"e": lambda y, p: (y - p).abs(), "d": lambda y, p: y * 0},
        agg="sum",
        combine=lambda g: g["e"] / g["d"],
    )


@loss.quantiles()
def _per_q(df, models, id_col="unique_id", target_col="y", *, skipna=True):
    return Spec(
        rows={"q0": lambda y, p: (y - p[0]).abs(), "q1": lambda y, p: (y - p[1]).abs()},
        mask="component",
        combine=lambda g: g["q0"] + g["q1"],
    )


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_sum_agg_sums(engine):
    df = _one_group(engine, [2.0, 3.0], y=[1.0, 1.0])
    assert _to_pd(_sum_abs_error(df, ["m1"]))["m1"].iloc[0] == 3.0


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_missing_target_drops_row_even_if_unread(engine):
    df = _one_group(engine, [5.0, 2.0], y=[np.nan, 1.0])
    assert _to_pd(_pred_only(df, ["m1"]))["m1"].iloc[0] == 2.0


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_interval_nan_bound_is_skipped(engine):
    (df,) = _engine(
        engine,
        pd.DataFrame(
            {
                "unique_id": ["a", "a"],
                "y": [1.0, 1.0],
                "m1-lo-80": [np.nan, 0.0],
                "m1-hi-80": [2.0, 2.0],
            }
        ),
    )
    assert _to_pd(_cov(df, ["m1"], level=80))["m1"].iloc[0] == 1.0


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_non_finite_combine_is_null(engine):
    df = _one_group(engine, [2.0], y=[1.0])
    assert pd.isna(_to_pd(_raw_div(df, ["m1"]))["m1"].iloc[0])


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_component_mask_keeps_other_quantile(engine):
    (df,) = _engine(
        engine,
        pd.DataFrame(
            {
                "unique_id": ["a", "a"],
                "y": [1.0, 1.0],
                "a": [0.0, np.nan],
                "b": [3.0, 5.0],
            }
        ),
    )
    res = _to_pd(_per_q(df, {"m": ["a", "b"]}))
    assert res["m"].iloc[0] == pytest.approx(1.0 + 3.0)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_empty_train_window_keeps_null_row(engine):
    df = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "cutoff": [-1, 5],
            "ds": [0, 6],
            "y": [1.0, 1.0],
            "m1": [2.0, 2.0],
        }
    )
    train = pd.DataFrame({"unique_id": ["a"] * 6, "ds": range(6), "y": [2.0] * 6})
    df, train = _engine(engine, df, train)
    res = _to_pd(_mae_over_mean(df, ["m1"], train))
    assert res["cutoff"].tolist() == [-1, 5] and pd.isna(res["m1"].iloc[0])


_GRID_MODELS = {
    "point": ["m1", "m2"],
    "quantile": {"m1": "m1-lo-80", "m2": "m2-lo-80"},
    "quantiles": {"m1": ["m1-lo-80", "m1-hi-80"], "m2": ["m2-lo-80", "m2-hi-80"]},
    "interval": ["m1", "m2"],
}


def _grid_loss(kind, revision, uses_target, mask, agg):
    def flat(p):
        return [p] if isinstance(p, nw.Expr) else [e for q in p for e in flat(q)]

    def diff(i):
        return lambda y, p: (flat(p)[i] - (y if uses_target else 0)).abs()

    @loss(input_kind=kind, revision=revision, uses_target=uses_target)
    def grid(
        df,
        models,
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        cutoff_col="cutoff",
        level=80,
        *,
        skipna=True,
    ):
        rows = {"first": diff(0), "last": diff(-1)}
        return Spec(rows=rows, agg=agg, mask=mask, combine=lambda g: g["last"])

    return grid


def _grid_frame():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        [
            {"unique_id": u, "cutoff": c, "ds": c + h}
            for u in ["a", "b"]
            for c in range(3)
            for h in range(1, 4)
        ]
    )
    df["y"] = rng.uniform(1, 10, len(df))
    for col in ["m1", "m1-lo-80", "m1-hi-80", "m2", "m2-lo-80", "m2-hi-80"]:
        df[col] = df["y"] + rng.normal(0, 1, len(df))
    return df


@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("skipna", [True, False])
@pytest.mark.parametrize("mask", ["row", "component"])
@pytest.mark.parametrize("uses_target", [True, False])
@pytest.mark.parametrize("revision", [False, True])
@pytest.mark.parametrize("kind", ["point", "quantile", "quantiles", "interval"])
def test_decorator_flag_grid(kind, revision, uses_target, mask, skipna, agg):
    fn = _grid_loss(kind, revision, uses_target, mask, agg)
    models = _GRID_MODELS[kind]
    clean = _grid_frame()
    # the first prediction input of m1 (a forecast with a revision, if any)
    dirty = clean.copy()
    at = (dirty["unique_id"] == "a") & (dirty["cutoff"] == 0) & (dirty["ds"] == 2)
    dirty.loc[at, ["m1", "m1-lo-80"]] = np.nan
    res = {}
    for engine in ["pandas", "polars"]:
        dfs = _engine(engine, clean, dirty)
        res[engine] = [_to_pd(fn(df, models, skipna=skipna)) for df in dfs]
    out, out_null = res["pandas"]
    pd.testing.assert_frame_equal(res["polars"][1], out_null)

    no_revision = (out["cutoff"] == 0).to_numpy() & revision  # null by design
    vals = out[["m1", "m2"]].to_numpy(float)
    assert (np.isnan(vals) == no_revision[:, None]).all()
    assert np.isfinite(vals[~no_revision]).all()

    # the pair holding the null is reported at the revision's cutoff
    hit = (out["unique_id"] == "a") & (out["cutoff"] == int(revision))
    assert (out_null["m1"].isna() == (no_revision | (hit & (not skipna)))).all()
    assert (out_null["m2"].isna() == no_revision).all()

    n_inputs = (1 if kind in ("point", "quantile") else 2) * (1 + revision)
    if mask == "component" and skipna and n_inputs > 1:
        # only "first" read the null: "last" keeps every row
        np.testing.assert_array_equal(out_null["m1"], out["m1"])
