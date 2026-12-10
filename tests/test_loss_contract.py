"""Contract every public loss in `utilsforecast.losses.__all__` must meet."""

import inspect
import warnings

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

import utilsforecast.losses as ufl

NAMES = [n for n in ufl.__all__ if ufl.loss_meta(getattr(ufl, n)) is not None]
RATIO_NAMES = (
    "masc rmssc "
    "spis mape wape smape mase rmae nd msse rmsse scaled_quantile_loss scaled_mqloss "
    "scaled_crps forecast_percentage_change"
).split()

# positional parameters of each loss on `main`, before the migration to `@loss`,
# after `df, models`, in order. Every parameter has the same default everywhere.
DEFAULTS = {"id_col": "unique_id", "target_col": "y", "cutoff_col": "cutoff",
            "time_col": "ds", "q": 0.5, "power": 1.5, "a": 1.0}  # fmt: skip
_T = ("id_col", "target_col", "cutoff_col")
_S = ("seasonality", "train_df")
_ITC = ("id_col", "time_col", "target_col", "cutoff_col")
MAIN_SIGNATURES = {
    **dict.fromkeys(["mae", "mse", "rmse", "bias", "cfe", "pis", "mape", "wape", "smape", "nd", "calibration"], _T),
    "spis": ("train_df", *_T, "time_col"),
    **dict.fromkeys(["mase", "msse", "rmsse"], (*_S, *_T, "time_col")),
    **dict.fromkeys(["masc", "rmssc"], (*_S, *_T, "time_col")),
    "rmae": ("baseline", *_T),
    "quantile_loss": ("q", *_T),
    "scaled_quantile_loss": (*_S, "q", *_T, "time_col"),
    **dict.fromkeys(["mqloss", "scaled_crps"], ("quantiles", *_T)),
    "scaled_mqloss": ("quantiles", *_S, *_T, "time_col"),
    **dict.fromkeys(["coverage", "winkler_score"], ("level", *_T)),
    "tweedie_deviance": ("power", *_T),
    "linex": (*_T, "a"),
    "excess_volatility": ("quantiles", *_ITC),
    "forecast_percentage_change": _ITC,
}  # fmt: skip


def _missing_cutoff(engine):
    """3 series of lengths 20/25/30, 3 cutoffs, h=4, step=2, with NaN y, a NaN
    prediction (null on polars), y=0, a 0/0 row and a constant (zero-scale) serie."""
    rng = np.random.default_rng(0)
    train, cv = [], []
    for uid, n in zip("abc", [20, 25, 30]):
        y = 10 + rng.random(n) if uid != "c" else np.full(n, 5.0)
        train.append(pd.DataFrame({"unique_id": uid, "ds": np.arange(n), "y": y}))
        for c in (n - 8, n - 6, n - 4):
            ds = np.arange(c + 1, c + 5)
            y = 10 + rng.random(4)
            cv.append(pd.DataFrame({"unique_id": uid, "ds": ds, "cutoff": c, "y": y}))
    train = pd.concat(train, ignore_index=True)
    df = pd.concat(cv, ignore_index=True)
    for m in ("m1", "m2"):
        df[m] = df["y"] + rng.normal(size=len(df))
    df.loc[1, "y"] = np.nan
    df.loc[5, "m1"] = np.nan
    df.loc[14, "y"] = 0.0
    df.loc[[20, 21], ["y", "m1", "m2"]] = 0.0
    for m in ("m1", "m2"):
        df[f"{m}-lo-80"], df[f"{m}-hi-80"] = df[m] - 1, df[m] + 1
    if engine == "polars":
        df = pl.from_pandas(df, nan_to_null=False)
        df, train = df.with_columns(pl.col("m1").fill_nan(None)), pl.from_pandas(train)
    return df, train


def _call(name, df, train, **kwargs):
    loss = getattr(ufl, name)
    params = inspect.signature(loss).parameters
    kind = ufl.loss_meta(loss).input_kind
    models = ["m1", "m2"]
    if kind == "quantile":
        models = {m: f"{m}-lo-80" for m in models}
    elif kind == "quantiles":
        models = {m: [f"{m}-lo-80", m, f"{m}-hi-80"] for m in models}
    if train is None and "train_df" in params:  # a loss that ignores y still scales
        engine = "polars" if isinstance(df, pl.DataFrame) else "pandas"
        train = _missing_cutoff(engine)[1]
    extra = {"train_df": train, "seasonality": 2, "baseline": "m2", "q": 0.1}
    extra.update(quantiles=np.array([0.1, 0.5, 0.9]), level=80)
    kwargs.update({k: v for k, v in extra.items() if k in params})
    if "baseline" in params:
        models = ["m1"]
    if name == "tweedie_deviance":
        # predictions must be strictly positive: drop the 0/0 rows
        df = nw.from_native(df).filter(nw.col("m2") != 0).to_native()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return nw.from_native(loss(df, models, **kwargs))


@pytest.mark.parametrize("name", NAMES)
def test_declaration_and_main_signature(name):
    loss = getattr(ufl, name)
    assert loss.__name__ == name
    # the old functions were all wrapped by _base_docstring
    assert "Args:" in loss.__doc__ and "Returns:" in loss.__doc__
    params = inspect.signature(loss).parameters.values()
    positional = [p for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
    assert [p.name for p in positional] == ["df", "models", *MAIN_SIGNATURES[name]]
    for p in positional:
        assert repr(p.default) == repr(DEFAULTS.get(p.name, p.empty))
    toggles = {n: p.kind for n, p in inspect.signature(loss).parameters.items()}
    assert toggles["skipna"] is inspect.Parameter.KEYWORD_ONLY
    if name in RATIO_NAMES:
        assert toggles["zero_division"] is inspect.Parameter.KEYWORD_ONLY
    else:
        assert "zero_division" not in toggles


@pytest.mark.parametrize("name", NAMES)
def test_engines_sorting_and_skipna(name):
    res = {e: _call(name, *_missing_cutoff(e)) for e in ("pandas", "polars")}
    for out in res.values():
        keys = out.select("cutoff", "unique_id")
        assert keys.rows() == keys.sort("cutoff", "unique_id").rows()
    pd_res = res["pandas"].to_native()
    assert pd_res.index.equals(pd.RangeIndex(len(pd_res)))
    pd.testing.assert_frame_equal(pd_res, res["polars"].to_pandas(), check_dtype=False)
    strict = _call(name, *_missing_cutoff("pandas"), skipna=False).to_native()
    models = [c for c in pd_res.columns if c not in ("unique_id", "cutoff")]
    assert strict[models].isna().sum().sum() > pd_res[models].isna().sum().sum()
    if not ufl.loss_meta(getattr(ufl, name)).uses_target:
        for engine, out in res.items():
            df = nw.from_native(_missing_cutoff(engine)[0]).drop("y").to_native()
            assert _call(name, df, None).to_pandas().equals(out.to_pandas())


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", RATIO_NAMES)
def test_zero_division_on_all_zero_frame(engine, name):
    df, train = _missing_cutoff("pandas")
    df[[c for c in df.columns if c not in ("unique_id", "ds", "cutoff")]] = 0.0
    train["y"] = 0.0
    if engine == "polars":
        df, train = pl.from_pandas(df), pl.from_pandas(train)
    default = _call(name, df, train).to_pandas()
    filled = _call(name, df, train, zero_division=7.0).to_pandas()
    values = [c for c in filled.columns if c not in ("unique_id", "cutoff")]
    if ufl.loss_meta(getattr(ufl, name)).revision:
        # the first cutoff of each serie has no revision to pair with
        cutoff = filled["cutoff"]
        first = cutoff == cutoff.groupby(filled["unique_id"]).transform("min")
        assert filled.loc[first, values].isna().all().all()
        default, filled = default[~first], filled[~first]
    # 0/0 is 0 by default where a zero denominator means a perfect match
    zero = inspect.signature(getattr(ufl, name)).parameters["zero_division"].default
    if zero is None:
        assert default[values].isna().all().all()
    else:
        assert (default[values] == zero).all().all()
    assert (filled[values] == 7.0).all().all()
