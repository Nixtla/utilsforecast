"""Deterministic frames and record helpers for the output snapshot tests."""

import datetime as dt
import inspect
import math
from functools import partial

import numpy as np
import pandas as pd
import polars as pl

import utilsforecast.losses as L
from utilsforecast.evaluation import evaluate

MODELS = ["m1", "m2"]
LEVELS = [80, 95]
H, STEP, N_CUT = 4, 2, 3
SEAS, BASELINE, Q, QS, LEVEL, POWER, A = 2, "m2", 0.1, [0.1, 0.5, 0.9], 80, 1.5, 1.0
AGG_FNS = [None, "mean", "weighted_mean"]


def _base():
    rng = np.random.default_rng(0)
    end = pd.Timestamp("2024-03-01")
    full = []
    for uid, n in {"s1": 20, "s2": 25, "s3": 30}.items():
        ds = pd.date_range(end=end, periods=n, freq="D")
        y = 10 + np.arange(n) % 3 + rng.uniform(0, 2, n)
        full.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": y}))
    full = pd.concat(full, ignore_index=True)
    last = end - pd.Timedelta(days=H)
    cutoffs = [last - pd.Timedelta(days=STEP * k) for k in reversed(range(N_CUT))]
    cv = []
    for c in cutoffs:
        w = full[(full.ds > c) & (full.ds <= c + pd.Timedelta(days=H))].copy()
        w["cutoff"] = c
        cv.append(w)
    cv = pd.concat(cv, ignore_index=True)
    cv["m1"] = cv["y"] + rng.normal(0, 0.5, len(cv))
    cv["m2"] = cv["y"] * 1.1
    for m in MODELS:
        for lv, w in ((80, 1.0), (95, 2.0)):
            cv[f"{m}-lo-{lv}"] = cv[m] - w
            cv[f"{m}-hi-{lv}"] = cv[m] + w
    return full, cv, cutoffs


def _pandas_cases():
    full, cv, cutoffs = _base()
    nocut = cv[cv.cutoff == cutoffs[-1]].drop(columns="cutoff").reset_index(drop=True)
    train_nocut = full[full.ds <= cutoffs[-1]].reset_index(drop=True)
    miss = cv.copy()
    miss.loc[1, "y"] = np.nan  # NaN target
    miss.loc[5, "m1"] = np.nan  # NaN prediction
    miss.loc[8, "y"] = 0.0  # zero target
    miss.loc[12, ["y", "m1", "m2"]] = 0.0  # zero target and zero predictions
    return {
        "complete_cutoff": (cv, full),
        "complete_nocutoff": (nocut, train_nocut),
        "missing_cutoff": (miss, full),
    }


def snapshot_cases(engine):
    cases = _pandas_cases()
    if engine == "polars":
        cases = {
            k: (
                pl.from_pandas(df, nan_to_null=False),
                pl.from_pandas(tr, nan_to_null=False),
            )
            for k, (df, tr) in cases.items()
        }
    return cases


def _qmap():
    return {m: [f"{m}-lo-80", m, f"{m}-hi-80"] for m in MODELS}


_q = {m: f"{m}-lo-80" for m in MODELS}
# name -> f(df, train_df); direct call with the params the plan fixes
METRIC_CALLS = {
    "mae": lambda df, _tr: L.mae(df, MODELS),
    "mse": lambda df, _tr: L.mse(df, MODELS),
    "rmse": lambda df, _tr: L.rmse(df, MODELS),
    "bias": lambda df, _tr: L.bias(df, MODELS),
    "cfe": lambda df, _tr: L.cfe(df, MODELS),
    "pis": lambda df, _tr: L.pis(df, MODELS),
    "spis": lambda df, tr: L.spis(df, MODELS, train_df=tr),
    "mape": lambda df, _tr: L.mape(df, MODELS),
    "wape": lambda df, _tr: L.wape(df, MODELS),
    "smape": lambda df, _tr: L.smape(df, MODELS),
    "mase": lambda df, tr: L.mase(df, MODELS, seasonality=SEAS, train_df=tr),
    "rmae": lambda df, _tr: L.rmae(df, MODELS, baseline=BASELINE),
    "nd": lambda df, _tr: L.nd(df, MODELS),
    "msse": lambda df, tr: L.msse(df, MODELS, seasonality=SEAS, train_df=tr),
    "rmsse": lambda df, tr: L.rmsse(df, MODELS, seasonality=SEAS, train_df=tr),
    "quantile_loss": lambda df, _tr: L.quantile_loss(df, _q, q=Q),
    "scaled_quantile_loss": lambda df, tr: L.scaled_quantile_loss(
        df, _q, seasonality=SEAS, train_df=tr, q=Q
    ),
    "mqloss": lambda df, _tr: L.mqloss(df, _qmap(), quantiles=np.array(QS)),
    "scaled_mqloss": lambda df, tr: L.scaled_mqloss(
        df, _qmap(), quantiles=np.array(QS), seasonality=SEAS, train_df=tr
    ),
    "coverage": lambda df, _tr: L.coverage(df, MODELS, level=LEVEL),
    "winkler_score": lambda df, _tr: L.winkler_score(df, MODELS, level=LEVEL),
    "calibration": lambda df, _tr: L.calibration(df, _q),
    "scaled_crps": lambda df, _tr: L.scaled_crps(df, _qmap(), quantiles=np.array(QS)),
    "tweedie_deviance": lambda df, _tr: L.tweedie_deviance(df, MODELS, power=POWER),
    "linex": lambda df, _tr: L.linex(df, MODELS, a=A),
    "excess_volatility": lambda df, _tr: L.excess_volatility(
        df, _qmap(), quantiles=np.array(QS)
    ),
    "forecast_percentage_change": lambda df, _tr: L.forecast_percentage_change(
        df, MODELS
    ),
}
LOSS_NAMES = [n for n in L.__all__ if n != "Loss"]  # Loss is the base class
assert set(METRIC_CALLS) == set(LOSS_NAMES), set(METRIC_CALLS) ^ set(LOSS_NAMES)

# callables for evaluate(): same params bound with partial
EVAL_METRICS = {n: getattr(L, n) for n in LOSS_NAMES}
EVAL_METRICS["mase"] = partial(L.mase, seasonality=SEAS)
EVAL_METRICS["msse"] = partial(L.msse, seasonality=SEAS)
EVAL_METRICS["rmsse"] = partial(L.rmsse, seasonality=SEAS)
EVAL_METRICS["scaled_quantile_loss"] = partial(L.scaled_quantile_loss, seasonality=SEAS)
EVAL_METRICS["scaled_mqloss"] = partial(L.scaled_mqloss, seasonality=SEAS)
EVAL_METRICS["rmae"] = partial(L.rmae, baseline=BASELINE)
EVAL_METRICS["tweedie_deviance"] = partial(L.tweedie_deviance, power=POWER)
EVAL_METRICS["linex"] = partial(L.linex, a=A)


def _enc(v):
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return round(v, 10)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (dt.datetime, dt.date, pd.Timestamp)):
        return v.isoformat()
    return str(v)


# polars row order varies run to run for these (unordered group_by): sort by keys
UNORDERED_POLARS = {"mqloss"}


def describe(out, sort=False):
    """Snapshot record of a result frame; row order is preserved unless `sort`."""
    is_pl = isinstance(out, pl.DataFrame)
    if is_pl and sort:
        keys = [c for c in ("unique_id", "cutoff") if c in out.columns]
        out = out.sort(keys, maintain_order=True)
    cols = list(out.columns)
    data = out.to_dict(as_series=False) if is_pl else out.to_dict("list")
    rec = {
        "columns": cols,
        "rows": [[_enc(data[c][i]) for c in cols] for i in range(len(out))],
    }
    if not is_pl:
        rec["index"] = [_enc(i) for i in out.index]
    return rec


def _safe(fn, sort=False):
    try:
        return describe(fn(), sort)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def metric_record(name, df, train):
    return _safe(lambda: METRIC_CALLS[name](df, train), name in UNORDERED_POLARS)


def names_record(df, train, agg_fn):
    def run():
        kw = {"weights": "auto"} if agg_fn == "weighted_mean" else {}
        # metrics that raise on this frame (see the snapshot) are left out
        ms = [
            f
            for n, f in EVAL_METRICS.items()
            if "error" not in metric_record(n, df, train)
        ]
        out = evaluate(
            df,
            ms,
            train_df=train,
            level=LEVELS,
            agg_fn=agg_fn,
            **kw,
        )
        col = out["metric"]
        return {
            "metric": [
                str(x) for x in (col.to_list() if hasattr(col, "to_list") else col)
            ]
        }

    try:
        return run()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def signatures():
    out = {}
    for n in LOSS_NAMES:
        ps = inspect.signature(getattr(L, n)).parameters.values()
        out[n] = [
            [p.name, None if p.default is p.empty else repr(p.default)]
            for p in ps
            if p.kind is p.POSITIONAL_OR_KEYWORD
        ]
    return out
