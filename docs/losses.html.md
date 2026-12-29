---
title: Losses
description: Loss functions for model evaluation.
---


The most important train signal is the forecast error, which is the
difference between the observed value $y_{\tau}$ and the prediction
$\hat{y}_{\tau}$, at time $y_{\tau}$:

```math
e_{\tau} = y_{\tau}-\hat{y}_{\tau} \qquad \qquad \tau \in \{t+1,\dots,t+H \}

```

The train loss summarizes the forecast errors in different evaluation
metrics.


## 1. Scale-dependent Errors

### Mean Absolute Error

![](./imgs/losses/mae_loss.png)

::: utilsforecast.losses.mae
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Mean Squared Error

![](./imgs/losses/mse_loss.png)

::: utilsforecast.losses.mse
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Root Mean Squared Error

![](./imgs/losses/rmse_loss.png)
::: utilsforecast.losses.rmse
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Bias

::: utilsforecast.losses.bias
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Cumulative Forecast Error

::: utilsforecast.losses.cfe
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Absolute Periods In Stock

::: utilsforecast.losses.pis
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Linex

::: utilsforecast.losses.linex
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 2. Percentage Errors

### Mean Absolute Percentage Error

![](./imgs/losses/mape_loss.png)
::: utilsforecast.losses.mape
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Symmetric Mean Absolute Percentage Error

::: utilsforecast.losses.smape
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 3. Scale-independent Errors

### Mean Absolute Scaled Error

![](./imgs/losses/mase_loss.png)

::: utilsforecast.losses.mase
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Relative Mean Absolute Error

![](./imgs/losses/rmae_loss.png)

::: utilsforecast.losses.rmae
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Normalized Deviation

::: utilsforecast.losses.nd
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Weighted Absolute Percentage Error

WAPE (also known as wMAPE or the MAD/Mean ratio) is mathematically identical
to the Normalized Deviation (ND) above; it is exposed under this more common
name for convenience.

::: utilsforecast.losses.wape
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Mean Squared Scaled Error

::: utilsforecast.losses.msse
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: true

### Root Mean Squared Scaled Error

::: utilsforecast.losses.rmsse
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: true

### Scaled Absolute Periods In Stock

::: utilsforecast.losses.spis
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 4. Probabilistic Errors

### Quantile Loss

![](./imgs/losses/q_loss.png)

::: utilsforecast.losses.quantile_loss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Scaled Quantile Loss

::: utilsforecast.losses.scaled_quantile_loss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: tr
      
### Multi-Quantile Loss

![](./imgs/losses/mq_loss.png)

::: utilsforecast.losses.mqloss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Scaled Multi-Quantile Loss

::: utilsforecast.losses.scaled_mqloss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Coverage

::: utilsforecast.losses.coverage
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Winkler Score

::: utilsforecast.losses.winkler_score
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Calibration

::: utilsforecast.losses.calibration
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### CRPS

::: utilsforecast.losses.scaled_crps
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Tweedie Deviance

::: utilsforecast.losses.tweedie_deviance
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

Metrics that compare forecasts across cutoffs (sFPC, sMAPC, sQPC, sMQPC, sEV,
MASC and RMSSC) are in [Forecast Stability](./forecast_stability.html).

## 5. Writing a custom loss

A loss is a function that returns a `Spec`, decorated with its kind: `@loss.point`,
`@loss.quantile`, `@loss.quantiles` or `@loss.interval`
(parentheses are optional: `@loss.point` is `@loss.point()`). The
function body only says *what* to compute (per-row values, how to aggregate
them, an optional scale); the engine does the grouping by `(cutoff, id)`. The
body returns a `Spec`, but the decorated loss returns a DataFrame with one
row per `(cutoff, id)` and one column per model, of the same type as `df`.

The engine handles the following the same way on every backend:

- **Missing values.** NaN counts as null. A row is used for a model only if
  the target, the predictions and every component are present and finite, so
  all components aggregate over the same rows. With `skipna=False` a group with
  a missing value gives null; a group without valid rows gives null.
- **Integer inputs** are cast to float.
- **Output order.** Rows are sorted by `(cutoff, id)` with a fresh index.
- **Zero division.** `safe_div(num, den, zero_division)` gives null when
  `den` is zero, or `zero_division` when you set it. Non-finite results give null.
- **Lazy input.** Eager input returns an eager frame. A polars
  `LazyFrame` returns a lazy frame and is never collected. A series missing
  from `train_df` gets a null `seasonal_naive` / `in_sample_mean` scale.
  `train_df` can be lazy too, and `df` and `train_df` should come from the same backend. Other
  lazy backends (e.g. dask) are not supported.

The parameter names are checked when the function is decorated. Every loss
takes `df`, `models`, `id_col`, `target_col` and a keyword-only `skipna`
(`cutoff_col` is optional); `zero_division`, if present, must be keyword-only
too. Add `time_col` and `train_df` for `needs_train=True`, and `level` for
`@loss.interval`. `q` and `quantiles`
are not checked; if a quantiles loss has a `quantiles` parameter, its length
is checked against the model columns.
Plain functions without `@loss` still work in
`evaluate`: their kind is read from the signature.

### Point loss

```python
import narwhals.stable.v2 as nw

from utilsforecast.losses import Spec, loss, safe_div, seasonal_naive
```

```python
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
```

### Ratio of sums with `combine` and `safe_div`

```python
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
```

### Scaled loss with `seasonal_naive`

```python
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
```

### Reference

#### loss

```python
@loss(*, input_kind="point", needs_train=False)
```

Turns a function returning a `Spec` into a loss with the same signature. The
decorated loss returns a DataFrame of the same type as `df`, one row per
`(cutoff, id)` and one column per model.

**Parameters:**

Name | Type | Description | Default
---- | ---- | ----------- | -------
`input_kind` | `str` | What each model's predictions are: `"point"` (one column per model), `"quantile"` (`models` maps a name to one column), `"quantiles"` (`models` maps a name to a list of columns) or `"interval"` (`{model}-lo-{level}` / `{model}-hi-{level}` columns). | `"point"`
`needs_train` | `bool` | The loss reads `train_df` (and `time_col`), e.g. for a `seasonal_naive` scale. | `False`

#### loss.point, loss.quantile, loss.quantiles, loss.interval

```python
@loss.point(*, needs_train=False)
```

`@loss(...)` with the input kind fixed.

::: utilsforecast.losses.Spec
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.losses.safe_div
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.losses.ScaleContext
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.losses.seasonal_naive
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.losses.in_sample_mean
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.losses.loss_meta
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true

::: utilsforecast.losses.LossMeta
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false
