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

```math
\mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|
```

![](./imgs/losses/mae_loss.png)

::: utilsforecast.losses.mae
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Mean Squared Error

```math
\mathrm{MSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} (y_{\tau} - \hat{y}_{\tau})^{2}
```

![](./imgs/losses/mse_loss.png)

::: utilsforecast.losses.mse
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Root Mean Squared Error

```math
\mathrm{RMSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sqrt{\frac{1}{H} \sum^{t+H}_{\tau=t+1} (y_{\tau} - \hat{y}_{\tau})^{2}}
```

![](./imgs/losses/rmse_loss.png)
::: utilsforecast.losses.rmse
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Bias

```math
\mathrm{Bias}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} (\hat{y}_{\tau} - \mathbf{y}_{\tau})
```

::: utilsforecast.losses.bias
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Cumulative Forecast Error

```math
\mathrm{CFE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sum^{t+H}_{\tau=t+1} (\hat{y}_{\tau} - \mathbf{y}_{\tau})
```

::: utilsforecast.losses.cfe
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Absolute Periods In Stock

```math
\mathrm{PIS}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|
```

::: utilsforecast.losses.pis
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Linex

```math
\mathrm{Linex}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} (e^{a(y_{\tau} - \hat{y}_{\tau})} - a(y_{\tau} - \hat{y}_{\tau}) - 1)
```

where must be $a\neq0$.

::: utilsforecast.losses.linex
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 2. Percentage Errors

### Mean Absolute Percentage Error

```math
\mathrm{MAPE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{|y_{\tau}|}
```


![](./imgs/losses/mape_loss.png)
::: utilsforecast.losses.mape
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Symmetric Mean Absolute Percentage Error

```math
\mathrm{SMAPE}_{2}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{|y_{\tau}|+|\hat{y}_{\tau}|}
```

::: utilsforecast.losses.smape
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 3. Scale-independent Errors

### Mean Absolute Scaled Error

```math
\mathrm{MASE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau}) = 
\frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{\mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau})}
```

![](./imgs/losses/mase_loss.png)


::: utilsforecast.losses.mase
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Relative Mean Absolute Error

```math
\mathrm{RMAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}, \mathbf{\hat{y}}^{base}_{\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau}-\hat{y}_{\tau}|}{\mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{base}_{\tau})}
```

![](./imgs/losses/rmae_loss.png)

::: utilsforecast.losses.rmae
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Normalized Deviation

```math
\mathrm{ND}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|}{\sum^{t+H}_{\tau=t+1} | y_{\tau} |}
```

::: utilsforecast.losses.nd
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Weighted Absolute Percentage Error

```math
\mathrm{WAPE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \frac{\sum^{t+H}_{\tau=t+1} |y_{\tau} - \hat{y}_{\tau}|}{\sum^{t+H}_{\tau=t+1} | y_{\tau} |}
```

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

```math
\mathrm{MSSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau}) = 
\frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{(y_{\tau}-\hat{y}_{\tau})^2}{\mathrm{MSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau})}
```

::: utilsforecast.losses.msse
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: true

### Root Mean Squared Scaled Error

```math
\mathrm{RMSSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau}) = 
\sqrt{\frac{1}{H} \sum^{t+H}_{\tau=t+1} \frac{(y_{\tau}-\hat{y}_{\tau})^2}{\mathrm{MSE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau})}}
```


::: utilsforecast.losses.rmsse
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: true

### Scaled Absolute Periods In Stock

```math
\mathrm{PIS}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}_{\tau}) = \sum^{t+H}_{\tau=t+1} \frac{|y_{\tau} - \hat{y}_{\tau}|}{\bar{y}}
```

where $\bar{y}=\frac{1}{H}\sum^{t+H}_{\tau=t+1} y_{\tau}$.

::: utilsforecast.losses.spis
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 4. Probabilistic Errors


### Quantile Loss

```math
\mathrm{QL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q)}_{\tau}) = 
\frac{1}{H} \sum^{t+H}_{\tau=t+1} 
\Big( (1-q)\,( \hat{y}^{(q)}_{\tau} - y_{\tau} )_{+} 
+ q\,( y_{\tau} - \hat{y}^{(q)}_{\tau} )_{+} \Big)
```

![](./imgs/losses/q_loss.png)

::: utilsforecast.losses.quantile_loss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Scaled Quantile Loss

```math
\mathrm{SQL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q)}_{\tau}) = 
\frac{1}{H} \sum^{t+H}_{\tau=t+1} 
\frac{(1-q)\,( \hat{y}^{(q)}_{\tau} - y_{\tau} )_{+} 
+ q\,( y_{\tau} - \hat{y}^{(q)}_{\tau} )_{+}}{\mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau})}
```

::: utilsforecast.losses.scaled_quantile_loss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: tr
      
### Multi-Quantile Loss

```math
\mathrm{MQL}(\mathbf{y}_{\tau},
[\mathbf{\hat{y}}^{(q_{1})}_{\tau}, ... ,\hat{y}^{(q_{n})}_{\tau}]) = 
\frac{1}{n} \sum_{q_{i}} \mathrm{QL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q_{i})}_{\tau})
```

![](./imgs/losses/mq_loss.png)

::: utilsforecast.losses.mqloss
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Scaled Multi-Quantile Loss

```math
\mathrm{MQL}(\mathbf{y}_{\tau},
[\mathbf{\hat{y}}^{(q_{1})}_{\tau}, ... ,\hat{y}^{(q_{n})}_{\tau}]) = 
\frac{1}{n} \sum_{q_{i}} \frac{\mathrm{QL}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{(q_{i})}_{\tau})}{\mathrm{MAE}(\mathbf{y}_{\tau}, \mathbf{\hat{y}}^{season}_{\tau})}
```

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

```math
\mathrm{Winkler}_{\alpha}(\mathbf{y}_{\tau}, \boldsymbol{\ell}_{\alpha,\tau}, \mathbf{u}_{\alpha,\tau}) = \frac{1}{H} \sum^{t+H}_{\tau=t+1} W_{\alpha,\tau}
```

where

```math
W_{\alpha,\tau} =
\begin{cases}
(u_{\alpha,\tau} - \ell_{\alpha,\tau}) + \frac{2}{\alpha} (\ell_{\alpha,\tau} - y_{\tau}) & \text{if } y_{\tau} < \ell_{\alpha,\tau} \\
(u_{\alpha,\tau} - \ell_{\alpha,\tau}) & \text{if } \ell_{\alpha,\tau} \le y_{\tau} \le u_{\alpha,\tau} \\
(u_{\alpha,\tau} - \ell_{\alpha,\tau}) + \frac{2}{\alpha} (y_{\tau} - u_{\alpha,\tau}) & \text{if } y_{\tau} > u_{\alpha,\tau}
\end{cases}
```

where $[\ell_{\alpha,\tau}, u_{\alpha,\tau}]$ is the $100(1-\alpha)\%$ prediction interval and $\alpha = 1 - \text{level}/100$.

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

```math
\mathrm{sCRPS}(\hat{F}_{\tau}, \mathbf{y}_{\tau}) = \frac{2}{N} \sum_{i}
\int^{1}_{0} \frac{\mathrm{QL}(\hat{F}_{i,\tau}, y_{i,\tau})_{q}}{\sum_{i} | y_{i,\tau} |} dq
```

Where $\hat{F}_{\tau}$ is the an estimated multivariate distribution,
and $y_{i,\tau}$ are its realizations.

::: utilsforecast.losses.scaled_crps
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Tweedie Deviance

For a set of forecasts $\{\mu_i\}_{i=1}^N$ and observations
$\{y_i\}_{i=1}^N$, the mean Tweedie deviance with power $p$ is

```math
\mathrm{TD}_{p}(\boldsymbol{\mu}, \mathbf{y})
= \frac{1}{N} \sum_{i=1}^{N} d_{p}(y_i, \mu_i)
```

where the unit-scaled deviance for each pair $(y,\mu)$ is

```math
d_{p}(y,\mu)
=
2
\begin{cases}
\displaystyle
\frac{y^{2-p}}{(1-p)(2-p)}
\;-\;
\frac{y\,\mu^{1-p}}{1-p}
\;+\;
\frac{\mu^{2-p}}{2-p}, 
& p \notin\{1,2\},\\[1em]
\displaystyle
y\,\ln\!\frac{y}{\mu}\;-\;(y-\mu),
& p = 1\quad(\text{Poisson deviance}),\\[0.5em]
\displaystyle
\frac{y}{\mu}\;-\;\ln\!\frac{y}{\mu}\;-\;1,
& p = 2\quad(\text{Gamma deviance}).
\end{cases}
```

- $y_i$ are the true values, $\mu_i$ the predicted means.  
- $p$ controls the variance relationship
  $\mathrm{Var}(Y)\propto\mu^{p}$.  
- When $1<p<2$, this smoothly interpolates between Poisson ($p=1$) and
  Gamma ($p=2$) deviance.

::: utilsforecast.losses.tweedie_deviance
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 5. Forecast Volatility

Volatility metrics compare the forecasts that consecutive
cross-validation cutoffs make for the same target date, so they need
overlapping windows (`step_size` smaller than the horizon). Below,
$\hat{y}_{i,1}$ is a forecast and $\hat{y}_{i,2}$ its revision from the
next cutoff, over the $N$ pairs of a series.

### Symmetric Forecast Percentage Change

```math
\mathrm{sFPC} = \frac{200}{N} \sum_{i} \frac{|\hat{y}_{i,2}-\hat{y}_{i,1}|}{|\hat{y}_{i,2}| + |\hat{y}_{i,1}|}
```

::: utilsforecast.losses.forecast_percentage_change
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Scaled Excess Volatility

```math
\mathrm{sEV} = \frac{\sum_{i} \mathrm{QL}(\hat{y}_{i,2},\hat{y}_{i,1}) - \big(\mathrm{QL}(y_i,\hat{y}_{i,1})-\mathrm{QL}(y_i,\hat{y}_{i,2})\big)}{\sum_{i} |y_i|}
```

Where $\mathrm{QL}$ is the quantile loss averaged over the forecast
quantiles. A revision is penalized only by the part of its cost that it
does not buy back in accuracy.

::: utilsforecast.losses.excess_volatility
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true


### Mean Absolute Scaled Change

```math
\mathrm{MASC} = \frac{\frac{1}{N} \sum_{i} |\hat{y}_{i,2}-\hat{y}_{i,1}|}{\frac{1}{T-m} \sum_{j=m+1}^{T} |y_j - y_{j-m}|}
```

Each row averages the $N$ pairs revised at one cutoff. The scale is the in-sample MAE of the seasonal naive forecast with lag $m$
(`seasonality`) on the history $y_1, \dots, y_T$ of the series. `scale_origin`
picks where that history ends: `"previous"` (the default) stops at the cutoff
of the forecast being revised, `"current"` at the cutoff of the revision.

::: utilsforecast.losses.masc
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Root Mean Squared Scaled Change

```math
\mathrm{RMSSC} = \sqrt{\frac{\frac{1}{N} \sum_{i} (\hat{y}_{i,2}-\hat{y}_{i,1})^2}{\frac{1}{T-m} \sum_{j=m+1}^{T} (y_j - y_{j-m})^2}}
```

The two papers that define these metrics use different scales:

| Convention | `seasonality` | `scale_origin` | Scale history ends at |
|---|---|---|---|
| Godahewa et al. (2025), MASC and RMSSC, eqs. 10-11 | $m$ | `"previous"` | the older cutoff, $t-1$ |
| Van Belle et al. (2023), RMSSC | `1` | `"current"` | the newer cutoff, $t$ |

- Godahewa et al. (2025), "On forecast stability",
  *International Journal of Forecasting* 41(4), 1539-1558,
  [doi:10.1016/j.ijforecast.2025.01.006](https://doi.org/10.1016/j.ijforecast.2025.01.006).
- Van Belle, Crevits & Verbeke (2023), "Improving forecast stability using
  deep learning", *International Journal of Forecasting* 39(3), 1333-1350,
  [doi:10.1016/j.ijforecast.2022.06.007](https://doi.org/10.1016/j.ijforecast.2022.06.007),
  as restated with $T=t$ by Caljon et al., [arXiv:2409.18267](https://arxiv.org/abs/2409.18267).

::: utilsforecast.losses.rmssc
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 6. Writing a custom loss

A loss is a function that returns a `Spec`, decorated with its kind: `@loss.point`,
`@loss.quantile`, `@loss.quantiles`, `@loss.interval` or `@loss.volatility`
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
  lazy backends (e.g. dask) are not supported. Volatility losses (`@loss.volatility`) skip, on lazy
  input, the "no consecutive cutoffs" error and the uneven-cutoff warning, as
  they would need to read the data.

The parameter names are checked when the function is decorated. Every loss
takes `df`, `models`, `id_col`, `target_col` and a keyword-only `skipna`
(`cutoff_col` is optional); `zero_division`, if present, must be keyword-only
too. Add `time_col` and `train_df` for `needs_train=True`, `time_col` for
`@loss.volatility`, and `level` for `@loss.interval`. `q` and `quantiles`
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
@loss(*, input_kind="point", needs_train=False, revision=False, uses_target=True)
```

Turns a function returning a `Spec` into a loss with the same signature. The
decorated loss returns a DataFrame of the same type as `df`, one row per
`(cutoff, id)` and one column per model.

**Parameters:**

Name | Type | Description | Default
---- | ---- | ----------- | -------
`input_kind` | `str` | What each model's predictions are: `"point"` (one column per model), `"quantile"` (`models` maps a name to one column), `"quantiles"` (`models` maps a name to a list of columns) or `"interval"` (`{model}-lo-{level}` / `{model}-hi-{level}` columns). | `"point"`
`needs_train` | `bool` | The loss reads `train_df` (and `time_col`), e.g. for a `seasonal_naive` scale. | `False`
`revision` | `bool` | Pair each forecast with its revision from the next cutoff. | `False`
`uses_target` | `bool` | `False` keeps rows whose target is missing. | `True`

#### loss.point, loss.quantile, loss.quantiles, loss.interval, loss.volatility

```python
@loss.point(*, needs_train=False, uses_target=True)
```

`@loss(...)` with the input kind fixed. `loss.volatility` is a point loss
with `revision=True`: `pred` is the `(before, update)` pair of a forecast and
its revision from the next cutoff.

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
