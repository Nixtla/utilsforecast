---
title: Forecast Stability
description: Metrics for how forecasts of the same date change across cutoffs.
---


Forecast stability metrics compare the forecasts that consecutive
cross-validation cutoffs make for the same target date, so they need
overlapping windows (`step_size` smaller than the horizon). Below,
$\hat{y}_{i,1}$ is a forecast and $\hat{y}_{i,2}$ its revision from the
next cutoff, over the $N$ pairs of a series.

Every metric returns one row per series and cutoff, like the losses in
`utilsforecast.losses`. A row scores the revisions made at that cutoff, so the
first cutoff of each series is null. `evaluate` with `agg_fn` leaves these
rows out, so a series starting at a later cutoff doesn't make that cutoff's
aggregate missing when `skipna=False`. A missing cutoff is skipped: the
forecasts are compared with the previous available cutoff on the dates both
forecast, with a warning. Lazy polars input gives a lazy result and skips the
checks that would read the data (the uneven-cutoff warning, the error when no
date is forecast from two consecutive cutoffs, the missing-quantile warnings of
`sEV` and `sMQPC`, and the warning when `train_df` ends before a cutoff the
scale needs). All the metrics work with `evaluate`, except in distributed
evaluation.

## 1. Percentage change

### Symmetric Forecast Percentage Change

```math
\mathrm{sFPC} = \frac{200}{N} \sum_{i} \frac{|\hat{y}_{i,2}-\hat{y}_{i,1}|}{|\hat{y}_{i,2}| + |\hat{y}_{i,1}|}
```

Also known as the Symmetric Mean Absolute Percentage Change (sMAPC) of
[Van Belle et al. (2023)](https://doi.org/10.1016/j.ijforecast.2022.06.007),
and available under that name as `smapc`.

::: utilsforecast.forecast_stability.forecast_percentage_change
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Symmetric Mean Absolute Percentage Change

`smapc` is `forecast_percentage_change` under the name sMAPC; `evaluate`
reports it as `smapc`.

::: utilsforecast.forecast_stability.smapc
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Symmetric Quantile Percentage Change

sFPC applied to the forecasts $\hat{q}^{(\alpha)}$ of one quantile level
$\alpha$, e.g. an interval bound, as in
[Zanotti (2025)](https://arxiv.org/abs/2506.05776):

```math
\mathrm{sQPC}(\alpha) = \frac{200}{N} \sum_{i} \frac{|\hat{q}^{(\alpha)}_{i,2}-\hat{q}^{(\alpha)}_{i,1}|}{|\hat{q}^{(\alpha)}_{i,2}| + |\hat{q}^{(\alpha)}_{i,1}|}
```

::: utilsforecast.forecast_stability.sqpc
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

### Symmetric Multi-Quantile Percentage Change

The mean of sQPC over the set of quantile levels $Q$:

```math
\mathrm{sMQPC} = \frac{1}{|Q|} \sum_{\alpha \in Q} \mathrm{sQPC}(\alpha)
```

::: utilsforecast.forecast_stability.smqpc
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 2. Excess volatility

### Scaled Excess Volatility

```math
\mathrm{sEV} = \frac{\sum_{i} \mathrm{QL}(\hat{y}_{i,2},\hat{y}_{i,1}) - \big(\mathrm{QL}(y_i,\hat{y}_{i,1})-\mathrm{QL}(y_i,\hat{y}_{i,2})\big)}{\sum_{i} |y_i|}
```

Where $\mathrm{QL}$ is the quantile loss averaged over the forecast
quantiles. A revision is penalized only by the part of its cost that it
does not buy back in accuracy.

::: utilsforecast.forecast_stability.excess_volatility
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 3. Scaled change

### Mean Absolute Scaled Change

```math
\mathrm{MASC} = \frac{\frac{1}{N} \sum_{i} |\hat{y}_{i,2}-\hat{y}_{i,1}|}{\frac{1}{T-m} \sum_{j=m+1}^{T} |y_j - y_{j-m}|}
```

Each row averages the $N$ pairs revised at one cutoff. The scale is the in-sample MAE of the seasonal naive forecast with lag $m$
(`seasonality`) on the history $y_1, \dots, y_T$ of the series. `scale_origin`
picks where that history ends: `"previous"` (the default) stops at the cutoff
of the forecast being revised, `"current"` at the cutoff of the revision.

::: utilsforecast.forecast_stability.masc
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

::: utilsforecast.forecast_stability.rmssc
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: true

## 4. Writing a custom stability metric

A stability metric is a function that returns a `StabilitySpec`, decorated with
its kind: `@stability.point()`, `@stability.quantile()` or
`@stability.quantiles()`. The body only says *what* to compute per pair of
forecasts; the engine pairs each forecast with the one from the serie's
previous cutoff for the same date, aggregates by `(cutoff, id)`, and returns a
DataFrame of the same type as `df`, one row per `(cutoff, id)` and one column
per model. The first cutoff of each serie is null.

The engine handles the following the same way on every backend:

- **Missing values.** NaN counts as null. `point` and `quantile` metrics drop
  a pair from every component when any input or component is missing;
  `quantiles` metrics drop it only from the missing components. A cutoff with
  no valid pair gives null. Non-finite results give null.
- **Integer and boolean** inputs and row values are cast to float.
- **Output order.** Rows are sorted by `(cutoff, id)` with a fresh index.
- **Lazy input.** A polars `LazyFrame` returns a lazy frame and is never
  collected, so the checks that read the data are skipped.

The parameter names are checked when the function is decorated. Every metric
takes `df`, `models`, `id_col`, `time_col` and `cutoff_col`; add `target_col`
with `uses_target=True` (the rows read `Pair.y`) or when it takes a
`train_df` for a `scale`. A `scale` from `utilsforecast.losses`
(`seasonal_naive`, `in_sample_mean`) is computed on `train_df` up to the
cutoff `scale_origin` picks; an eager `train_df` without a cutoff column that
ends before that cutoff gives a warning.

### Share of changed forecasts

```python
from utilsforecast.forecast_stability import StabilitySpec, stability
```

```python
@stability.point()
def changed_share(
    df,
    models,
    id_col="unique_id",
    time_col="ds",
    cutoff_col="cutoff",
):
    return StabilitySpec(rows=lambda p: p.current != p.previous)
```

### Reference

#### stability

```python
@stability(*, input_kind="point", uses_target=False)
```

Turns a function returning a `StabilitySpec` into a stability metric with the
same signature. `stability.point()`, `stability.quantile()` and
`stability.quantiles()` fix `input_kind`: one column per model, `models`
mapping a name to one quantile column, or to a list of quantile columns.

::: utilsforecast.forecast_stability.StabilitySpec
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.forecast_stability.Pair
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.forecast_stability.stability_meta
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false

::: utilsforecast.forecast_stability.StabilityMeta
    handler: python
    options:
      docstring_style: google
      heading_level: 4
      show_root_heading: true
      show_source: false
