---
title: Preprocessing
description: Utilities for processing data before training/analysis
---

::: utilsforecast.preprocessing.id_time_grid
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: true

::: utilsforecast.preprocessing.fill_gaps
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: true

## Warnings

`fill_gaps` and `id_time_grid` warn when they choose part of a serie's grid
from its rows, or when they drop input rows. All are `UserWarning`s with their
own class, so you can silence each one on its own:

```python
import warnings

from utilsforecast.preprocessing import GridInferenceWarning, MixedPhaseWarning

# silence only the mixed-phase warning
warnings.filterwarnings("ignore", category=MixedPhaseWarning)
# or every grid choice made from the data
warnings.filterwarnings("ignore", category=GridInferenceWarning)
```

::: utilsforecast.preprocessing.GridInferenceWarning
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: false
      show_bases: false

::: utilsforecast.preprocessing.AnchorWarning
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: false
      show_bases: false

::: utilsforecast.preprocessing.MixedPhaseWarning
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: false
      show_bases: false

::: utilsforecast.preprocessing.ClockWarning
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: false
      show_bases: false

::: utilsforecast.preprocessing.DroppedRowsWarning
    handler: python
    options:
      docstring_style: google
      heading_level: 3
      show_root_heading: true
      show_source: false
      show_bases: false
