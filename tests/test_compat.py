import subprocess
import sys

import pytest


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_generate_series_without_usable_dask_dataframe(engine):
    # Import in a fresh process so earlier imports of compat cannot mask the error.
    code = """
import sys
from types import ModuleType

# Importing DataFrame raises ImportError, as with an unsupported PyArrow version.
sys.modules["dask.dataframe"] = ModuleType("dask.dataframe")
from utilsforecast.data import generate_series

df = generate_series(1, min_length=2, max_length=2, engine=sys.argv[1])
assert df.shape == (2, 3)
"""
    subprocess.run([sys.executable, "-c", code, engine], check=True)
