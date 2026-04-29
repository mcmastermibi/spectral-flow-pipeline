"""
cofactor_estimate_oneday · pure Python core
=============================================
Per-marker arcsinh cofactor estimation, decoupled from Tercen so we can
unit-test it locally. Lifted from cytoshrink/python_scripts/oneday/cofactors_estimate.py
and trimmed to the Python backend (R/flowVS isn't an option inside a Tercen
operator container without extra setup).

Public API
----------
estimate_cofactors_long(events, *, marker_col, value_col, file_col=None,
                         grid=None, n_bins=10, subsample=20000) -> pandas.DataFrame

Input
-----
A long-format DataFrame where each row is one event, columns include:
    marker_col   — marker name (str)
    value_col    — fluorescence value (float)
    file_col     — optional, sample/file id (str). If provided, the
                   variance-stabilisation criterion is computed across files
                   per marker (true flowVS-style). If omitted, all events are
                   pooled and we still pick the cofactor minimising median
                   bin-wise within-distribution variance.

Output
------
DataFrame with columns: marker, cofactor, source. `source` is always
'python' for this operator (we don't run flowVS via R inside a Tercen
container).

Notes
-----
Algorithm: per-marker grid search over candidate cofactors; for each
candidate, apply asinh(x/c), partition pooled events into equal-density
bins, compute Bartlett's K² across files within each bin, take the median
across bins. The cofactor minimising the median K² wins. (The median
aggregation, after Azad et al. 2016, is robust to a handful of saturated
bins that would otherwise pull the algorithm toward extreme cofactors.)
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _bartlett_k2(samples: list[np.ndarray]) -> float:
    valid = [s for s in samples if len(s) >= 2 and np.isfinite(s).any()]
    k = len(valid)
    if k < 2:
        return 0.0
    n_i  = np.array([len(s) for s in valid], dtype=float)
    var_i = np.array([np.var(s, ddof=1) for s in valid], dtype=float)
    if not np.all(var_i > 0):
        return 0.0
    N = n_i.sum()
    sp2 = np.sum((n_i - 1) * var_i) / (N - k)
    if sp2 <= 0:
        return 0.0
    num = (N - k) * np.log(sp2) - np.sum((n_i - 1) * np.log(var_i))
    den = 1.0 + (1.0 / (3 * (k - 1))) * (np.sum(1 / (n_i - 1)) - 1 / (N - k))
    return float(num / den)


def _bartlett_median(file_arrays: list[np.ndarray], cofactor: float,
                      n_bins: int = 10) -> float:
    """Apply asinh(x/c) and return median Bartlett K² across density bins."""
    transformed = [np.arcsinh(x / cofactor) for x in file_arrays]
    pooled = np.concatenate(transformed) if len(transformed) else np.array([])
    if pooled.size < n_bins * 5:
        return float("inf")
    edges = np.quantile(pooled, np.linspace(0, 1, n_bins + 1))
    edges[0]  -= 1e-9
    edges[-1] += 1e-9
    k2 = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        bin_samples = [t[(t > lo) & (t <= hi)] for t in transformed]
        v = _bartlett_k2(bin_samples)
        if v > 0:
            k2.append(v)
    return float(np.median(k2)) if k2 else float("inf")


def estimate_cofactors_long(
    events: pd.DataFrame,
    *,
    marker_col: str,
    value_col: str,
    file_col: str | None = None,
    grid: Iterable[float] | None = None,
    n_bins: int = 10,
    subsample: int = 20_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Estimate one cofactor per marker. See module docstring."""
    if grid is None:
        grid = (50, 100, 200, 500, 800, 1500, 3000, 5000, 8000, 12000, 20000)
    grid = list(grid)
    rng = np.random.default_rng(seed)

    rows = []
    for marker, sub in events.groupby(marker_col, observed=True):
        if file_col is not None and file_col in sub.columns:
            file_arrays = [g[value_col].to_numpy(dtype=np.float64)
                            for _, g in sub.groupby(file_col, observed=True)]
        else:
            file_arrays = [sub[value_col].to_numpy(dtype=np.float64)]

        # subsample per file
        if subsample is not None:
            file_arrays = [
                arr if arr.size <= subsample
                    else rng.choice(arr, size=subsample, replace=False)
                for arr in file_arrays
            ]

        scores = np.array([_bartlett_median(file_arrays, c, n_bins=n_bins)
                            for c in grid])
        if not np.isfinite(scores).any():
            best_c = float("nan")
        else:
            best_c = float(grid[int(np.argmin(scores))])

        rows.append({"marker": str(marker), "cofactor": best_c,
                      "source": "python"})

    return pd.DataFrame(rows, columns=["marker", "cofactor", "source"])
