# cofactor_estimate_oneday

Per-marker arcsinh cofactor estimation for one-day spectral flow data, exposed as a Tercen operator. Pure-Python variance-stabilisation grid search after Azad et al. 2016 (median Bartlett's K² across equal-density bins) — same logic as `python_scripts/oneday/cofactors_estimate.py::estimate_python` but stripped of the R/flowVS path.

## Input projection (Tercen)

Wire the step like this:

| Tercen role     | What to drop here                                 |
|-----------------|---------------------------------------------------|
| **Y axis**      | the fluorescence value column (numeric)           |
| **Row factor**  | the marker name column (categorical)              |
| **Column factor** *(optional)* | sample / file id (categorical) — improves the variance-stabilisation criterion when multiple files are wired |

Typical upstream step: `load_fcs_oneday` (or any operator that produces a long-format events table).

## Output

One row per marker, with two new result columns:

- `cofactor` — estimated arcsinh cofactor (numeric)
- `source`  — always `'python'` for this operator

Wire this operator's output as the input to `transform_oneday` to apply `asinh(x / cofactor)`.

## Operator properties

Tweakable from the Tercen step settings:

| Property | Default | Notes |
|---|---|---|
| `cofactor_subsample_per_file` | `20000` | Subsample size per file before grid search |
| `cofactor_n_bins` | `10` | Equal-density bins for Bartlett's K² |
| `cofactor_grid` | `50,100,200,500,800,1500,3000,5000,8000,12000,20000` | Candidate cofactors; widen / narrow as needed |

## Algorithm

For each marker, for each candidate cofactor `c`:

1. Apply `asinh(x / c)` to all events (per file).
2. Partition the pooled distribution into `n_bins` equal-density bins.
3. Compute Bartlett's K² across files within each bin (skip bins with degenerate variance).
4. Take the **median** K² across bins.

The cofactor minimising the median K² wins. Median (not sum) prevents a handful of saturated bins from biasing the algorithm toward extreme cofactors.

## Local testing

`lib.py` exposes the algorithm as a regular function:

```python
import pandas as pd
from lib import estimate_cofactors_long

events = pd.DataFrame({"marker": ["CD3"]*100 + ["CD8"]*100,
                       "value":  [1, 2, 3, ...],
                       "file":   ["A"]*50 + ["B"]*50 + ["A"]*50 + ["B"]*50})
out = estimate_cofactors_long(events,
                               marker_col="marker", value_col="value",
                               file_col="file")
print(out)
```

## Status

- Implementation complete; Tercen ctx wiring (`from tercen.client.context import TercenContext`) targets the standard Python SDK pattern. If your Tercen instance expects a different entry point, update `main.py`'s import — the compute layer is API-agnostic.
- Pending: end-to-end validation on tercen.com with the gdt project's events.
