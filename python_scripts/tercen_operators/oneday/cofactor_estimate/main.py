"""
cofactor_estimate_oneday · Tercen ctx entry point
==================================================

Reads a long-format event projection from Tercen and outputs one row per
marker with the estimated arcsinh cofactor.

Tercen wiring (in the UI when adding this step to a workflow)
-------------------------------------------------------------
| Factor role          | What to drop here                                  |
|----------------------|----------------------------------------------------|
| **Y axis**           | the fluorescence value column (one numeric)        |
| **Row factor**       | the marker name column (one categorical)           |
| **Column factor**    | the sample / file id (one categorical, optional —  |
|                      | improves variance-stabilisation if multiple files  |
|                      | are wired)                                          |

Output schema
-------------
For every marker in the input, the operator returns one row with the
following result columns:

    cofactor        (numeric)  the estimated arcsinh cofactor
    source          (string)   always 'python' for this operator
                                (the R / flowVS backend isn't bundled in
                                 the Tercen container)

Operator properties (set in the Tercen step settings)
-----------------------------------------------------
    cofactor_subsample_per_file   int, default 20000
    cofactor_n_bins               int, default 10
    cofactor_grid                 string of comma-separated floats,
                                  default '50,100,200,500,800,1500,3000,5000,8000,12000,20000'
"""

# NOTE on Tercen API: this targets the `tercen` Python SDK pattern
# `from tercen.client.context import TercenContext`. If your Tercen instance
# expects a different entry point (e.g. `tercen.client.factory.TercenClient`
# + manual context construction), adjust the imports and ctx access — the
# core compute (lib.estimate_cofactors_long) is API-agnostic.

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Local import — keep main.py thin so we can unit-test compute() outside Tercen
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import estimate_cofactors_long


def _read_property(ctx, name: str, default, cast=str):
    """Read an operator property, fall back to default."""
    try:
        v = ctx.operator_property(name) if hasattr(ctx, "operator_property") \
            else getattr(ctx, "properties", {}).get(name, default)
    except Exception:
        v = default
    if v in (None, ""):
        return default
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default


def _parse_grid(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def compute(events: pd.DataFrame, *, marker_col: str, value_col: str,
            file_col: str | None,
            grid: list[float] | None = None,
            n_bins: int = 10,
            subsample: int = 20_000) -> pd.DataFrame:
    """Tercen-agnostic compute. Useful for testing locally with a synthetic
    DataFrame before pushing the operator."""
    return estimate_cofactors_long(
        events, marker_col=marker_col, value_col=value_col, file_col=file_col,
        grid=grid, n_bins=n_bins, subsample=subsample,
    )


def main():
    from tercen.client.context import TercenContext  # type: ignore

    ctx = TercenContext()

    # ── identify factor columns ──────────────────────────────────────────────
    # Per Tercen Python SDK convention, ctx.select() returns a polars DataFrame
    # with the y-axis column named '.y' and one column per row/column factor
    # (named after the factor itself). We pick the first row factor as marker
    # and the first column factor as file id (if present).
    rnames = list(ctx.rnames)
    cnames = list(ctx.cnames)
    if not rnames:
        raise ValueError("cofactor_estimate_oneday: no row factor wired. "
                         "Drop the marker-name column on the Y axis row factor.")
    marker_col = rnames[0]
    file_col   = cnames[0] if cnames else None

    # ── load operator properties ────────────────────────────────────────────
    subsample = _read_property(ctx, "cofactor_subsample_per_file", 20_000, int)
    n_bins    = _read_property(ctx, "cofactor_n_bins",             10,    int)
    grid_s    = _read_property(ctx, "cofactor_grid",
                                "50,100,200,500,800,1500,3000,5000,8000,12000,20000")
    grid = _parse_grid(grid_s)

    # ── pull events ─────────────────────────────────────────────────────────
    df_pl = ctx.select()
    events = df_pl.to_pandas() if hasattr(df_pl, "to_pandas") else pd.DataFrame(df_pl)
    # Tercen's y-axis values land in '.y' (Polars) — rename for clarity
    if ".y" in events.columns:
        events = events.rename(columns={".y": "value"})
        value_col = "value"
    else:
        # fallback — find the first numeric column not in factor names
        candidates = [c for c in events.columns
                       if c not in (rnames + cnames + [".ri", ".ci"])
                       and pd.api.types.is_numeric_dtype(events[c])]
        if not candidates:
            raise ValueError("cofactor_estimate_oneday: couldn't find the "
                             "y-axis value column in the projection.")
        value_col = candidates[0]

    print(f"[cofactor_estimate_oneday] events: {len(events):,}  "
          f"marker_col={marker_col}  file_col={file_col}  "
          f"subsample={subsample}  n_bins={n_bins}  grid={grid}", flush=True)

    # ── compute ────────────────────────────────────────────────────────────
    out = compute(events, marker_col=marker_col, value_col=value_col,
                  file_col=file_col, grid=grid, n_bins=n_bins,
                  subsample=subsample)

    # ── save ───────────────────────────────────────────────────────────────
    # Tercen wants polars output. Add a .ri column so each result row maps
    # back to a unique input row index (here: per-marker).
    try:
        import polars as pl
        out_pl = pl.from_pandas(out.assign(**{".ri":
            events.groupby(marker_col, observed=True).head(1).reset_index(drop=True)
                  .reset_index().rename(columns={"index": ".ri"})[".ri"].tolist()
        }))
    except Exception:
        # Some Tercen versions accept pandas directly
        out_pl = out

    ctx.save(out_pl)
    print(f"[cofactor_estimate_oneday] saved {len(out)} rows", flush=True)


if __name__ == "__main__":
    main()
