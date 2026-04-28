"""
cofactors_estimate.py
=====================
Per-channel arcsinh cofactor estimation for the CYTOSHRINK oneday pipeline.

Two backends, selectable via config['cofactor_method']:

  * 'flowVS' — write a small R script and run it via subprocess. Loads the FCS
    files with flowCore::read.flowSet and calls flowVS::estParamFlowVS, then
    dumps cofactors to a CSV that we read back. Falls back to 'python' if R or
    the flowVS package is unavailable.

  * 'python' — pure NumPy/SciPy implementation of the same idea: for each
    candidate cofactor c on a configurable grid, compute Bartlett's K² across
    files within equal-density bins of asinh(x/c), pick c minimising the sum.
    No R dependency.

Both return a canonical-schema cofactors DataFrame:

    target, fluorochrome, fcs_colname, cofactor, source

where `source` is 'flowVS' or 'python' so downstream code can distinguish
auto-estimated values from manually edited ones (which become 'manual' on the
next CSV read).

Public API
----------
estimate_cofactors(config, metadata, panel, *, channels=None, force_method=None)
    Top-level entry point. Returns a DataFrame.

estimate_python(adata, panel, *, grid=..., n_bins=15, subsample=20000, rng=None)
    Run the Python backend on an in-memory AnnData. Useful for unit testing
    or interactive exploration.

estimate_flowvs_via_rscript(fcs_dir, fnames, channels_pnn, *, output_csv,
                            subsample=20000, r_executable='Rscript')
    Run flowVS via R subprocess on the given FCS files.

Notes
-----
- The Python backend works on already-loaded data (in an AnnData) and uses the
  `target` column names. It treats every panel row whose `marker_class` is
  `'type'` or `'state'` as a candidate channel by default.
- The R backend works on the FCS files directly so it sees the raw events
  exactly as flowCore would, matching what you'd get running flowVS in R.
- Both estimators are deterministic when seeded — the per-file subsample uses
  numpy's default_rng(seed) where seed defaults to 0.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import textwrap
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from io_oneday import (  # type: ignore[import-not-found]
    _list_fcs,
    _strip_detector_suffix,
    write_cofactors,
)


# ── small utilities ─────────────────────────────────────────────────────────

def _warn(msg: str) -> None:
    warnings.warn(f"[oneday/cofactors] {msg}", stacklevel=2)


def _r_available(r_executable: str = "Rscript") -> bool:
    return shutil.which(r_executable) is not None


def _flowvs_installed(r_executable: str = "Rscript") -> bool:
    """Check that R is callable and the flowVS package can be loaded."""
    if not _r_available(r_executable):
        return False
    try:
        out = subprocess.run(
            [r_executable, "-e",
             "suppressMessages(suppressWarnings(library(flowVS))); cat('ok')"],
            capture_output=True, text=True, timeout=30,
        )
    except Exception:
        return False
    return out.returncode == 0 and out.stdout.strip().endswith("ok")


# ── Python backend ──────────────────────────────────────────────────────────

def _bartlett_k2(samples: list[np.ndarray]) -> float:
    """Bartlett's K² statistic for variance equality across `samples`.

    Implementation mirrors scipy.stats.bartlett but tolerates degenerate cases
    (n<2, all-zero variance) by returning 0 — those bins simply don't penalise
    the cofactor.
    """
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


def _bartlett_median_over_bins(
    file_arrays: list[np.ndarray], cofactor: float, n_bins: int = 10
) -> float:
    """Apply asinh(x/cofactor) across files, partition into equal-density bins
    based on the pooled distribution, then take the **median** Bartlett's K²
    across bins.

    Following the flowVS approach (Azad et al. 2016): the median is robust to
    a handful of saturated bins (e.g. dim populations sitting near 0) that
    otherwise dominate a sum.

    Lower returned value = more variance-stabilised cofactor.
    """
    transformed = [np.arcsinh(x / cofactor) for x in file_arrays]
    pooled = np.concatenate(transformed)
    if pooled.size < n_bins * 5:  # not enough events to bin meaningfully
        return float("inf")
    edges = np.quantile(pooled, np.linspace(0, 1, n_bins + 1))
    edges[0]  -= 1e-9
    edges[-1] += 1e-9
    bin_k2 = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        bin_samples = [t[(t > lo) & (t <= hi)] for t in transformed]
        k2 = _bartlett_k2(bin_samples)
        # Skip degenerate bins (Bartlett returned 0 because variance was zero
        # in some file). They're not informative either way and would otherwise
        # bias the median downward, favouring tiny cofactors.
        if k2 > 0:
            bin_k2.append(k2)
    if not bin_k2:
        return float("inf")
    return float(np.median(bin_k2))


def estimate_python(
    adata,
    panel: pd.DataFrame,
    *,
    grid: Iterable[float] | None = None,
    n_bins: int = 10,
    subsample: int = 20_000,
    rng: np.random.Generator | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Pure-Python flowVS-equivalent.

    For each marker (panel row whose `marker_class` is 'type' or 'state'):
      1. Split events by file (using adata.obs['filename']).
      2. Subsample each file to ≤ `subsample` events.
      3. For each candidate cofactor in `grid`:
           - Apply asinh(x / cofactor) to each file's events.
           - Partition into equal-density bins from the pooled distribution.
           - Sum Bartlett's K² across bins.
      4. Pick the cofactor minimising the summed K².

    Returns a DataFrame in canonical cofactor schema with source='python'.
    """
    if grid is None:
        grid = (50, 100, 200, 500, 800, 1500, 3000, 5000, 8000, 12000, 20000)
    if rng is None:
        rng = np.random.default_rng(0)

    candidates = panel[panel["marker_class"].isin(["type", "state"])].reset_index(drop=True)
    fnames = adata.obs["filename"].astype(str).to_numpy()
    unique_files = np.unique(fnames)

    # cache per-file event indices once
    file_idx = {f: np.where(fnames == f)[0] for f in unique_files}
    if subsample is not None:
        for f in unique_files:
            ix = file_idx[f]
            if len(ix) > subsample:
                file_idx[f] = rng.choice(ix, size=subsample, replace=False)

    grid = list(grid)
    rows = []
    iterator = candidates.iterrows()
    if progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(list(candidates.iterrows()),
                            desc="Estimating cofactors (python)", unit="marker")
        except ImportError:
            pass

    for _, prow in iterator:
        target = prow["target"]
        col = adata.var_names.get_loc(target)
        per_file = [adata.X[file_idx[f], col].astype(np.float64) for f in unique_files]

        scores = np.array([_bartlett_median_over_bins(per_file, c, n_bins=n_bins)
                           for c in grid])
        best_idx = int(np.argmin(scores))
        best_c = float(grid[best_idx])

        rows.append({
            "target":       target,
            "fluorochrome": prow.get("fluorochrome", pd.NA),
            "fcs_colname":  prow.get("fcs_colname",  pd.NA),
            "cofactor":     best_c,
            "source":       "python",
        })

    return pd.DataFrame(rows, columns=["target", "fluorochrome", "fcs_colname",
                                        "cofactor", "source"])


# ── R / flowVS backend ──────────────────────────────────────────────────────

_R_SCRIPT_TEMPLATE = r"""
suppressMessages(suppressWarnings({
  library(flowCore)
  library(flowVS)
}))

args <- commandArgs(trailingOnly = TRUE)
# arg 1: directory containing FCS files
# arg 2: comma-separated FCS basenames
# arg 3: comma-separated detector ($PnN) channel names to estimate
# arg 4: subsample size (per file, 0 = no subsample)
# arg 5: output CSV path

fcs_dir   <- args[1]
fnames    <- strsplit(args[2], ",", fixed = TRUE)[[1]]
channels  <- strsplit(args[3], ",", fixed = TRUE)[[1]]
subsample <- as.integer(args[4])
out_path  <- args[5]

paths <- file.path(fcs_dir, fnames)
fs <- read.flowSet(files = paths, transformation = FALSE,
                   truncate_max_range = FALSE, alter.names = FALSE)

if (subsample > 0) {
  fs <- fsApply(fs, function(ff) {
    n <- nrow(ff)
    if (n > subsample) {
      ff[sort(sample(seq_len(n), subsample)), ]
    } else {
      ff
    }
  })
}

# flowVS::estParamFlowVS expects a flowSet + character vector of channels
cofactors <- estParamFlowVS(fs, channels)

out <- data.frame(fcs_colname = channels,
                  cofactor    = as.numeric(cofactors),
                  stringsAsFactors = FALSE)
write.csv(out, out_path, row.names = FALSE)
cat(sprintf("Wrote %d cofactors to %s\n", nrow(out), out_path))
"""


def estimate_flowvs_via_rscript(
    fcs_dir: str | os.PathLike,
    fnames: list[str],
    channels_pnn: list[str],
    *,
    output_csv: str | os.PathLike | None = None,
    subsample: int = 20_000,
    r_executable: str = "Rscript",
    timeout_s: int = 1800,
) -> pd.DataFrame:
    """Run flowVS::estParamFlowVS via Rscript subprocess.

    Parameters
    ----------
    fcs_dir       directory containing the FCS files
    fnames        FCS basenames (one per sample) to feed into the flowSet
    channels_pnn  detector ($PnN) names to estimate cofactors for, e.g.
                  ['BUV395-A', 'BV605-A', ...]
    output_csv    path to write the (intermediate) flowVS cofactors CSV; if
                  None, a temp file is used
    subsample     per-file subsample size; pass 0 to disable

    Returns
    -------
    DataFrame columns: fcs_colname, cofactor
    """
    fcs_dir = Path(fcs_dir).resolve()
    cleanup = output_csv is None
    output_csv = Path(output_csv) if output_csv else Path(tempfile.mkstemp(
        prefix="flowvs_", suffix=".csv")[1])

    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as f:
        f.write(_R_SCRIPT_TEMPLATE)
        r_script = f.name

    try:
        proc = subprocess.run(
            [r_executable, "--vanilla", r_script,
             str(fcs_dir),
             ",".join(fnames),
             ",".join(channels_pnn),
             str(int(subsample)),
             str(output_csv)],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rscript flowVS run failed (rc={proc.returncode}).\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )
        df = pd.read_csv(output_csv)
        if not {"fcs_colname", "cofactor"}.issubset(df.columns):
            raise RuntimeError(f"Unexpected flowVS CSV: columns={list(df.columns)}")
        return df
    finally:
        os.unlink(r_script)
        if cleanup and Path(output_csv).is_file():
            os.unlink(output_csv)


# ── top-level entry point ───────────────────────────────────────────────────

def estimate_cofactors(
    config: dict[str, Any],
    metadata: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    adata=None,
    force_method: str | None = None,
    write: bool = True,
    progress: bool = True,
) -> pd.DataFrame:
    """Estimate cofactors using the method requested by config (or `force_method`).

    Behaviour matrix
    ----------------
        cofactor_method=='load_only'  →  just read config['cofactors_csv']
        cofactor_method=='python'     →  Python backend (needs `adata`)
        cofactor_method=='flowVS'     →  R backend; falls back to 'python' if
                                         R / flowVS are unavailable

    Parameters
    ----------
    config         output of load_config()
    metadata       output of load_metadata() — must have config['filename_col']
    panel          output of load_panel()
    adata          optional pre-loaded AnnData; required for the python backend.
                   (The R backend reads FCS files directly.)
    force_method   override config['cofactor_method'] for one call
    write          if True, write the result to config['cofactors_csv']

    Returns
    -------
    DataFrame  canonical cofactor schema (target, fluorochrome, fcs_colname,
               cofactor, source)
    """
    method = (force_method or config["cofactor_method"]).lower()

    if method == "load_only":
        from io_oneday import load_cofactors  # local import avoids circular
        return load_cofactors(config, panel)

    if method == "flowvs":
        if not _flowvs_installed():
            _warn("R or the flowVS package not detected — falling back to "
                  "the Python backend (set cofactor_method: python in your "
                  "config to silence this).")
            method = "python"

    if method == "flowvs":
        # build the channel list (detector $PnN names) and FCS filenames
        candidates = panel[panel["marker_class"].isin(["type", "state"])]
        channels_pnn = candidates["fcs_colname"].astype(str).tolist()
        fname_col = config["filename_col"]
        fnames = (metadata.dropna(subset=[fname_col])[fname_col]
                          .astype(str).tolist())
        flowvs_df = estimate_flowvs_via_rscript(
            config["fcs_dir"], fnames, channels_pnn,
            subsample=config.get("cofactor_subsample_per_file", 20_000),
        )
        # join back to panel to get target / fluorochrome
        out = (candidates[["target", "fluorochrome", "fcs_colname"]]
               .merge(flowvs_df, on="fcs_colname", how="left"))
        out["source"] = "flowVS"

    elif method == "python":
        if adata is None:
            raise ValueError("Python cofactor backend requires `adata` "
                             "(load it via load_fcs first).")
        out = estimate_python(
            adata, panel,
            grid=config.get("cofactor_python_grid"),
            subsample=config.get("cofactor_subsample_per_file", 20_000),
            progress=progress,
        )

    else:
        raise ValueError(f"unknown cofactor method: {method!r}")

    out = out[["target", "fluorochrome", "fcs_colname", "cofactor", "source"]]

    if write:
        write_cofactors(config["cofactors_csv"], out)
        _warn(f"wrote {len(out)} cofactors → {config['cofactors_csv']}")

    return out
