"""
differential_oneday.py
======================
Donor-paired condition comparisons for the CYTOSHRINK oneday pipeline.

Replaces the longitudinal Wilcoxon/mixed-ANOVA/clinical block (Section 13 of
the long pipeline) with a single-batch design:

    For each metacluster:
      * paired Wilcoxon signed-rank: each non-reference condition vs the
        reference condition (e.g. DMSO), paired by subject (donor)
      * Friedman test: omnibus across all conditions for the cluster

The same logic also runs on functional-marker positivity if you pass a
per-cluster, per-marker frequency table to `paired_wilcoxon_func` /
`friedman_func`.

Public API
----------
make_frequency_table(adata, cluster_col='metacluster', subject_col, condition_col)
    -> pd.DataFrame  rows = (subject × condition), columns = each cluster, values = freq

paired_wilcoxon_vs_reference(freqs, *, subject_col, condition_col, reference,
                              alpha=0.05) -> pd.DataFrame
friedman_across_conditions(freqs, *, subject_col, condition_col,
                            alpha=0.05) -> pd.DataFrame

bh_correct(p_values) -> np.ndarray
    Benjamini–Hochberg FDR correction.

write_results(output_dir, *, paired, friedman) -> None
    Writes Excel files matching the long-pipeline naming conventions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ── small utilities ─────────────────────────────────────────────────────────

def bh_correct(p: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values).

    NaN / non-finite p-values are passed through as NaN q-values and excluded
    from the BH ranking.
    """
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(p)
    q = np.full_like(p, np.nan)
    if valid.sum() == 0:
        return q
    p_v = p[valid]
    n = len(p_v)
    order = np.argsort(p_v)
    ranked = p_v[order]
    adj = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity (BH-step-up)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = adj
    q[valid] = out
    return q


# ── frequency table ─────────────────────────────────────────────────────────

def make_frequency_table(
    adata,
    *,
    subject_col: str,
    condition_col: str,
    cluster_col: str = "metacluster",
    filename_col: str = "filename",
) -> pd.DataFrame:
    """Per-sample, per-cluster cell frequency (proportion of total events).

    Output schema
    -------------
    long format: filename | <subject> | <condition> | metacluster | n | freq
    """
    df = (adata.obs[[filename_col, subject_col, condition_col, cluster_col]]
          .copy()
          .rename(columns={cluster_col: "metacluster"}))
    df["metacluster"] = df["metacluster"].astype(str)

    # counts per (filename × cluster), then divide by per-file total
    counts = (df.groupby([filename_col, subject_col, condition_col, "metacluster"],
                          observed=True)
                .size().rename("n").reset_index())
    totals = counts.groupby(filename_col, observed=True)["n"].transform("sum")
    counts["freq"] = counts["n"] / totals
    return counts


def _wide(freqs: pd.DataFrame, *, subject_col: str, condition_col: str) -> pd.DataFrame:
    """Pivot to subject × condition × cluster wide table (one freq per cell)."""
    return (freqs.pivot_table(
        index=[subject_col, condition_col], columns="metacluster",
        values="freq", aggfunc="mean", observed=True)
        .reset_index())


# ── paired Wilcoxon ─────────────────────────────────────────────────────────

def paired_wilcoxon_vs_reference(
    freqs: pd.DataFrame,
    *,
    subject_col: str,
    condition_col: str,
    reference: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank: each non-reference condition vs `reference`.

    Pairs are formed by subject (donor). Subjects without both conditions for a
    given cluster are dropped from that comparison.

    Output schema
    -------------
    metacluster | comparison | n_pairs | median_diff | W | p | q | sig
    """
    from scipy.stats import wilcoxon

    wide = _wide(freqs, subject_col=subject_col, condition_col=condition_col)
    cluster_cols = [c for c in wide.columns if c not in (subject_col, condition_col)]
    conditions = sorted(c for c in wide[condition_col].unique() if c != reference)
    if reference not in wide[condition_col].unique():
        raise ValueError(f"reference {reference!r} not found in condition column "
                         f"({condition_col}). Available: {sorted(wide[condition_col].unique())}")

    rows = []
    for cl in cluster_cols:
        ref_series = wide.loc[wide[condition_col] == reference,
                              [subject_col, cl]].set_index(subject_col)[cl]
        for cond in conditions:
            cond_series = wide.loc[wide[condition_col] == cond,
                                   [subject_col, cl]].set_index(subject_col)[cl]
            paired = pd.concat({reference: ref_series, cond: cond_series},
                                axis=1).dropna()
            n_pairs = len(paired)
            if n_pairs < 3:
                rows.append({"metacluster": cl,
                              "comparison": f"{cond} vs {reference}",
                              "n_pairs": n_pairs,
                              "median_diff": np.nan, "W": np.nan, "p": np.nan})
                continue
            diffs = paired[cond] - paired[reference]
            try:
                stat = wilcoxon(diffs, zero_method="wilcox")
                W, p = float(stat.statistic), float(stat.pvalue)
            except ValueError:
                # all diffs zero
                W, p = np.nan, 1.0
            rows.append({"metacluster": cl, "comparison": f"{cond} vs {reference}",
                          "n_pairs": n_pairs, "median_diff": float(diffs.median()),
                          "W": W, "p": p})

    out = pd.DataFrame(rows)
    out["q"]   = bh_correct(out["p"])
    out["sig"] = out["q"] < alpha
    return out.sort_values(["comparison", "q"]).reset_index(drop=True)


# ── Friedman ────────────────────────────────────────────────────────────────

def friedman_across_conditions(
    freqs: pd.DataFrame,
    *,
    subject_col: str,
    condition_col: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Friedman omnibus test across all conditions, paired by subject.

    For each cluster: assemble the subject × condition matrix of frequencies,
    drop subjects with any missing values, and run Friedman.

    Output schema
    -------------
    metacluster | n_subjects | k_conditions | chi2 | p | q | sig
    """
    from scipy.stats import friedmanchisquare

    wide = _wide(freqs, subject_col=subject_col, condition_col=condition_col)
    cluster_cols = [c for c in wide.columns if c not in (subject_col, condition_col)]

    rows = []
    for cl in cluster_cols:
        m = (wide.pivot(index=subject_col, columns=condition_col, values=cl)
                 .dropna(axis=0))
        if m.shape[0] < 3 or m.shape[1] < 3:
            rows.append({"metacluster": cl, "n_subjects": m.shape[0],
                         "k_conditions": m.shape[1], "chi2": np.nan, "p": np.nan})
            continue
        try:
            stat = friedmanchisquare(*[m[c].to_numpy() for c in m.columns])
            chi2, p = float(stat.statistic), float(stat.pvalue)
        except Exception:
            chi2, p = np.nan, np.nan
        rows.append({"metacluster": cl, "n_subjects": m.shape[0],
                     "k_conditions": m.shape[1], "chi2": chi2, "p": p})

    out = pd.DataFrame(rows)
    out["q"]   = bh_correct(out["p"])
    out["sig"] = out["q"] < alpha
    return out.sort_values("q").reset_index(drop=True)


# ── functional-marker variants (just thin wrappers) ─────────────────────────

def make_functional_table(
    adata,
    *,
    subject_col: str,
    condition_col: str,
    cluster_col: str = "metacluster",
    filename_col: str = "filename",
    pos_suffix: str = "_pos",
) -> pd.DataFrame:
    """Per-sample, per-cluster, per-marker positivity (proportion).

    Looks for binary `{marker}_pos` columns in adata.obs (added by the GMM
    section). Output is long-format with columns: filename, <subject>,
    <condition>, metacluster, marker, pct_positive, n_cells.
    """
    pos_cols = [c for c in adata.obs.columns if c.endswith(pos_suffix)]
    if not pos_cols:
        raise ValueError(f"no '*{pos_suffix}' columns in adata.obs — did you "
                         f"run the GMM thresholding step?")

    obs = adata.obs[[filename_col, subject_col, condition_col, cluster_col,
                     *pos_cols]].copy()
    obs[cluster_col] = obs[cluster_col].astype(str)

    grouped = obs.groupby([filename_col, subject_col, condition_col, cluster_col],
                          observed=True)
    rows: list[dict] = []
    for (fname, subj, cond, cl), grp in grouped:
        n = len(grp)
        if n == 0:
            continue
        for c in pos_cols:
            marker = c[: -len(pos_suffix)]
            rows.append({
                filename_col:  fname,
                subject_col:   subj,
                condition_col: cond,
                "metacluster": cl,
                "marker":      marker,
                "pct_positive": grp[c].sum() / n,
                "n_cells":     n,
            })
    return pd.DataFrame(rows)


def paired_wilcoxon_func(
    func_table: pd.DataFrame,
    *,
    subject_col: str,
    condition_col: str,
    reference: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired Wilcoxon over (cluster × marker) on per-sample positivity."""
    from scipy.stats import wilcoxon

    rows = []
    for (cl, mk), grp in func_table.groupby(["metacluster", "marker"], observed=True):
        wide = grp.pivot_table(index=subject_col, columns=condition_col,
                                values="pct_positive", aggfunc="mean")
        if reference not in wide.columns:
            continue
        for cond in wide.columns:
            if cond == reference:
                continue
            paired = wide[[reference, cond]].dropna()
            n_pairs = len(paired)
            if n_pairs < 3:
                rows.append({"metacluster": cl, "marker": mk,
                             "comparison": f"{cond} vs {reference}",
                             "n_pairs": n_pairs, "median_diff": np.nan,
                             "W": np.nan, "p": np.nan})
                continue
            diffs = paired[cond] - paired[reference]
            try:
                stat = wilcoxon(diffs, zero_method="wilcox")
                W, p = float(stat.statistic), float(stat.pvalue)
            except ValueError:
                W, p = np.nan, 1.0
            rows.append({"metacluster": cl, "marker": mk,
                          "comparison": f"{cond} vs {reference}",
                          "n_pairs": n_pairs,
                          "median_diff": float(diffs.median()),
                          "W": W, "p": p})

    out = pd.DataFrame(rows)
    out["q"]   = bh_correct(out["p"])
    out["sig"] = out["q"] < alpha
    return out.sort_values(["comparison", "q"]).reset_index(drop=True)


# ── output writer ───────────────────────────────────────────────────────────

def write_results(
    output_dir: str | Path,
    *,
    paired: pd.DataFrame | None = None,
    friedman: pd.DataFrame | None = None,
    paired_func: pd.DataFrame | None = None,
    prefix: str = "",
) -> dict[str, Path]:
    """Save the result tables as Excel files.

    Filenames mirror the long-pipeline conventions so downstream tooling can
    consume them similarly:

        wilcoxon_paired_<comparison>.xlsx   — one file per non-ref comparison
        friedman_conditions.xlsx
        wilcoxon_paired_func.xlsx
    """
    out: dict[str, Path] = {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if paired is not None:
        for comp, sub in paired.groupby("comparison"):
            tag = comp.replace(" ", "_").replace("/", "_")
            p = output_dir / f"{prefix}wilcoxon_paired_{tag}.xlsx"
            sub.to_excel(p, index=False)
            out[f"wilcoxon_{tag}"] = p
        # combined sheet too
        p = output_dir / f"{prefix}wilcoxon_paired_all.xlsx"
        paired.to_excel(p, index=False)
        out["wilcoxon_all"] = p

    if friedman is not None:
        p = output_dir / f"{prefix}friedman_conditions.xlsx"
        friedman.to_excel(p, index=False)
        out["friedman"] = p

    if paired_func is not None:
        p = output_dir / f"{prefix}wilcoxon_paired_func.xlsx"
        paired_func.to_excel(p, index=False)
        out["wilcoxon_func"] = p

    return out
