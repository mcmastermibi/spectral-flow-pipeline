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
import warnings
from typing import Iterable

import numpy as np
import pandas as pd


def _warn_diff(msg: str) -> None:
    warnings.warn(f"[oneday/differential] {msg}", stacklevel=2)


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


# ── Paired t-test (parametric counterpart to paired Wilcoxon) ──────────────

def paired_t_vs_reference(
    freqs: pd.DataFrame,
    *,
    subject_col: str,
    condition_col: str,
    reference: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired Student's t-test: each non-reference condition vs `reference`.

    Parametric counterpart to paired_wilcoxon_vs_reference. Use when you want
    a continuous p-value (Wilcoxon at n=3 is floor-bound at p≈0.25). Assumes
    the within-donor differences are roughly normally distributed — a strong
    assumption that *cannot be empirically verified* at small n. Always
    report alongside the Wilcoxon equivalent.

    Output schema
    -------------
    metacluster | comparison | n_pairs | mean_diff | sd_diff | t | df | p | q | sig
    """
    from scipy.stats import ttest_rel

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
            if n_pairs < 2:
                rows.append({"metacluster": cl,
                              "comparison": f"{cond} vs {reference}",
                              "n_pairs": n_pairs,
                              "mean_diff": np.nan, "sd_diff": np.nan,
                              "t": np.nan, "df": n_pairs - 1, "p": np.nan})
                continue
            diffs = paired[cond] - paired[reference]
            try:
                stat = ttest_rel(paired[cond], paired[reference])
                t, p = float(stat.statistic), float(stat.pvalue)
            except Exception:
                t, p = np.nan, np.nan
            rows.append({"metacluster": cl,
                          "comparison": f"{cond} vs {reference}",
                          "n_pairs": n_pairs,
                          "mean_diff": float(diffs.mean()),
                          "sd_diff": float(diffs.std(ddof=1)),
                          "t": t, "df": n_pairs - 1, "p": p})

    out = pd.DataFrame(rows)
    out["q"]   = bh_correct(out["p"])
    out["sig"] = out["q"] < alpha
    return out.sort_values(["comparison", "q"]).reset_index(drop=True)


# ── Repeated-measures ANOVA (parametric counterpart to Friedman) ────────────

def rm_anova_across_conditions(
    freqs: pd.DataFrame,
    *,
    subject_col: str,
    condition_col: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Repeated-measures ANOVA across all conditions, paired by subject.

    Parametric counterpart to friedman_across_conditions. Uses pingouin if
    available, otherwise falls back to a manual two-way (subject + condition)
    decomposition. Output schema mirrors the Friedman table for easy joining.

    Output schema
    -------------
    metacluster | n_subjects | k_conditions | F | df1 | df2 | p | eta2 | q | sig
    """
    try:
        import pingouin as pg
        _have_pingouin = True
    except ImportError:
        _have_pingouin = False

    wide = _wide(freqs, subject_col=subject_col, condition_col=condition_col)
    cluster_cols = [c for c in wide.columns if c not in (subject_col, condition_col)]

    rows = []
    for cl in cluster_cols:
        m = (wide.pivot(index=subject_col, columns=condition_col, values=cl)
                 .dropna(axis=0))
        n, k = m.shape
        if n < 3 or k < 3:
            rows.append({"metacluster": cl, "n_subjects": n, "k_conditions": k,
                          "F": np.nan, "df1": k - 1, "df2": (n - 1) * (k - 1),
                          "p": np.nan, "eta2": np.nan})
            continue

        F = p = eta2 = np.nan
        df1, df2 = k - 1, (n - 1) * (k - 1)

        if _have_pingouin:
            long = m.reset_index().melt(id_vars=subject_col,
                                          var_name=condition_col,
                                          value_name="freq")
            try:
                res = pg.rm_anova(data=long, dv="freq",
                                   within=condition_col, subject=subject_col,
                                   detailed=False)
                # API hop: 'p-unc' on older pingouin, 'p-GG-corr' on newer
                p_col_name = "p-unc" if "p-unc" in res.columns else (
                    "p-GG-corr" if "p-GG-corr" in res.columns else "p"
                )
                eta2_col = next((c for c in ("ng2", "np2", "n2")
                                  if c in res.columns), None)
                F   = float(res.iloc[0]["F"])
                p   = float(res.iloc[0][p_col_name])
                df1 = float(res.iloc[0].get("ddof1", df1))
                df2 = float(res.iloc[0].get("ddof2", df2))
                eta2 = float(res.iloc[0][eta2_col]) if eta2_col else np.nan
            except Exception as e:
                # log the first failure once, so we know if pingouin is broken
                if not hasattr(rm_anova_across_conditions, "_warned"):
                    _warn_diff(f"pingouin.rm_anova raised {type(e).__name__}: {e}; "
                               f"falling back to manual RM-ANOVA")
                    rm_anova_across_conditions._warned = True

        if not np.isfinite(p):
            # manual one-way RM-ANOVA: SS_total = SS_subj + SS_cond + SS_err
            grand = m.values.mean()
            ss_total = ((m.values - grand) ** 2).sum()
            ss_subj  = k * ((m.mean(axis=1) - grand) ** 2).sum()
            ss_cond  = n * ((m.mean(axis=0) - grand) ** 2).sum()
            ss_err   = ss_total - ss_subj - ss_cond
            ms_cond = ss_cond / df1 if df1 > 0 else np.nan
            ms_err  = ss_err  / df2 if df2 > 0 else np.nan
            F = ms_cond / ms_err if ms_err and ms_err > 0 else np.nan
            from scipy.stats import f as f_dist
            p = float(1 - f_dist.cdf(F, df1, df2)) if np.isfinite(F) else np.nan
            eta2 = ss_cond / ss_total if ss_total > 0 else np.nan

        rows.append({"metacluster": cl, "n_subjects": n, "k_conditions": k,
                      "F": F, "df1": df1, "df2": df2, "p": p, "eta2": eta2})

    out = pd.DataFrame(rows)
    out["q"]   = bh_correct(out["p"])
    out["sig"] = out["q"] < alpha
    return out.sort_values("q").reset_index(drop=True)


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


# ── significance plots ──────────────────────────────────────────────────────

def plot_omnibus_significance(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str | None = None,
    p_col: str = "p",
    q_col: str = "q",
    cluster_col: str = "metacluster",
    effect_col: str | None = None,    # e.g. 'eta2' for RM-ANOVA, 'chi2' for Friedman
    p_thresholds: tuple[float, ...] = (0.05, 0.10),
    figsize: tuple[float, float] | None = None,
):
    """Lollipop plot of -log10(p) per cluster, sorted by significance.

    Designed for omnibus tests (Friedman, RM-ANOVA): each cluster gets one
    dot whose y-axis position = -log10(p). Dots are coloured by q-value
    bucket (sig < 0.05, trending < 0.10, ns >= 0.10). Optional `effect_col`
    sets dot size proportional to effect magnitude.

    Returns the saved file path.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    work = df.dropna(subset=[p_col]).copy()
    if work.empty:
        raise ValueError(f"no rows with finite {p_col}")
    work["neglogp"] = -np.log10(work[p_col].clip(lower=1e-300))
    work = work.sort_values("neglogp", ascending=True).reset_index(drop=True)

    def _bucket(qv):
        if pd.isna(qv): return "ns"
        if qv < 0.05:   return "sig"
        if qv < 0.10:   return "trend"
        return "ns"

    work["bucket"] = work[q_col].map(_bucket) if q_col in work.columns \
                     else work[p_col].map(_bucket)
    palette = {"sig": "#d62728", "trend": "#ff9800", "ns": "#888888"}

    if effect_col and effect_col in work.columns:
        eff = work[effect_col].fillna(0).astype(float).abs()
        sizes = 60 + 240 * (eff - eff.min()) / max(eff.max() - eff.min(), 1e-9)
    else:
        sizes = pd.Series([100] * len(work))

    if figsize is None:
        figsize = (max(5, 0.34 * len(work)), 4.5)
    fig, ax = plt.subplots(figsize=figsize)

    for i, row in work.iterrows():
        ax.plot([i, i], [0, row["neglogp"]], color=palette[row["bucket"]],
                alpha=0.55, linewidth=1.5, zorder=1)
        ax.scatter(i, row["neglogp"], s=sizes.iloc[i],
                    color=palette[row["bucket"]], edgecolors="white",
                    linewidth=0.8, zorder=2)

    # threshold lines
    for thr in p_thresholds:
        ax.axhline(-np.log10(thr), linestyle="--", linewidth=0.8,
                    color="#444", alpha=0.6)
        ax.text(len(work) - 0.5, -np.log10(thr), f"  p={thr}",
                va="center", ha="left", fontsize=7, color="#444")

    ax.set_xticks(range(len(work)))
    ax.set_xticklabels(work[cluster_col].astype(str), rotation=45, ha="right",
                        fontsize=8)
    ax.set_ylabel("−log₁₀(p)")
    ax.set_xlabel("metacluster")
    ax.set_title(title or "Cluster significance", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.3)

    # tiny legend
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c,
                            markersize=8, label=lbl)
                for lbl, c in [("q < 0.05", palette["sig"]),
                                ("q < 0.10", palette["trend"]),
                                ("ns",       palette["ns"])]]
    ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_paired_significance(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str | None = None,
    p_col: str = "p",
    q_col: str = "q",
    cluster_col: str = "metacluster",
    effect_col: str = "median_diff",   # 'mean_diff' for t-test
    comparison_col: str = "comparison",
    p_thresholds: tuple[float, ...] = (0.05, 0.10),
):
    """Volcano-style plot for paired tests (Wilcoxon or t-test).

    One subplot per comparison. x = effect size (median_diff or mean_diff),
    y = -log10(p), point colour = q-bucket. Each cluster is annotated by id.

    Returns the saved file path.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    work = df.dropna(subset=[p_col, effect_col]).copy()
    if work.empty:
        raise ValueError(f"no rows with finite {p_col} / {effect_col}")
    work["neglogp"] = -np.log10(work[p_col].clip(lower=1e-300))

    comparisons = sorted(work[comparison_col].unique())
    n = len(comparisons)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    palette = {"sig": "#d62728", "trend": "#ff9800", "ns": "#888888"}
    for ax, comp in zip(axes, comparisons):
        sub = work[work[comparison_col] == comp].copy()
        sub["bucket"] = (sub[q_col] if q_col in sub.columns
                          else sub[p_col]).map(
            lambda v: "sig" if v < 0.05 else "trend" if v < 0.10 else "ns"
        )
        for bucket in ("ns", "trend", "sig"):
            mask = sub["bucket"] == bucket
            if not mask.any(): continue
            ax.scatter(sub.loc[mask, effect_col], sub.loc[mask, "neglogp"],
                        s=80, c=palette[bucket], edgecolors="white",
                        linewidth=0.8, alpha=0.85, label=None)
        # cluster labels for points above the lowest threshold
        thresh_y = -np.log10(max(p_thresholds))
        for _, row in sub.iterrows():
            if row["neglogp"] >= thresh_y:
                ax.text(row[effect_col], row["neglogp"] + 0.05,
                        str(row[cluster_col]), fontsize=7, ha="center",
                        va="bottom")
        ax.axvline(0, color="#444", linewidth=0.7, alpha=0.6)
        for thr in p_thresholds:
            ax.axhline(-np.log10(thr), linestyle="--", linewidth=0.8,
                        color="#444", alpha=0.6)
        ax.set(title=comp, xlabel=effect_col, ylabel="−log₁₀(p)")
        ax.grid(True, linestyle=":", alpha=0.3)

    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c,
                            markersize=8, label=lbl)
                for lbl, c in [("q < 0.05", palette["sig"]),
                                ("q < 0.10", palette["trend"]),
                                ("ns",       palette["ns"])]]
    axes[0].legend(handles=handles, loc="upper left", fontsize=7, frameon=False)

    fig.suptitle(title or "Paired-test significance per comparison", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ── per-cluster strip + median ± SEM plot ───────────────────────────────────

def plot_cluster_strips(
    freqs: pd.DataFrame,
    output_path: str | Path,
    *,
    subject_col: str,
    condition_col: str,
    reference_condition: str,
    cluster_col: str = "metacluster",
    value_col: str = "freq",
    clusters: list | None = None,    # subset; None = all
    title: str | None = None,
    per_row: int = 4,
    panel_size: tuple[float, float] = (2.6, 2.8),
    show_violin: bool = False,
    error_kind: str = "sem",          # 'sem' | 'sd' | 'minmax'
    show_p: pd.DataFrame | None = None,  # optional df with metacluster + p column
):
    """Per-cluster strip plot: dots = subjects (biological reps), bars =
    median ± SEM across subjects. Reference condition is shown first in
    black; other conditions get a tab10 colour each.

    Parameters
    ----------
    freqs                long-format frequency table from make_frequency_table
    output_path          where to save the PNG
    subject_col          column with subject (donor) IDs
    condition_col        column with condition labels
    reference_condition  e.g. 'DMSO' — drawn in black, on the left
    cluster_col          column with cluster labels
    value_col            'freq' for proportions, 'pct_positive' for functional
    clusters             optional list of cluster ids to plot (default: all)
    per_row              panels per row in the grid
    show_violin          if True, draw a thin violin behind the strips (only
                         meaningful with n >= 5; misleading at n=3)
    error_kind           'sem' (default), 'sd', or 'minmax'
    show_p               optional DataFrame with `metacluster` and `p` columns
                         (e.g. friedman or rm_anova) to annotate panels
    """
    import math
    import matplotlib.pyplot as plt
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if clusters is None:
        clusters = sorted(freqs[cluster_col].astype(str).unique(),
                           key=lambda x: int(x) if x.isdigit() else x)
    clusters = [str(c) for c in clusters]

    # condition order: reference first
    conds_all = sorted(freqs[condition_col].unique())
    if reference_condition not in conds_all:
        raise ValueError(f"reference {reference_condition!r} not found "
                          f"in {condition_col} column. Have: {conds_all}")
    conds = [reference_condition] + [c for c in conds_all if c != reference_condition]
    cond_x = {c: i for i, c in enumerate(conds)}

    # palette: ref = black, drugs = tab10
    cmap = plt.get_cmap("tab10")
    colours = {reference_condition: "black"}
    for i, c in enumerate(conds[1:]):
        colours[c] = cmap(i % 10)

    n = len(clusters)
    n_cols = min(per_row, n)
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(panel_size[0] * n_cols,
                                       panel_size[1] * n_rows),
                              squeeze=False)
    axes_flat = axes.flatten()

    p_lookup = (show_p.set_index(cluster_col)["p"].to_dict()
                if show_p is not None and "p" in show_p.columns else None)

    rng = np.random.default_rng(0)
    JITTER = 0.08

    for i, cl in enumerate(clusters):
        ax = axes_flat[i]
        sub = freqs[freqs[cluster_col].astype(str) == cl]
        if sub.empty:
            ax.set_visible(False); continue

        for cond in conds:
            cs = sub[sub[condition_col] == cond][value_col].dropna().to_numpy()
            x = cond_x[cond]
            color = colours[cond]
            if cs.size == 0:
                continue

            if show_violin and cs.size >= 5:
                v = ax.violinplot(cs, positions=[x], widths=0.7,
                                   showmeans=False, showmedians=False,
                                   showextrema=False)
                for body in v["bodies"]:
                    body.set_facecolor(color)
                    body.set_alpha(0.18)

            # jittered dots — one per subject
            jitter = rng.uniform(-JITTER, JITTER, size=cs.size)
            ax.scatter(x + jitter, cs, s=42, color=color,
                        edgecolors="white", linewidth=0.6, zorder=3)

            # median ± error bar (in black for visibility, fat marker)
            med = float(np.median(cs))
            if error_kind == "sd":
                err = float(np.std(cs, ddof=1)) if cs.size > 1 else 0.0
                lo, hi = med - err, med + err
            elif error_kind == "minmax":
                lo, hi = float(cs.min()), float(cs.max())
            else:  # sem
                err = float(np.std(cs, ddof=1) / np.sqrt(cs.size)) if cs.size > 1 else 0.0
                lo, hi = med - err, med + err

            ax.plot([x - 0.18, x + 0.18], [med, med],
                    color="black", linewidth=2.2, zorder=4)
            ax.plot([x, x], [lo, hi], color="black", linewidth=1.0, zorder=4)
            ax.plot([x - 0.08, x + 0.08], [lo, lo], color="black",
                    linewidth=1.0, zorder=4)
            ax.plot([x - 0.08, x + 0.08], [hi, hi], color="black",
                    linewidth=1.0, zorder=4)

        ax.set_xticks(list(cond_x.values()))
        ax.set_xticklabels(list(cond_x.keys()), rotation=30, ha="right",
                            fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        title_str = f"mc {cl}"
        if p_lookup is not None and cl in p_lookup:
            pv = p_lookup[cl]
            if pd.notna(pv):
                title_str += f"   p={pv:.3g}"
        ax.set_title(title_str, fontsize=9)
        ax.grid(True, axis="y", linestyle=":", alpha=0.3)
        # set y-min to 0 so frequencies don't look misleading
        y_max = sub[value_col].max() * 1.1
        ax.set_ylim(0, y_max)

    # hide unused subplots
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(title or f"Cluster {value_col} per condition (median ± {error_kind.upper()})",
                  fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ── output writer ───────────────────────────────────────────────────────────

def write_results(
    output_dir: str | Path,
    *,
    paired: pd.DataFrame | None = None,
    friedman: pd.DataFrame | None = None,
    paired_func: pd.DataFrame | None = None,
    paired_t: pd.DataFrame | None = None,
    rm_anova: pd.DataFrame | None = None,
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

    if paired_t is not None:
        for comp, sub in paired_t.groupby("comparison"):
            tag = comp.replace(" ", "_").replace("/", "_")
            p = output_dir / f"{prefix}ttest_paired_{tag}.xlsx"
            sub.to_excel(p, index=False)
            out[f"ttest_{tag}"] = p
        p = output_dir / f"{prefix}ttest_paired_all.xlsx"
        paired_t.to_excel(p, index=False)
        out["ttest_all"] = p

    if rm_anova is not None:
        p = output_dir / f"{prefix}rm_anova_conditions.xlsx"
        rm_anova.to_excel(p, index=False)
        out["rm_anova"] = p

    return out
