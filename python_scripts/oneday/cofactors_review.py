"""
cofactors_review.py
===================
Marker-grid histogram plots for confirming / adjusting per-channel arcsinh
cofactors in the CYTOSHRINK oneday pipeline.

The intended workflow is iterative:

    1. estimate_cofactors() writes cofactors.csv  (flowVS or python backend)
    2. review_cofactors()  renders one histogram panel per marker, showing
       asinh(x / cofactor) overlaid across files, with the current cofactor
       annotated and a vertical line at zero
    3. user opens cofactors.csv and edits any cofactors that look off (e.g.
       negative population not centred at zero, positive population merged
       into the negative, dim/bright populations not resolved)
    4. re-run review_cofactors()  →  iterate until the user is happy
    5. apply_cofactors()  →  arcsinh transform on the AnnData

Public API
----------
review_cofactors(adata, cofactors, output_dir, *, output_name='cofactor_review',
                 per_row=4, n_bins=200, alpha=0.35, save_png=True,
                 save_html=False) -> dict[str, Path]

apply_cofactors(adata, cofactors) -> AnnData
    Returns a new AnnData (or modifies layers) with X = asinh(X / cofactor).
    Original raw values remain available in adata.layers['counts'].
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ── apply transform ─────────────────────────────────────────────────────────

def apply_cofactors(adata, cofactors: pd.DataFrame, *,
                    layer_in: str = "counts", layer_out: str | None = None) -> "anndata.AnnData":
    """In-place arcsinh transform of `adata.X` using per-channel cofactors.

    The raw values are preserved in adata.layers['counts'] (added on first call
    if not already present) so multiple cofactor revisions can be applied
    without reloading from FCS.

    Parameters
    ----------
    adata     AnnData with adata.var_names containing every target in
              cofactors['target']
    cofactors canonical-schema DataFrame (must have 'target' and 'cofactor')
    layer_in  name of the layer to transform from (default 'counts'); the
              first call records the current adata.X here if missing.
    layer_out if not None, write the transformed values to this layer instead
              of adata.X. Useful for side-by-side comparisons.

    Returns
    -------
    The same AnnData (modified in place).
    """
    if layer_in not in adata.layers:
        adata.layers[layer_in] = adata.X.copy()

    raw = adata.layers[layer_in]
    transformed = raw.copy().astype(np.float32)

    by_target = cofactors.set_index("target")["cofactor"].to_dict()
    missing = [t for t in adata.var_names if t not in by_target]
    if missing:
        import warnings
        warnings.warn(f"[oneday/cofactors] no cofactor for: {missing} — left untransformed",
                      stacklevel=2)

    for target, c in by_target.items():
        if target not in adata.var_names:
            continue
        col = adata.var_names.get_loc(target)
        if c is None or not np.isfinite(c) or c <= 0:
            continue
        transformed[:, col] = np.arcsinh(raw[:, col] / float(c))

    if layer_out is None:
        adata.X = transformed
    else:
        adata.layers[layer_out] = transformed
    return adata


# ── review plot ─────────────────────────────────────────────────────────────

def review_cofactors(
    adata,
    cofactors: pd.DataFrame,
    output_dir: str | Path,
    *,
    output_name: str = "cofactor_review",
    per_row: int = 4,
    n_bins: int = 200,
    alpha: float = 0.35,
    figsize_per_panel: tuple[float, float] = (3.6, 2.4),
    save_png: bool = True,
    save_html: bool = False,
    color_by: str = "filename",
    show_inline: bool = True,
) -> dict[str, Path]:
    """Render one histogram per marker (asinh-transformed) overlaid by file.

    Each subplot shows:
      - kernel-density-ish histogram per file (one curve per file, semi-transparent)
      - vertical line at x=0 (== input value of `cofactor` in linear space)
      - cofactor value and source annotated in the corner
      - flagged title if the negative-population peak is far from zero

    Parameters
    ----------
    adata        AnnData (with adata.X = asinh-transformed values; if X looks
                 raw — i.e. max value > 50 — apply_cofactors is called first)
    cofactors    canonical-schema DataFrame
    output_dir   directory for the saved figure(s)
    output_name  basename without extension (e.g. 'cofactor_review' →
                 'cofactor_review.png' / '.html')
    per_row      panels per row in the grid
    n_bins       histogram bins per panel
    alpha        per-file curve transparency
    figsize_per_panel  (w, h) inches per subplot
    save_png     save matplotlib PNG
    save_html    save Plotly interactive HTML (slower; one trace per file × marker)
    color_by     adata.obs column to colour curves by (default 'filename')
    show_inline  if True and matplotlib is in inline mode, display the figure

    Returns
    -------
    dict of {format: Path} for each artefact written.
    """
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    # if X still looks linear, apply the cofactors first (non-destructive: write
    # to a 'transformed' layer and use that for plotting, leave X alone)
    sample = adata.X[:: max(1, len(adata) // 10000)]
    if np.nanmax(sample) > 50:  # arcsinh-stabilised data is bounded ~[-7, 8]
        apply_cofactors(adata, cofactors, layer_out="_review_tf")
        X = adata.layers["_review_tf"]
    else:
        X = adata.X

    grouping = adata.obs[color_by].astype(str).to_numpy() if color_by in adata.obs.columns \
               else np.array(["all"] * len(adata))
    groups = sorted(set(grouping))

    # only plot markers that have a cofactor (others are uninformative anyway)
    cof_by_target = cofactors.set_index("target").to_dict("index")
    plot_targets = [t for t in adata.var_names if t in cof_by_target]
    if not plot_targets:
        raise ValueError("no markers in adata.var_names have a cofactor")

    n = len(plot_targets)
    n_cols = per_row
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(figsize_per_panel[0] * n_cols, figsize_per_panel[1] * n_rows),
        squeeze=False,
    )
    axes_flat = axes.flatten()

    # palette
    cmap = plt.get_cmap("tab20" if len(groups) <= 20 else "viridis")

    for i, target in enumerate(plot_targets):
        ax = axes_flat[i]
        col = adata.var_names.get_loc(target)
        info = cof_by_target[target]
        c    = info.get("cofactor")
        src  = info.get("source", "")

        # global x-range so per-file densities are comparable
        v = X[:, col]
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            ax.set_visible(False); continue
        lo, hi = np.percentile(finite, [0.5, 99.5])
        edges = np.linspace(lo, hi, n_bins + 1)

        for gi, g in enumerate(groups):
            mask = grouping == g
            if not mask.any():
                continue
            ax.hist(v[mask], bins=edges, density=True, histtype="step",
                    alpha=alpha, linewidth=1.0, color=cmap(gi % cmap.N),
                    label=g if i == 0 else None)

        ax.axvline(0, color="k", linewidth=0.7, linestyle="--", alpha=0.6)
        ax.set_title(target, fontsize=10, pad=2)

        # flag suspicious cofactors: negative peak should sit at x≈0 in asinh space
        # heuristic — find mode of bottom 30% of events (likely the negatives)
        neg_pop = finite[finite < np.percentile(finite, 50)]
        if neg_pop.size > 100:
            kde_x, kde_y = _quick_mode(neg_pop)
            mode_x = kde_x[np.argmax(kde_y)] if len(kde_y) else 0.0
            flag = abs(mode_x) > 0.5
        else:
            flag = False

        annot_color = "tab:red" if flag else "tab:gray"
        ax.text(0.02, 0.96,
                f"c = {int(c) if c and c == int(c) else c}\n{src}",
                transform=ax.transAxes, fontsize=7,
                va="top", ha="left", color=annot_color,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
        ax.tick_params(axis="both", which="both", labelsize=7, length=2)

    # hide unused subplots
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    # one legend on the figure
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center",
                   ncol=min(len(labels), 6),
                   fontsize=7, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Cofactor review — asinh(x / cofactor) per file", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))

    if save_png:
        png_path = output_dir / f"{output_name}.png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        out["png"] = png_path
    if save_html:
        out["html"] = _save_plotly(adata, X, plot_targets, cofactors, grouping,
                                    output_dir / f"{output_name}.html",
                                    n_bins=n_bins, per_row=per_row)

    if show_inline:
        plt.show()
    else:
        plt.close(fig)

    return out


def _quick_mode(x: np.ndarray, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Cheap KDE-ish: histogram with a smoothed count, return centres + density."""
    if x.size == 0:
        return np.array([]), np.array([])
    h, edges = np.histogram(x, bins=n, density=True)
    centres = 0.5 * (edges[:-1] + edges[1:])
    # 3-bin moving average for a poor-man's smoother
    kernel = np.ones(3) / 3.0
    smooth = np.convolve(h, kernel, mode="same")
    return centres, smooth


def _save_plotly(adata, X, targets, cofactors, grouping, html_path,
                 *, n_bins=200, per_row=4) -> Path:
    """Build an interactive HTML version of the same grid via Plotly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n = len(targets)
    n_cols = per_row
    n_rows = math.ceil(n / n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=targets,
                        horizontal_spacing=0.04, vertical_spacing=0.06)

    cof_by_target = cofactors.set_index("target").to_dict("index")
    groups = sorted(set(grouping))

    for i, target in enumerate(targets):
        col = adata.var_names.get_loc(target)
        v = X[:, col]
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            continue
        lo, hi = np.percentile(finite, [0.5, 99.5])
        edges = np.linspace(lo, hi, n_bins + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        for g in groups:
            mask = grouping == g
            if not mask.any():
                continue
            counts, _ = np.histogram(v[mask], bins=edges, density=True)
            fig.add_trace(
                go.Scatter(x=centres, y=counts, name=g, mode="lines",
                            opacity=0.5, line=dict(width=1),
                            showlegend=(i == 0)),
                row=i // n_cols + 1, col=i % n_cols + 1,
            )
        c = cof_by_target[target].get("cofactor")
        src = cof_by_target[target].get("source", "")
        fig.add_annotation(text=f"c={int(c) if c and c == int(c) else c} ({src})",
                            row=i // n_cols + 1, col=i % n_cols + 1,
                            xref="x domain", yref="y domain",
                            x=0.02, y=0.95, showarrow=False,
                            font=dict(size=9))

    fig.update_layout(
        title="Cofactor review (interactive)",
        height=180 * n_rows, width=240 * n_cols,
        margin=dict(t=40, b=20, l=20, r=20),
    )
    fig.write_html(html_path, include_plotlyjs="cdn")
    return html_path
