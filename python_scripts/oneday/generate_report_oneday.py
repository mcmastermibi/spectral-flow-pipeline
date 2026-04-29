#!/usr/bin/env python3
"""
Spectral Flow Pipeline · one-day · HTML Report Generator
=========================================================
Bundles the analysis_output_oneday/ folder into a single self-contained HTML
report (no external image references — all PNGs are base64-embedded). Designed
to be runnable standalone from CLI or invoked from the notebook's Section 14.

Usage
-----
From the notebook (preferred — picks up the active config):

    from generate_report_oneday import build_report
    build_report(cfg)

From the command line (uses paths from a config YAML):

    python generate_report_oneday.py /Volumes/LaCie/gdt/config_oneday.yaml

Output
------
    <output_dir>/CYTOSHRINK_oneday_report_<YYYY-MM-DD>.html
"""

from __future__ import annotations

import base64
import sys
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")


# ─── HTML helpers ───────────────────────────────────────────────────────────

def _b64_png(path: Path) -> str:
    """Read a PNG and return a `data:image/png;base64,...` URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _img_card(title: str, path: Path, width: str = "100%") -> str:
    if not path.exists():
        return _muted_card(title, f"Image not found: <code>{path.name}</code>")
    return f"""
<div class="card mb-3">
  <div class="card-header fw-semibold">{title}</div>
  <div class="card-body p-2 text-center">
    <img src="{_b64_png(path)}" style="width:{width};max-width:100%;border-radius:4px">
  </div>
</div>"""


def _muted_card(title: str, body: str) -> str:
    return f"""
<div class="card mb-3 border-warning-subtle">
  <div class="card-header fw-semibold text-warning-emphasis">{title}</div>
  <div class="card-body small text-muted">{body}</div>
</div>"""


def _df_table(df: pd.DataFrame | None, *, max_rows: int = 40,
              numeric_format: str = "{:.4g}") -> str:
    if df is None or len(df) == 0:
        return '<div class="text-muted small p-2">No data.</div>'

    def _fmt(x):
        if isinstance(x, float):
            return numeric_format.format(x)
        return x

    return (
        '<div class="table-responsive">'
        + df.head(max_rows).to_html(
            index=False, escape=False,
            classes="table table-sm table-hover table-striped mb-0",
            border=0, float_format=lambda x: numeric_format.format(x))
        + "</div>"
    )


def _section(title: str, body: str, sid: str = "") -> str:
    return f"""
<section id="{sid}" class="mb-5">
  <h2 class="section-title border-bottom pb-2 mb-3">{title}</h2>
  {body}
</section>"""


def _gallery(items: list[tuple[str, Path]], cols: int = 4) -> str:
    """Grid of small image cards. items = [(label, path), ...]."""
    if not items:
        return '<div class="text-muted small">No images.</div>'
    col_class = f"col-12 col-md-{12 // min(cols, 3)} col-lg-{12 // cols}"
    cards = []
    for label, p in items:
        if not p.exists():
            continue
        cards.append(f"""
<div class="{col_class} mb-3">
  <div class="card h-100">
    <div class="card-header py-1 px-2 small fw-semibold">{label}</div>
    <div class="card-body p-1">
      <img src="{_b64_png(p)}" class="img-fluid rounded">
    </div>
  </div>
</div>""")
    return f'<div class="row g-2">{"".join(cards)}</div>'


# ─── HTML shell ─────────────────────────────────────────────────────────────

_HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
<style>
  body  {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
           Roboto, Helvetica, Arial, sans-serif; }}
  .section-title {{ color:#222; font-weight:600; }}
  .meta-list dt {{ color:#666; }}
  .table-sm td, .table-sm th {{ font-size: 0.85rem; }}
  pre {{ font-size: 0.78rem; }}
  .card-header {{ background:#f8f9fa; }}
</style>
</head>
<body class="bg-white">
<div class="container-fluid px-4 py-4" style="max-width:1400px;">
"""

_TAIL = """
</div>
</body>
</html>"""


# ─── Section builders ───────────────────────────────────────────────────────

def _summary_section(cfg: dict, output_dir: Path,
                      panel: pd.DataFrame | None,
                      metadata: pd.DataFrame | None,
                      cofactors: pd.DataFrame | None,
                      friedman: pd.DataFrame | None,
                      rm_anova: pd.DataFrame | None = None) -> str:
    items = [
        ("Experiment", cfg.get("experiment_name", "—")),
        ("Date generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("FCS dir", str(cfg.get("fcs_dir", "—"))),
        ("Output dir", str(output_dir)),
        ("Subject column", cfg.get("subject_col", "—")),
        ("Condition column", cfg.get("condition_col", "—")),
        ("Reference condition", cfg.get("reference_condition", "—")),
        ("Cofactor method", cfg.get("cofactor_method", "—")),
        ("FlowSOM k", cfg.get("flowsom_n_clus", "—")),
    ]
    if metadata is not None:
        items.append(("Samples", f"{len(metadata)}"))
        items.append(("Subjects",
                      f"{metadata[cfg['subject_col']].nunique()} ({sorted(metadata[cfg['subject_col']].unique())})"))
        items.append(("Conditions",
                      f"{metadata[cfg['condition_col']].nunique()} ({sorted(metadata[cfg['condition_col']].unique())})"))
    if cofactors is not None:
        items.append(("Cofactors", f"{len(cofactors)} markers"))
    if friedman is not None and "p" in friedman.columns:
        sig = friedman[friedman["p"] < 0.05]
        items.append(("Clusters with Friedman p<0.05",
                      f"{len(sig)} / {len(friedman)}"))
    if rm_anova is not None and "p" in rm_anova.columns:
        sig = rm_anova[rm_anova["p"] < 0.05]
        items.append(("Clusters with RM-ANOVA p<0.05",
                      f"{len(sig)} / {len(rm_anova)}"))

    rows = "".join(
        f'<dt class="col-sm-4 col-lg-3">{k}</dt>'
        f'<dd class="col-sm-8 col-lg-9 mb-2">{v}</dd>' for k, v in items
    )
    return _section(
        "Summary",
        f'<dl class="row meta-list mb-0">{rows}</dl>',
        sid="summary",
    )


def _cofactor_section(output_dir: Path, cofactors: pd.DataFrame | None) -> str:
    body  = _img_card("Cofactor histogram review", output_dir / "cofactor_review.png")
    body += '<h5 class="mt-4 mb-2">Cofactor table</h5>'
    body += _df_table(cofactors, max_rows=60)
    return _section("Cofactors", body, sid="cofactors")


def _flowsom_section(output_dir: Path, freqs: pd.DataFrame | None,
                     cfg: dict) -> str:
    body = _img_card("Delta-area sweep", output_dir / "delta_area.png")
    body += _img_card("Median expression heatmap (per metacluster)",
                      output_dir / "expression_heatmap.png")
    if freqs is not None:
        # Wide cluster × sample frequency table for the report
        wide = freqs.pivot_table(
            index=cfg["filename_col"], columns="metacluster",
            values="freq", aggfunc="mean").round(4).reset_index()
        body += '<h5 class="mt-4 mb-2">Cell cluster frequencies (per sample)</h5>'
        body += _df_table(wide, max_rows=200,
                          numeric_format="{:.3%}")
    return _section("Clustering & expression", body, sid="flowsom")


def _umap_section(output_dir: Path) -> str:
    umap_dir = output_dir / "UMAP"
    if not umap_dir.is_dir():
        return _section("UMAP", _muted_card("UMAP", "No <code>UMAP/</code> folder found."))
    pngs = sorted(umap_dir.glob("umap_*.png"))
    # split into "metadata" colourings (from obs cols) and "marker" colourings
    meta_imgs, marker_imgs = [], []
    for p in pngs:
        stem = p.stem
        # marker plots are saved as umap_marker_<name>.png by Section 10
        if stem.startswith("umap_marker_"):
            marker_imgs.append((stem.replace("umap_marker_", ""), p))
        else:
            meta_imgs.append((stem.replace("umap_", ""), p))

    body  = '<h5 class="mb-2">UMAP coloured by metadata</h5>'
    body += _gallery(meta_imgs, cols=3)
    body += '<h5 class="mt-4 mb-2">UMAP coloured by marker</h5>'
    body += _gallery(marker_imgs, cols=4)
    return _section("UMAP gallery", body, sid="umap")


def _diff_section(output_dir: Path, paired: pd.DataFrame | None,
                  friedman: pd.DataFrame | None,
                  *,
                  paired_t: pd.DataFrame | None = None,
                  rm_anova: pd.DataFrame | None = None) -> str:
    diff_dir = output_dir / "differential_analysis"
    body = ""

    # ── Cluster strip plots (most useful at-a-glance) ──
    body += _img_card("Per-cluster donor frequencies — top-ranked clusters",
                       diff_dir / "cluster_strips_top.png")
    body += _img_card("Per-cluster donor frequencies — all clusters",
                       diff_dir / "cluster_strips_all.png")

    # ── Trajectories (line plots) ──
    body += _img_card("Per-donor trajectories — top clusters",
                       diff_dir / "trajectories_top_clusters.png")

    # ── Significance overview ──
    body += '<h5 class="mt-4 mb-2">Significance overview</h5>'
    body += '<div class="row g-2">'
    for label, fname in (
        ("Friedman omnibus",    "significance_friedman.png"),
        ("RM-ANOVA omnibus",    "significance_rm_anova.png"),
        ("Paired Wilcoxon",     "significance_wilcoxon.png"),
        ("Paired t-test",       "significance_ttest.png"),
    ):
        p = diff_dir / fname
        if p.exists():
            body += f"""
<div class="col-12 col-lg-6 mb-3">
  <div class="card h-100">
    <div class="card-header py-1 px-2 small fw-semibold">{label}</div>
    <div class="card-body p-1 text-center">
      <img src="{_b64_png(p)}" class="img-fluid rounded">
    </div>
  </div>
</div>"""
    body += '</div>'

    # ── Omnibus tables: Friedman + RM-ANOVA side-by-side ──
    if friedman is not None or rm_anova is not None:
        body += '<h5 class="mt-4 mb-2">Omnibus tests across conditions (paired by subject)</h5>'
        body += '<div class="row g-3">'
        if friedman is not None:
            body += '<div class="col-12 col-xl-6"><strong>Friedman</strong>'
            body += _df_table(friedman.head(40), numeric_format="{:.3g}")
            body += '</div>'
        if rm_anova is not None:
            body += '<div class="col-12 col-xl-6"><strong>RM-ANOVA</strong>'
            body += _df_table(rm_anova.head(40), numeric_format="{:.3g}")
            body += '</div>'
        body += '</div>'

    # ── Paired tables: Wilcoxon + t-test side-by-side per comparison ──
    if paired is not None or paired_t is not None:
        body += '<h5 class="mt-4 mb-2">Paired tests vs reference</h5>'
        comparisons = set()
        if paired   is not None: comparisons.update(paired["comparison"].unique())
        if paired_t is not None: comparisons.update(paired_t["comparison"].unique())
        for comp in sorted(comparisons):
            body += f'<div class="mt-3"><strong>{comp}</strong></div>'
            body += '<div class="row g-3">'
            if paired is not None:
                w = paired[paired["comparison"] == comp].sort_values("q").head(20)
                body += '<div class="col-12 col-xl-6"><span class="text-muted small">Wilcoxon</span>'
                body += _df_table(w, numeric_format="{:.3g}")
                body += '</div>'
            if paired_t is not None:
                t = paired_t[paired_t["comparison"] == comp].sort_values("q").head(20)
                body += '<div class="col-12 col-xl-6"><span class="text-muted small">t-test</span>'
                body += _df_table(t, numeric_format="{:.3g}")
                body += '</div>'
            body += '</div>'

    return _section("Differential analysis", body, sid="differential")


def _annotation_section(output_dir: Path) -> str:
    p = output_dir / "cluster_annotations.csv"
    if not p.exists():
        return ""
    df = pd.read_csv(p)
    return _section(
        "Cluster annotations",
        _df_table(df, max_rows=200, numeric_format="{:.0f}"),
        sid="annotations",
    )


# ─── Top-level builder ──────────────────────────────────────────────────────

def build_report(cfg: dict, *, output_path: Path | None = None) -> Path:
    """Build the HTML report for one experiment's analysis_output folder.

    `cfg` is the loaded oneday config dict (from io_oneday.load_config).
    Returns the path of the written report.
    """
    # Lazy imports so this module can be imported without anndata being available
    from io_oneday import load_panel, load_metadata, load_cofactors  # type: ignore

    output_dir = Path(cfg["output_dir"])
    if output_path is None:
        date_tag = datetime.now().strftime("%Y-%m-%d")
        exp = cfg.get("experiment_name", "experiment")
        output_path = output_dir / f"{exp}_oneday_report_{date_tag}.html"

    # Try to load all the supporting tables — each is optional, missing pieces
    # become 'no data' cards rather than errors.
    panel    = _safe(load_panel, cfg)
    metadata = _safe(load_metadata, cfg)
    cofactors = _safe(load_cofactors, cfg, panel)
    friedman = _safe_excel(output_dir / "differential_analysis"
                            / "friedman_conditions.xlsx")
    paired   = _safe_excel(output_dir / "differential_analysis"
                            / "wilcoxon_paired_all.xlsx")
    paired_t = _safe_excel(output_dir / "differential_analysis"
                            / "ttest_paired_all.xlsx")
    rm_anova = _safe_excel(output_dir / "differential_analysis"
                            / "rm_anova_conditions.xlsx")
    freqs    = _safe_excel(output_dir / "cell_cluster_frequencies.xlsx")
    if freqs is not None and "metacluster" not in freqs.columns:
        # We exported wide; pivot back to long for the section helper
        id_cols = [c for c in freqs.columns
                    if c in (cfg.get("subject_col"), cfg.get("condition_col"),
                             cfg.get("filename_col"))]
        cluster_cols = [c for c in freqs.columns if c not in id_cols]
        freqs = freqs.melt(id_vars=id_cols, value_vars=cluster_cols,
                            var_name="metacluster", value_name="freq")

    # ── compose
    title = (f"Spectral Flow Pipeline · one-day · "
             f"{cfg.get('experiment_name', 'experiment')} "
             f"({datetime.now().strftime('%Y-%m-%d')})")
    body = ""
    body += f"<h1 class='mb-1'>{title}</h1>"
    body += "<p class='text-muted'>Single-acquisition spectral flow analysis report.</p>\n"
    body += _summary_section(cfg, output_dir, panel, metadata, cofactors,
                              friedman, rm_anova)
    body += _cofactor_section(output_dir, cofactors)
    body += _flowsom_section(output_dir, freqs, cfg)
    body += _umap_section(output_dir)
    body += _diff_section(output_dir, paired, friedman,
                            paired_t=paired_t, rm_anova=rm_anova)
    body += _annotation_section(output_dir)

    html = _HEAD.format(title=title) + body + _TAIL
    output_path.write_text(html, encoding="utf-8")
    print(f"Wrote {output_path}  ({output_path.stat().st_size/1e6:.2f} MB)")
    return output_path


def _safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        warnings.warn(f"[oneday/report] {fn.__name__}: {e}")
        return None


def _safe_excel(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_excel(path)
    except Exception as e:
        warnings.warn(f"[oneday/report] could not read {path}: {e}")
        return None


# ─── CLI ────────────────────────────────────────────────────────────────────

def _main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("Usage: python generate_report_oneday.py <config_oneday.yaml>",
              file=sys.stderr)
        return 1

    here = Path(__file__).parent.resolve()
    sys.path.insert(0, str(here))
    from io_oneday import load_config  # type: ignore

    cfg = load_config(argv[0])
    build_report(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
