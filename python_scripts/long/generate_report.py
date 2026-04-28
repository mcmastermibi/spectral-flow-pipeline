#!/usr/bin/env python3
"""
Spectral Flow Pipeline · long · HTML Report Generator  (Section 15)
====================================================================
Reads saved analysis outputs and generates a self-contained interactive HTML
report with embedded images, Plotly charts, and summary tables.

Run from the notebook (Section 15) or directly:
    python python_scripts/long/generate_report.py
"""

from pathlib import Path
from datetime import datetime
import base64, warnings, sys
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
_here       = Path(__file__).parent
OUTPUT_DIR  = _here.parent.parent / "analysis_output"   # python_scripts/long/ → repo root
DIFF_DIR    = OUTPUT_DIR / "differential_analysis"
UMAP_DIR    = OUTPUT_DIR / "UMAP"
REPORT_DATE = datetime.now().strftime("%Y-%m-%d")
REPORT_PATH = OUTPUT_DIR / f"spectral_flow_long_report_{REPORT_DATE}.html"

# ─── Display config ───────────────────────────────────────────────────────────
NON_BIO          = {"Time","SSC-H","SSC-A","FSC-H","FSC-A","SSC-B-H","SSC-B-A",
                    "Live-Dead","AF-A","CD45"}
CONDITION_ORDER  = ["BL","C2","12M","DP","Control"]
TIMEPOINTS       = ["BL","C2","12M"]
CONDITION_COLORS = {"BL":"#4C72B0","C2":"#DD8452","12M":"#55A868",
                    "DP":"#C44E52","Control":"#8172B2"}
TYPE_MARKERS_VLN = ["CD3","CD4","CD8","CD19","CD56","CD14","CD16",
                    "CD45RA","CD27","CD57","HLA-DR","NKG2A","TCRgd","CCR7"]
TYPE_MARKERS_UMAP = ["CD3","CD4","CD8","CD19","CD56","CD14","CD16",
                     "CD45RA","CD27","CD57","HLA-DR"]
MAX_VIOLIN_CELLS = 60_000
MAX_UMAP_CELLS   = 80_000

# ─── HTML helpers ─────────────────────────────────────────────────────────────
def b64_png(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

def plotly_div(fig, height=None):
    if height:
        fig.update_layout(height=height)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False,
                       config={"displayModeBar": False, "responsive": True})

def section(title, body, sid=""):
    return f"""
<section id="{sid}" class="mb-5">
  <h2 class="section-title">{title}</h2>
  {body}
</section>"""

def card(title, body):
    return f"""
<div class="card mb-3">
  <div class="card-header fw-semibold">{title}</div>
  <div class="card-body">{body}</div>
</div>"""

def img_card(title, path, width="100%"):
    p = Path(path)
    if not p.exists():
        return f'<div class="text-muted small p-2">Image not found: {p.name}</div>'
    return card(title, f'<img src="{b64_png(p)}" style="width:{width};border-radius:4px">')

def df_table(df, max_rows=40):
    if df is None or len(df) == 0:
        return '<div class="text-muted small">No data.</div>'
    return (f'<div class="table-responsive">'
            + df.head(max_rows).to_html(
                index=False,
                classes="table table-sm table-hover table-striped mb-0",
                border=0,
                float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else x)
            + '</div>')

def umap_thumb(name, label):
    p = UMAP_DIR / f"umap_{name}.png"
    if not p.exists():
        return ""
    return f"""
<div class="col-6 col-md-4 col-lg-3 mb-3">
  <div class="card h-100">
    <div class="card-header small fw-semibold py-1">{label}</div>
    <div class="card-body p-1">
      <img src="{b64_png(p)}" class="img-fluid rounded">
    </div>
  </div>
</div>"""


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading data…")
# Load in backed mode first — reads only obs/var/obsm metadata without densifying X
adata    = ad.read_h5ad(OUTPUT_DIR / "cytoshrink_final.h5ad", backed="r")
obs      = adata.obs.copy()
bio_markers = [v for v in adata.var_names if v not in NON_BIO]
var_names   = list(adata.var_names)

# UMAP coords (stored as dense array in obsm — fine to load)
umap_xy = pd.DataFrame(adata.obsm["X_umap"], columns=["UMAP1","UMAP2"],
                        index=obs.index)
obs = obs.join(umap_xy)

# Cluster labels
ann_path = OUTPUT_DIR / "cluster_annotations.csv"
ann_df   = pd.read_csv(ann_path) if ann_path.exists() else pd.DataFrame()
cl_label = (dict(zip(ann_df["metacluster"].astype(str), ann_df["annotated_cluster"]))
            if len(ann_df) else {})

def label(mc):
    return cl_label.get(str(mc), f"MC{mc}")

# Map cluster labels — convert metacluster to str first to handle Categorical dtype
obs["cluster_label"] = obs["metacluster"].astype(str).map(cl_label)
obs["cluster_label"] = obs["cluster_label"].fillna("MC" + obs["metacluster"].astype(str))

# Frequency tables
freq_df = pd.read_excel(OUTPUT_DIR / "cell_cluster_frequencies.xlsx")
freq_df["cluster_label"] = freq_df["metacluster"].astype(str).map(cl_label).fillna(
    "MC" + freq_df["metacluster"].astype(str))

func_df = pd.read_excel(OUTPUT_DIR / "functional_marker_frequencies.xlsx")
func_df["cluster_label"] = func_df["metacluster"].astype(str).map(cl_label).fillna(
    "MC" + func_df["metacluster"].astype(str))

# Differential analysis files
anova_df    = pd.read_excel(DIFF_DIR/"mixed_anova_results.xlsx")    if (DIFF_DIR/"mixed_anova_results.xlsx").exists()    else None
spearman_df = pd.read_excel(DIFF_DIR/"spearman_clinical.xlsx")      if (DIFF_DIR/"spearman_clinical.xlsx").exists()      else None
mw_df       = pd.read_excel(DIFF_DIR/"mannwhitney_pdday365.xlsx")   if (DIFF_DIR/"mannwhitney_pdday365.xlsx").exists()   else None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — COHORT SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 1: Cohort summary…")

sample_meta = obs.drop_duplicates("sample_id")
n_samples   = len(sample_meta)
n_cells     = len(obs)
n_clusters  = obs["metacluster"].nunique()
n_patients  = obs["patient_id"].nunique()

# Sample cross-tab: condition × treatment
xtab = (sample_meta
        .groupby(["condition","treatment"]).size()
        .unstack(fill_value=0)
        .reindex([c for c in CONDITION_ORDER if c in sample_meta["condition"].unique()])
        .reset_index())
xtab.columns.name = None

# Cell % per cluster bar
cells_cl = (obs.groupby("cluster_label").size()
               .sort_values(ascending=False)
               .reset_index(name="n_cells"))
cells_cl["pct"] = (cells_cl["n_cells"] / n_cells * 100).round(2)
print(f"  Clusters found: {len(cells_cl)} | top: {cells_cl['cluster_label'].iloc[0]} ({cells_cl['pct'].iloc[0]:.1f}%)")

_pal = px.colors.qualitative.Alphabet
fig_comp = go.Figure()
for i, row in cells_cl.reset_index(drop=True).iterrows():
    fig_comp.add_trace(go.Bar(
        x=[row["cluster_label"]], y=[row["pct"]],
        name=row["cluster_label"],
        marker_color=_pal[i % len(_pal)],
        showlegend=False,
        hovertemplate=f"<b>{row['cluster_label']}</b><br>{row['pct']:.2f}% of cells<extra></extra>"))
fig_comp.update_layout(
    barmode="stack",
    title="Overall cell composition by cluster",
    xaxis_title="Cluster", yaxis_title="% of all cells",
    xaxis_tickangle=-45, height=460,
    plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(showgrid=False, categoryorder="array",
               categoryarray=cells_cl["cluster_label"].tolist()),
    yaxis=dict(showgrid=True, gridcolor="#eee"))

ann_html = df_table(ann_df[["metacluster","annotated_cluster"]] if len(ann_df) else ann_df)

summary_body = f"""
<div class="row g-3 mb-3">
  <div class="col-6 col-md-3"><div class="stat-box"><div class="stat-num">{n_samples}</div><div class="stat-label">Samples</div></div></div>
  <div class="col-6 col-md-3"><div class="stat-box"><div class="stat-num">{n_cells:,}</div><div class="stat-label">Cells</div></div></div>
  <div class="col-6 col-md-3"><div class="stat-box"><div class="stat-num">{n_clusters}</div><div class="stat-label">Metaclusters</div></div></div>
  <div class="col-6 col-md-3"><div class="stat-box"><div class="stat-num">{n_patients}</div><div class="stat-label">Patients</div></div></div>
</div>
<div class="row g-3 mb-3">
  <div class="col-md-5">{card("Samples per condition × treatment", df_table(xtab))}</div>
  <div class="col-md-7">{card("Cluster annotations", ann_html)}</div>
</div>
{card("Overall cell composition", plotly_div(fig_comp, height=380))}
"""


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — UMAP GALLERY
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 2: UMAP gallery…")

# Overview panel (4 thumbnails)
overview_row = "".join([
    umap_thumb("metacluster", "By metacluster"),
    umap_thumb("condition",   "By condition"),
    umap_thumb("treatment",   "By treatment arm"),
    umap_thumb("batch",       "By batch"),
])

# Per-timepoint interactive Plotly scatter
print("  Building timepoint UMAP scatter…")

# Sample per timepoint — 4k pts each is plenty to show UMAP structure
MAX_PER_TP   = 4_000
color_seq    = px.colors.qualitative.Alphabet

# Build per-timepoint subsets with explicit Python lists (avoids pandas dtype issues in Plotly)
tp_data = {}
for tp in TIMEPOINTS:
    sub = obs[obs["condition"] == tp]
    if len(sub) > MAX_PER_TP:
        sub = sub.sample(MAX_PER_TP, random_state=42)
    tp_data[tp] = sub

all_clusters = sorted(set(cl for sub in tp_data.values() for cl in sub["cluster_label"].tolist()))
cl_colors    = {cl: color_seq[i % len(color_seq)] for i, cl in enumerate(all_clusters)}

fig_tp = make_subplots(rows=1, cols=3, subplot_titles=TIMEPOINTS,
                       horizontal_spacing=0.02)
for col_i, tp in enumerate(TIMEPOINTS, 1):
    sub = tp_data[tp]
    for cl in all_clusters:
        pts = sub[sub["cluster_label"] == cl]
        if len(pts) == 0:
            continue
        fig_tp.add_trace(
            go.Scatter(
                x=pts["UMAP1"].tolist(),
                y=pts["UMAP2"].tolist(),
                mode="markers",
                marker=dict(size=3, color=cl_colors[cl], opacity=0.65),
                name=cl,
                legendgroup=cl,
                showlegend=(col_i == 1),
                hovertemplate=f"<b>{cl}</b><extra></extra>"),
            row=1, col=col_i)
    fig_tp.update_xaxes(showticklabels=False, showgrid=False,
                        zeroline=False, title_text="", row=1, col=col_i)
    fig_tp.update_yaxes(showticklabels=False, showgrid=False,
                        zeroline=False, title_text="", row=1, col=col_i)

fig_tp.update_layout(
    height=680,
    title_text="Representative UMAPs by timepoint (coloured by cluster)",
    legend=dict(itemsizing="constant", font=dict(size=10), tracegroupgap=2,
                x=1.01, xanchor="left"),
    plot_bgcolor="white", paper_bgcolor="white")

# All marker UMAPs — discover every umap_<marker>.png in UMAP_DIR
_meta_umaps = {"batch","condition","metacluster","patient_id","sample_id","treatment"}
_all_marker_umaps = sorted(
    [p.stem.replace("umap_", "") for p in UMAP_DIR.glob("umap_*.png")
     if p.stem.replace("umap_", "") not in _meta_umaps])

# Split into type vs functional based on func_df markers
_func_marker_names = set(func_df["marker"].unique()) if len(func_df) else set()
_type_umap_names   = [m for m in _all_marker_umaps if m not in _func_marker_names]
_func_umap_names   = [m for m in _all_marker_umaps if m in _func_marker_names]

type_umap_row = "".join([umap_thumb(m, m) for m in _type_umap_names])
func_umap_row = "".join([umap_thumb(m, m) for m in _func_umap_names])
print(f"  Marker UMAPs: {len(_type_umap_names)} type, {len(_func_umap_names)} functional")

umap_body = f"""
<h5 class="mb-3">Overview</h5>
<div class="row">{overview_row}</div>
<h5 class="mb-3 mt-4">Timepoint-split (BL / C2 / 12M)</h5>
{card("Representative UMAPs — by timepoint", plotly_div(fig_tp, height=700))}
<h5 class="mb-3 mt-4">Lineage / type marker expression</h5>
<div class="row">{type_umap_row}</div>
<h5 class="mb-3 mt-4">Functional marker expression</h5>
<div class="row">{func_umap_row}</div>"""


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CLUSTER PROFILES
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 3: Cluster expression profiles…")


# ── Generate hierarchical clustering heatmap on-the-fly ──────────────────────
# Pipeline Cell 37 generates this interactively but doesn't save it.
# We recompute it here using the backed adata.
print("  Generating hierarchical type marker heatmap…")
_hier_hm_html = ""
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from io import BytesIO

    _func_markers_set = set(func_df["marker"].unique()) if len(func_df) else set()
    _type_markers_hm  = [m for m in var_names if m not in NON_BIO
                         and m not in _func_markers_set
                         and m in adata.var_names]

    # Compute per-cluster median expression (sample ≤500 cells for speed)
    _hm_rows = {}
    for _mc in sorted(obs["metacluster"].astype(str).unique(),
                      key=lambda x: int(x) if x.isdigit() else x):
        _mask   = obs["metacluster"].astype(str) == _mc
        _cl_lab = cl_label.get(_mc, f"MC{_mc}")
        _idx    = obs.index[_mask].tolist()
        if len(_idx) == 0:
            continue
        if len(_idx) > 500:
            _idx = pd.Series(_idx).sample(500, random_state=42).tolist()
        _X = adata[_idx, _type_markers_hm].X
        if hasattr(_X, "toarray"):
            _X = _X.toarray()
        _hm_rows[_cl_lab] = np.median(_X, axis=0)

    _hm_df = pd.DataFrame(_hm_rows, index=_type_markers_hm).T
    _hm_sc = (_hm_df - _hm_df.min()) / (_hm_df.max() - _hm_df.min() + 1e-8)

    _g = sns.clustermap(
        _hm_sc, cmap="RdBu_r", center=0.5,
        row_cluster=True, col_cluster=True,
        figsize=(14, max(8, len(_hm_rows) * 0.4 + 2)),
        yticklabels=True, xticklabels=True,
        dendrogram_ratio=(0.15, 0.10),
        linewidths=0.3)
    _g.fig.suptitle("Type marker expression — hierarchical clustering (scaled median)", y=1.01)
    _buf = BytesIO()
    _g.fig.savefig(_buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(_g.fig)
    _buf.seek(0)
    _hier_b64 = "data:image/png;base64," + base64.b64encode(_buf.read()).decode()
    _hier_hm_html = card("Type marker expression — hierarchical clustering",
                         f'<img src="{_hier_b64}" style="width:100%;border-radius:4px">')
    print("    ✓ Hierarchical heatmap done")
except Exception as _hm_err:
    print(f"    ✗ Hierarchical heatmap skipped: {_hm_err}")
    _hier_hm_html = (f'<div class="alert alert-warning small">Hierarchical heatmap '
                     f'could not be generated: {_hm_err}</div>')

profiles_body = f"""
{_hier_hm_html}
<div class="row g-3 mb-3">
  <div class="col-md-6">
    {img_card("Type marker expression (numeric cluster order)", OUTPUT_DIR/"heatmap_metaclusters_type.png")}
  </div>
  <div class="col-md-6">
    {img_card("State marker expression heatmap", OUTPUT_DIR/"heatmap_metaclusters_state.png")}
  </div>
</div>"""


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — CELL ABUNDANCE
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 4: Abundance charts…")

freq_tp = freq_df[freq_df["condition"].isin(TIMEPOINTS)].copy()

# Stacked bar — use make_subplots to avoid the known px facet_row+barmode="stack" bug
freq_sorted    = freq_tp.sort_values(["condition","treatment","patient_id"])
all_cl_labels  = sorted(freq_tp["cluster_label"].unique())
cl_color_map   = {cl: px.colors.qualitative.Alphabet[i % len(px.colors.qualitative.Alphabet)]
                  for i, cl in enumerate(all_cl_labels)}

fig_stack = make_subplots(rows=3, cols=1,
                          subplot_titles=TIMEPOINTS,
                          shared_xaxes=False,
                          vertical_spacing=0.07)
for row_i, tp in enumerate(TIMEPOINTS, 1):
    sub = freq_sorted[freq_sorted["condition"] == tp]
    sample_order = sub.drop_duplicates("sample_id")["sample_id"].tolist()
    for cl in all_cl_labels:
        cl_freq = (sub[sub["cluster_label"] == cl]
                   .groupby("sample_id")["frequency"].sum()
                   .reindex(sample_order, fill_value=0))
        fig_stack.add_trace(
            go.Bar(x=sample_order,
                   y=cl_freq.tolist(),
                   name=cl,
                   marker_color=cl_color_map[cl],
                   legendgroup=cl,
                   showlegend=(row_i == 1),
                   hovertemplate=f"<b>{cl}</b><br>%{{y:.3f}}<extra></extra>"),
            row=row_i, col=1)
    fig_stack.update_xaxes(tickangle=-90, tickfont=dict(size=6), row=row_i, col=1)
    fig_stack.update_yaxes(title_text="Proportion", row=row_i, col=1)

fig_stack.update_layout(barmode="stack", height=900,
                        legend=dict(font=dict(size=9), tracegroupgap=0),
                        title_text="Cluster frequency per sample")

# Mean abundance — pivot to cluster × condition, sort by BL frequency
mean_freq = (freq_tp.groupby(["cluster_label","condition"])["frequency"]
             .mean().reset_index())
mean_freq["pct"] = (mean_freq["frequency"] * 100).round(3)

# Debug: confirm data looks sensible
print(f"  mean_freq: {len(mean_freq)} rows, {mean_freq['cluster_label'].nunique()} clusters, "
      f"conditions: {sorted(mean_freq['condition'].unique())}")
_bl = mean_freq[mean_freq["condition"] == "BL"].sort_values("pct", ascending=False)
if len(_bl):
    print(f"  Top BL cluster: {_bl.iloc[0]['cluster_label']} = {_bl.iloc[0]['pct']:.2f}%")

# Sort clusters by BL mean frequency (descending)
bl_order = _bl["cluster_label"].tolist()
cluster_order = bl_order + [c for c in mean_freq["cluster_label"].unique() if c not in bl_order]

# ── 1. Absolute frequency heatmap (cluster × condition) ──────────────────────
# Use go.Heatmap — px.imshow does not render reliably in saved static HTML
freq_pivot = (mean_freq.pivot(index="cluster_label", columns="condition", values="pct")
              .reindex(columns=[t for t in TIMEPOINTS if t in mean_freq["condition"].unique()])
              .reindex(cluster_order))

_heat_x = freq_pivot.columns.tolist()
_heat_y = freq_pivot.index.tolist()
_heat_z = freq_pivot.values.tolist()

fig_heat = go.Figure(go.Heatmap(
    z=_heat_z,
    x=_heat_x,
    y=_heat_y,
    colorscale="Blues",
    text=[[f"{v:.1f}" if (v == v) else "" for v in row] for row in _heat_z],
    texttemplate="%{text}",
    hovertemplate="Cluster: %{y}<br>Timepoint: %{x}<br>Mean freq: %{z:.1f}%<extra></extra>",
    colorbar=dict(title="Mean freq (%)")
))
fig_heat.update_layout(
    title="Mean cluster frequency (%) — BL / C2 / 12M",
    xaxis_title="Timepoint",
    yaxis_title="Cluster",
    height=max(420, len(cluster_order) * 24 + 140),
    plot_bgcolor="white",
    paper_bgcolor="white")

# ── 2. Change from baseline (Δ% vs BL) ──────────────────────────────────────
# Fresh pivot — completely independent of freq_pivot above
freq_wide = mean_freq.pivot(index="cluster_label", columns="condition", values="pct")
print(f"  freq_wide columns: {list(freq_wide.columns)}")
if "BL" in freq_wide.columns:
    for _tp_dbg in [t for t in TIMEPOINTS if t != "BL" and t in freq_wide.columns]:
        _d = freq_wide[_tp_dbg] - freq_wide["BL"]
        print(f"  Delta {_tp_dbg}: min={_d.min():.2f} max={_d.max():.2f} pp "
              f"(NaN={_d.isna().sum()})")

delta_rows = []
for tp in [t for t in TIMEPOINTS if t != "BL" and t in freq_wide.columns]:
    if "BL" in freq_wide.columns:
        _delta_s = (freq_wide[tp] - freq_wide["BL"]).dropna()
        if len(_delta_s) == 0:
            continue
        _delta_df = _delta_s.reset_index()
        _delta_df.columns = ["cluster_label", "delta_pct"]
        _delta_df["condition"] = tp
        delta_rows.append(_delta_df)

if delta_rows:
    delta_df = pd.concat(delta_rows, ignore_index=True)
    delta_df = delta_df[delta_df["cluster_label"].isin(cluster_order)]

    # Use explicit go.Bar traces — more reliable than px.bar for static HTML
    fig_delta = go.Figure()
    _tp_palette = {"C2": CONDITION_COLORS.get("C2", "#DD8452"),
                   "12M": CONDITION_COLORS.get("12M", "#55A868")}
    for _tp_name in [t for t in TIMEPOINTS if t != "BL"]:
        _grp = (delta_df[delta_df["condition"] == _tp_name]
                .set_index("cluster_label")
                .reindex(cluster_order)
                .reset_index())
        fig_delta.add_trace(go.Bar(
            x=_grp["cluster_label"].tolist(),
            y=_grp["delta_pct"].tolist(),
            name=_tp_name,
            marker_color=_tp_palette.get(_tp_name, "#888"),
            hovertemplate=f"<b>%{{x}}</b><br>{_tp_name} Δ: %{{y:.2f}} pp<extra></extra>"))
    fig_delta.add_hline(y=0, line_dash="dash", line_color="grey", opacity=0.5)
    fig_delta.update_layout(
        barmode="group",
        title="Change in cluster frequency from baseline (percentage points)",
        xaxis_title="Cluster",
        yaxis_title="Δ frequency vs BL (pp)",
        height=440,
        xaxis=dict(tickangle=-45, categoryorder="array", categoryarray=cluster_order),
        legend_title="Timepoint",
        plot_bgcolor="white",
        paper_bgcolor="white")
else:
    fig_delta = None

# ── 3. Absolute grouped bar (mean per cluster × timepoint) ───────────────────
# Use explicit go.Bar traces for reliable static-HTML rendering
fig_mean = go.Figure()
for _tp_name in TIMEPOINTS:
    _grp = (mean_freq[mean_freq["condition"] == _tp_name]
            .set_index("cluster_label")
            .reindex(cluster_order)
            .reset_index())
    fig_mean.add_trace(go.Bar(
        x=_grp["cluster_label"].tolist(),
        y=_grp["pct"].tolist(),
        name=_tp_name,
        marker_color=CONDITION_COLORS.get(_tp_name, "#888"),
        hovertemplate=f"<b>%{{x}}</b><br>{_tp_name}: %{{y:.2f}}%<extra></extra>"))
fig_mean.update_layout(
    barmode="group",
    title="Mean cluster frequency by timepoint (absolute)",
    xaxis_title="Cluster",
    yaxis_title="Mean frequency (%)",
    height=440,
    xaxis=dict(tickangle=-45, categoryorder="array", categoryarray=cluster_order),
    legend_title="Timepoint",
    plot_bgcolor="white",
    paper_bgcolor="white")

# Prep pct column for trajectory plot
freq_tp_pct = freq_tp.copy()
freq_tp_pct["pct"] = (freq_tp_pct["frequency"] * 100).round(4)

# Per-patient trajectory for top clusters by variance
var_per_cl = (freq_tp.groupby("cluster_label")["frequency"]
              .std().sort_values(ascending=False))
top_cls = var_per_cl.head(9).index.tolist()
freq_top = freq_tp_pct[freq_tp_pct["cluster_label"].isin(top_cls)].copy()
# Only keep conditions present in data and enforce order
freq_top = freq_top[freq_top["condition"].isin(TIMEPOINTS)].copy()

# Build spaghetti + mean overlay using make_subplots (px.line collapses overlapping patients)
_traj_colors = {"A": "#1f77b4", "B": "#ff7f0e"}
_n_top = len(top_cls)
_ncols = 3
_nrows = (_n_top + _ncols - 1) // _ncols

fig_traj = make_subplots(
    rows=_nrows, cols=_ncols,
    subplot_titles=top_cls,
    vertical_spacing=0.14, horizontal_spacing=0.08)

_legend_shown = set()
for idx, cl in enumerate(top_cls):
    _row = idx // _ncols + 1
    _col = idx % _ncols + 1
    _sub = freq_top[freq_top["cluster_label"] == cl].copy()
    # Enforce timepoint order on x
    _sub["condition"] = pd.Categorical(_sub["condition"], categories=TIMEPOINTS, ordered=True)
    _sub = _sub.sort_values(["patient_id", "condition"])

    # Individual patient lines — thin and transparent
    for _arm, _arm_color in _traj_colors.items():
        _arm_pts = _sub[_sub["treatment"] == _arm]
        for _pid, _pat in _arm_pts.groupby("patient_id"):
            _pat_sorted = _pat.sort_values("condition")
            _show_leg = (_arm not in _legend_shown)
            fig_traj.add_trace(
                go.Scatter(
                    x=_pat_sorted["condition"].astype(str).tolist(),
                    y=_pat_sorted["pct"].tolist(),
                    mode="lines+markers",
                    line=dict(color=_arm_color, width=0.8),
                    marker=dict(size=3, color=_arm_color),
                    opacity=0.25,
                    name=f"Arm {_arm}",
                    legendgroup=_arm,
                    showlegend=_show_leg,
                    hovertemplate=f"Patient {_pid} ({_arm}): %{{y:.1f}}%<extra></extra>"),
                row=_row, col=_col)
            _legend_shown.add(_arm)

    # Mean ± SD overlay per treatment arm
    for _arm, _arm_color in _traj_colors.items():
        _arm_pts = _sub[_sub["treatment"] == _arm]
        if len(_arm_pts) == 0:
            continue
        _mn = _arm_pts.groupby("condition", observed=True)["pct"].mean().reindex(TIMEPOINTS).dropna()
        _sd = _arm_pts.groupby("condition", observed=True)["pct"].std().reindex(TIMEPOINTS).dropna()
        _x_vals = _mn.index.astype(str).tolist()
        # Shaded ± SD band
        _y_upper = (_mn + _sd).clip(lower=0).tolist()
        _y_lower = (_mn - _sd).clip(lower=0).tolist()
        fig_traj.add_trace(
            go.Scatter(
                x=_x_vals + _x_vals[::-1],
                y=_y_upper + _y_lower[::-1],
                fill="toself",
                fillcolor=_arm_color,
                line=dict(width=0),
                opacity=0.15,
                showlegend=False,
                hoverinfo="skip"),
            row=_row, col=_col)
        # Mean line (bold)
        fig_traj.add_trace(
            go.Scatter(
                x=_x_vals,
                y=_mn.tolist(),
                mode="lines+markers",
                line=dict(color=_arm_color, width=2.5),
                marker=dict(size=7, color=_arm_color, symbol="circle"),
                showlegend=False,
                hovertemplate=f"Arm {_arm} mean: %{{y:.1f}}%<extra></extra>"),
            row=_row, col=_col)

    fig_traj.update_xaxes(categoryorder="array", categoryarray=TIMEPOINTS,
                          title_text="Timepoint", row=_row, col=_col)
    fig_traj.update_yaxes(title_text="% of cells", row=_row, col=_col)

fig_traj.update_layout(
    height=400 * _nrows,
    title_text="Per-patient cluster frequency trajectories — top 9 variable clusters<br>"
               "<sup>Thin lines = individual patients; bold line = treatment arm mean ± SD</sup>",
    plot_bgcolor="white", paper_bgcolor="white",
    legend=dict(title="Treatment arm", tracegroupgap=0))

_delta_card = card("Change from baseline (Δ percentage points vs BL)", plotly_div(fig_delta, height=460)) if fig_delta is not None else ""

abundance_body = f"""
{card("Cluster composition per sample (stacked bar)", plotly_div(fig_stack, height=900))}
{card("Mean cluster frequency — heatmap (BL / C2 / 12M)", plotly_div(fig_heat))}
{_delta_card}
{card("Mean cluster frequency by timepoint (absolute)", plotly_div(fig_mean, height=440))}
{card("Per-patient trajectories — top variable clusters", plotly_div(fig_traj, height=720))}"""


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — DIFFERENTIAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 5: Differential analysis…")

diff_body = ""

# ── Interactive Plotly volcano — mean Δ% (12M−BL) on x, −log10(p) on y ──────
# The static PNG uses F vs −log10(q); since nothing is significant after FDR
# all q-values cluster at ~0.47, giving a flat non-volcano shape.
# Using raw p-values and the biological effect size (Δ frequency) gives a
# proper volcano where clinically interesting clusters stand out.
_volc_html = ""
if anova_df is not None and "BL" in mean_freq["condition"].values:
    # Effect size: mean freq 12M − BL (percentage points)
    _freq_wide_v = mean_freq.pivot(index="cluster_label", columns="condition", values="pct")
    _delta_v = {}
    for _tp_v in [t for t in TIMEPOINTS if t != "BL" and t in _freq_wide_v.columns]:
        _s = (_freq_wide_v[_tp_v] - _freq_wide_v["BL"]).dropna()
        for _cl_v, _d_v in _s.items():
            _delta_v[(_cl_v, _tp_v)] = _d_v

    # Pull condition p-values from ANOVA
    _cond_p = (anova_df[anova_df["term"] == "condition"]
               .set_index("cluster")[["p_value","q_value","F"]])

    _volc_rows = []
    for (_cl_v, _tp_v), _d_v in _delta_v.items():
        if _cl_v in _cond_p.index:
            _row = _cond_p.loc[_cl_v]
            _volc_rows.append({"cluster": _cl_v, "timepoint": _tp_v,
                                "delta_pct": _d_v,
                                "neg_log10_p": -np.log10(max(_row["p_value"], 1e-10)),
                                "p_value": _row["p_value"],
                                "q_value": _row["q_value"],
                                "F": _row["F"],
                                "significant": _row["q_value"] < 0.05})

    if _volc_rows:
        _volc_df = pd.DataFrame(_volc_rows)
        _sig_col = _volc_df["significant"].map({True: "Significant (q<0.05)",
                                                False: "Not significant"})
        _volc_df["sig_label"] = _sig_col
        _sig_colors = {"Significant (q<0.05)": "#e41a1c",
                       "Not significant":       "#aaaaaa"}

        fig_volc = go.Figure()
        for _sig_lbl, _sig_grp in _volc_df.groupby("sig_label"):
            for _tp_v, _tp_grp in _sig_grp.groupby("timepoint"):
                _sym = "circle" if _tp_v == "C2" else "diamond"
                fig_volc.add_trace(go.Scatter(
                    x=_tp_grp["delta_pct"].tolist(),
                    y=_tp_grp["neg_log10_p"].tolist(),
                    mode="markers+text",
                    marker=dict(size=10, color=_sig_colors[_sig_lbl],
                                symbol=_sym, opacity=0.85,
                                line=dict(width=0.5, color="white")),
                    text=_tp_grp["cluster"].tolist(),
                    textposition="top center",
                    textfont=dict(size=8),
                    name=f"{_tp_v} — {_sig_lbl}",
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        f"Timepoint: {_tp_v}<br>"
                        "Δ freq: %{x:.2f} pp<br>"
                        "−log10(p): %{y:.2f}<br>"
                        "p = %{customdata[0]:.4f} | q = %{customdata[1]:.4f}"
                        "<extra></extra>"),
                    customdata=_tp_grp[["p_value","q_value"]].values.tolist()))

        # Significance threshold (−log10(0.05) ≈ 1.3)
        fig_volc.add_hline(y=-np.log10(0.05), line_dash="dash",
                           line_color="red", opacity=0.4,
                           annotation_text="p=0.05", annotation_position="right")
        fig_volc.add_vline(x=0, line_dash="dot", line_color="grey", opacity=0.4)
        fig_volc.update_layout(
            title=("Volcano — condition effect on cluster frequency<br>"
                   "<sup>x = mean Δ% (timepoint − BL) · y = −log10(p, condition term) "
                   "· circle=C2, diamond=12M</sup>"),
            xaxis_title="Mean Δ frequency vs BL (percentage points)",
            yaxis_title="−log10(p-value, condition term)",
            height=520,
            legend_title="",
            plot_bgcolor="white", paper_bgcolor="white")
        _volc_html = card("Volcano — condition effect", plotly_div(fig_volc, height=540))

# Embedded PNGs
diff_body += '<div class="row g-3 mb-3">'
diff_body += (f'<div class="col-md-6">'
              f'{img_card("Trajectories — top clusters", DIFF_DIR/"trajectories_top_clusters.png")}'
              f'</div>')
diff_body += (f'<div class="col-md-6">'
              f'{img_card("Volcano (pipeline, F vs −log10 q)", DIFF_DIR/"volcano_condition_effect.png")}'
              f'</div>')
diff_body += '</div>'

# Mixed ANOVA interactive table + dot plot
if anova_df is not None:
    _anova = anova_df.copy()
    # Compute size (−log10 p) inline so it stays aligned with the dataframe rows
    _anova["neg_log10_p"] = (-np.log10(_anova["p_value"].clip(lower=1e-10))).clip(lower=0.5)
    # Clean up term labels
    _anova["Term"] = _anova["term"].replace({"Interaction": "condition × treatment"})
    # Sort clusters by their condition F-statistic descending (most interesting first)
    _cond_F = (_anova[_anova["term"] == "condition"]
               .set_index("cluster")["F"]
               .sort_values(ascending=False))
    _cl_order = _cond_F.index.tolist() + [c for c in _anova["cluster"].unique()
                                           if c not in _cond_F.index]
    # Note if nothing survives FDR
    _any_sig = _anova["significant"].any() if "significant" in _anova.columns else False
    _sig_note = "" if _any_sig else " (no terms survive FDR correction at q < 0.05)"

    fig_anova_dot = go.Figure()
    _term_colors = {"treatment": "#e41a1c", "condition": "#377eb8",
                    "condition × treatment": "#4daf4a"}
    for _term_name, _tgrp in _anova.groupby("Term"):
        _tgrp_ord = (_tgrp.set_index("cluster")
                     .reindex(_cl_order)
                     .reset_index()
                     .dropna(subset=["F"]))
        fig_anova_dot.add_trace(go.Scatter(
            x=_tgrp_ord["cluster"].tolist(),
            y=_tgrp_ord["F"].tolist(),
            mode="markers",
            marker=dict(
                size=(_tgrp_ord["neg_log10_p"] * 4).clip(upper=24).tolist(),
                color=_term_colors.get(_term_name, "#888"),
                opacity=0.8,
                line=dict(width=0.5, color="white")),
            name=_term_name,
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"Term: {_term_name}<br>"
                "F = %{y:.2f}<br>"
                "p = %{customdata[0]:.4f} | q = %{customdata[1]:.4f}"
                "<extra></extra>"),
            customdata=_tgrp_ord[["p_value", "q_value"]].values.tolist()))

    fig_anova_dot.update_layout(
        title=f"Mixed ANOVA — F statistic per cluster and term{_sig_note}<br>"
              "<sup>Dot size ∝ −log₁₀(p-value) · hover for exact statistics</sup>",
        xaxis=dict(title="Cluster", tickangle=-45,
                   categoryorder="array", categoryarray=_cl_order),
        yaxis=dict(title="F statistic", rangemode="tozero"),
        height=460,
        legend_title="Term",
        plot_bgcolor="white", paper_bgcolor="white")
    diff_body += _volc_html
    diff_body += card("Mixed ANOVA results", plotly_div(fig_anova_dot, height=480))
    diff_body += card("Mixed ANOVA — full table (sorted by q-value)",
                      df_table(anova_df.sort_values("q_value")))

# Wilcoxon tables
for wpath in sorted(DIFF_DIR.glob("wilcoxon_*.xlsx")):
    wdf = pd.read_excel(wpath)
    if "metacluster" in wdf.columns:
        wdf.insert(1, "cluster_label",
                   wdf["metacluster"].astype(str).map(cl_label).fillna(
                       "MC" + wdf["metacluster"].astype(str)))
    title_str = (wpath.stem.replace("wilcoxon_","")
                            .replace("_arm"," — Arm ")
                            .replace("_vs_"," → ")
                            .replace("_"," "))
    diff_body += card(f"Wilcoxon signed-rank: {title_str}", df_table(wdf))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — FUNCTIONAL MARKERS
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 6: Functional markers…")

func_tp = func_df[func_df["condition"].isin(TIMEPOINTS)].copy()
func_tp["pct"] = (func_tp["pct_positive"] * 100).round(3)

# Marker order: sort by mean BL positivity descending
mean_func = (func_tp.groupby(["marker","condition"])["pct"]
             .mean().reset_index())
_marker_order = (mean_func[mean_func["condition"] == "BL"]
                 .sort_values("pct", ascending=False)["marker"].tolist())
_marker_order += [m for m in mean_func["marker"].unique() if m not in _marker_order]

# ── 1. Mean % positive per marker × timepoint (grouped bar) ──────────────────
fig_func_bar = go.Figure()
for _tp in TIMEPOINTS:
    _grp = (mean_func[mean_func["condition"] == _tp]
            .set_index("marker").reindex(_marker_order).reset_index())
    fig_func_bar.add_trace(go.Bar(
        x=_grp["marker"].tolist(),
        y=_grp["pct"].tolist(),
        name=_tp,
        marker_color=CONDITION_COLORS.get(_tp, "#888"),
        hovertemplate=f"<b>%{{x}}</b><br>{_tp}: %{{y:.1f}}%<extra></extra>"))
fig_func_bar.update_layout(
    barmode="group",
    title="Mean functional marker positivity by timepoint",
    xaxis=dict(title="Marker", tickangle=-45,
               categoryorder="array", categoryarray=_marker_order),
    yaxis=dict(title="Mean % positive", rangemode="tozero"),
    height=430, legend_title="Timepoint",
    plot_bgcolor="white", paper_bgcolor="white")


# ── 3. Per-cluster bar for each marker — make_subplots grid ─────────────────
mean_func_cl = (func_tp
                .groupby(["cluster_label","marker","condition"])["pct"]
                .mean().reset_index())
_markers_list = _marker_order  # already sorted
_nm = len(_markers_list)
_fc_cols = 3
_fc_rows = (_nm + _fc_cols - 1) // _fc_cols

fig_func_cl = make_subplots(
    rows=_fc_rows, cols=_fc_cols,
    subplot_titles=_markers_list,
    vertical_spacing=0.10, horizontal_spacing=0.06)

_fc_leg_shown = set()
for _mi, _mk in enumerate(_markers_list):
    _fr = _mi // _fc_cols + 1
    _fc = _mi % _fc_cols + 1
    _mk_data = mean_func_cl[mean_func_cl["marker"] == _mk]
    _cl_order_mk = sorted(_mk_data["cluster_label"].unique())
    for _tp in TIMEPOINTS:
        _grp = (_mk_data[_mk_data["condition"] == _tp]
                .set_index("cluster_label").reindex(_cl_order_mk).reset_index())
        fig_func_cl.add_trace(
            go.Bar(
                x=_grp["cluster_label"].tolist(),
                y=_grp["pct"].tolist(),
                name=_tp,
                marker_color=CONDITION_COLORS.get(_tp, "#888"),
                legendgroup=_tp,
                showlegend=(_tp not in _fc_leg_shown),
                hovertemplate=f"<b>%{{x}}</b><br>{_tp}: %{{y:.1f}}%<extra></extra>"),
            row=_fr, col=_fc)
        _fc_leg_shown.add(_tp)
    fig_func_cl.update_xaxes(tickangle=-60, tickfont=dict(size=7),
                              row=_fr, col=_fc)
    fig_func_cl.update_yaxes(title_text="% positive", row=_fr, col=_fc)

fig_func_cl.update_layout(
    barmode="group",
    height=max(700, _fc_rows * 260),
    title_text="Functional marker positivity per cluster by timepoint",
    legend_title="Timepoint",
    plot_bgcolor="white", paper_bgcolor="white")

func_body = f"""
{img_card("GMM threshold diagnostics (all state markers)", OUTPUT_DIR/"gmm_thresholds_diagnostic.png")}
{card("Mean % positive per marker by timepoint", plotly_div(fig_func_bar, height=440))}
{card("Per-cluster functional marker positivity", plotly_div(fig_func_cl))}"""


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — CLINICAL ASSOCIATIONS
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 7: Clinical associations…")

clin_body = ""
if spearman_df is not None:
    # Detect the clinical variable column (may be "clinical_var" or "variable")
    var_col = "clinical_var" if "clinical_var" in spearman_df.columns else (
              "variable"     if "variable"     in spearman_df.columns else None)

    if "rho" in spearman_df.columns and "cluster" in spearman_df.columns and var_col:
        # Heatmap: clusters × clinical variables, coloured by rho
        sp_pivot = spearman_df.pivot_table(index="cluster", columns=var_col,
                                           values="rho", aggfunc="first")
        _sp_x = sp_pivot.columns.tolist()
        _sp_y = sp_pivot.index.tolist()
        _sp_z = sp_pivot.values.tolist()
        fig_sp_heat = go.Figure(go.Heatmap(
            z=_sp_z, x=_sp_x, y=_sp_y,
            colorscale="RdBu",
            reversescale=True,
            zmid=0, zmin=-0.6, zmax=0.6,
            text=[[f"{v:.2f}" if (v == v) else "" for v in row] for row in _sp_z],
            texttemplate="%{text}",
            colorbar=dict(title="ρ"),
            hovertemplate="Cluster: %{y}<br>Variable: %{x}<br>ρ = %{z:.3f}<extra></extra>"))
        fig_sp_heat.update_layout(
            title="Spearman ρ — cluster frequency vs clinical variables",
            xaxis_title="Clinical variable",
            yaxis_title="Cluster",
            height=max(400, len(sp_pivot) * 22 + 100),
            plot_bgcolor="white", paper_bgcolor="white")
        clin_body += card("Spearman — heatmap (ρ)", plotly_div(fig_sp_heat))

        # Dot plot: one panel per clinical variable — make_subplots to avoid
        # px.scatter facet_col misrendering x-axis as size values
        _sp_vars = spearman_df[var_col].unique().tolist()
        _sp_clusters = (spearman_df.groupby("cluster")["rho"]
                        .apply(lambda s: s.abs().mean())
                        .sort_values(ascending=True).index.tolist())
        _sp_ncols = min(3, len(_sp_vars))
        _sp_nrows = (len(_sp_vars) + _sp_ncols - 1) // _sp_ncols
        _sp_pal = px.colors.qualitative.Set2

        fig_sp_dot = make_subplots(
            rows=_sp_nrows, cols=_sp_ncols,
            subplot_titles=_sp_vars,
            horizontal_spacing=0.12, vertical_spacing=0.12)

        for _vi, _var in enumerate(_sp_vars):
            _vr = _vi // _sp_ncols + 1
            _vc = _vi % _sp_ncols + 1
            _sub = (spearman_df[spearman_df[var_col] == _var]
                    .set_index("cluster").reindex(_sp_clusters).reset_index()
                    .dropna(subset=["rho"]))
            _sizes = ((-np.log10(_sub["p_value"].clip(lower=1e-10))) * 8 + 4).clip(upper=40)
            fig_sp_dot.add_trace(
                go.Scatter(
                    x=_sub["rho"].tolist(),
                    y=_sub["cluster"].tolist(),
                    mode="markers",
                    marker=dict(
                        size=_sizes.tolist(),
                        color=_sp_pal[_vi % len(_sp_pal)],
                        opacity=0.8,
                        line=dict(width=0.5, color="white")),
                    showlegend=False,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        f"{_var}<br>"
                        "ρ = %{x:.3f}<br>"
                        "p = %{customdata[0]:.4f} | q = %{customdata[1]:.4f}"
                        "<extra></extra>"),
                    customdata=_sub[["p_value", "q_value"]].values.tolist()),
                row=_vr, col=_vc)
            fig_sp_dot.add_vline(x=0, line_dash="dash", line_color="grey",
                                 opacity=0.4, row=_vr, col=_vc)
            fig_sp_dot.update_xaxes(title_text="Spearman ρ", range=[-0.8, 0.8],
                                    zeroline=False, row=_vr, col=_vc)
            fig_sp_dot.update_yaxes(title_text="Cluster" if _vc == 1 else "",
                                    row=_vr, col=_vc)

        fig_sp_dot.update_layout(
            title_text="Spearman correlations (dot size ∝ −log₁₀ p · hover for exact values)",
            height=max(450, len(_sp_clusters) * 22 + 120) * _sp_nrows,
            plot_bgcolor="white", paper_bgcolor="white")
        clin_body += card("Spearman — dot plot", plotly_div(fig_sp_dot))

    clin_body += card("Spearman — full table", df_table(spearman_df))

if mw_df is not None:
    if "metacluster" in mw_df.columns:
        mw_df.insert(1, "cluster_label",
                     mw_df["metacluster"].astype(str).map(cl_label).fillna(
                         "MC" + mw_df["metacluster"].astype(str)))
    clin_body += card("Mann-Whitney — progression at day 365", df_table(mw_df))

if not clin_body:
    clin_body = ('<div class="text-muted p-3">Clinical association files not found. '
                 'Run Section 13.4 first.</div>')


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 · DIFFCYT DIFFERENTIAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("Section 8: Diffcyt differential analysis…")

DIFFCYT_DIR = OUTPUT_DIR / "diffcyt_output"

_DIFFCYT_CONTRASTS = [
    ("BL_vs_C2",          "BL vs C2 (paired)"),
    ("BL_vs_12M",         "BL vs 12M (paired)"),
    ("ArmA_vs_ArmB_BL",   "Arm A vs Arm B @ BL"),
    ("ArmA_vs_ArmB_C2",   "Arm A vs Arm B @ C2"),
    ("ArmA_vs_ArmB_12M",  "Arm A vs Arm B @ 12M"),
]


def _diffcyt_result_table(csv_path, max_rows=None):
    """Read a diffcyt result CSV and render as an HTML table (top N by p_adj)."""
    try:
        df = pd.read_csv(csv_path)

        # Sort by adjusted p-value and truncate
        p_col = next((c for c in ["p_adj", "adj.P.Val", "FDR"] if c in df.columns), None)
        if p_col:
            df = df.sort_values(p_col, na_position="last")
        if max_rows:
            df = df.head(max_rows)

        # Choose display columns and order
        priority = ["cluster_label", "row_label", "marker_id",
                    "logFC", "logCPM", "F", "t", "AveExpr",
                    "PValue", "P.Value", "p_adj", "significant"]
        ordered = [c for c in priority if c in df.columns] + \
                  [c for c in df.columns if c not in priority
                   and c not in ("cluster_id",)]   # hide raw cluster_id
        df = df[ordered]

        for col in df.select_dtypes("float").columns:
            df[col] = df[col].round(4)

        def _row_style(row):
            try:
                p = row.get("p_adj", row.get("adj.P.Val", 1.0))
                if float(p) < 0.05:
                    return ["background-color:#fff3cd"] * len(row)
            except Exception:
                pass
            return [""] * len(row)

        styled = df.style.apply(_row_style, axis=1)
        return styled.to_html(index=False,
                              classes="table table-sm table-bordered table-hover",
                              border=0, escape=False)
    except Exception as exc:
        return f'<p class="text-danger">Could not load {csv_path.name}: {exc}</p>'


def _diffcyt_heatmap_img(png_path):
    """Encode a PNG heatmap as an inline base64 <img>."""
    try:
        import base64 as _b64
        with open(png_path, "rb") as fh:
            b64 = _b64.b64encode(fh.read()).decode()
        return (f'<img src="data:image/png;base64,{b64}" '
                f'style="max-width:100%;border-radius:6px;" alt="{png_path.stem}">')
    except Exception as exc:
        return f'<p class="text-muted small">Heatmap not available: {exc}</p>'


diffcyt_body = ""

if not DIFFCYT_DIR.exists():
    diffcyt_body = ('<div class="alert alert-warning">diffcyt output folder not found. '
                    'Run Section 15 of the pipeline notebook first.</div>')
else:
    _any_found = False
    for _contrast_id, _contrast_label in _DIFFCYT_CONTRASTS:
        _da_csv = DIFFCYT_DIR / f"da_{_contrast_id}.csv"
        _da_png = DIFFCYT_DIR / f"da_{_contrast_id}_heatmap.png"
        _ds_csv = DIFFCYT_DIR / f"ds_{_contrast_id}.csv"
        _ds_png = DIFFCYT_DIR / f"ds_{_contrast_id}_heatmap.png"

        if not any(p.exists() for p in [_da_csv, _da_png, _ds_csv, _ds_png]):
            continue
        _any_found = True

        _da_content = _diffcyt_heatmap_img(_da_png) if _da_png.exists() else \
                      '<p class="text-muted">Heatmap not yet generated.</p>'
        _ds_content = _diffcyt_heatmap_img(_ds_png) if _ds_png.exists() else \
                      '<p class="text-muted">Heatmap not yet generated.</p>'

        diffcyt_body += f"""
<div class="mb-4">
  <h5 class="fw-semibold mb-3 border-bottom pb-1">{_contrast_label}</h5>
  <div class="row g-3">
    <div class="col-12 col-xl-6">
      <div class="card h-100 shadow-sm">
        <div class="card-header fw-semibold">Differential Abundance (DA — edgeR)</div>
        <div class="card-body">{_da_content}</div>
      </div>
    </div>
    <div class="col-12 col-xl-6">
      <div class="card h-100 shadow-sm">
        <div class="card-header fw-semibold">Differential State (DS — limma)</div>
        <div class="card-body">{_ds_content}</div>
      </div>
    </div>
  </div>
</div>
"""

    if not _any_found:
        diffcyt_body = ('<div class="alert alert-warning">No diffcyt result files found in '
                        f'<code>{DIFFCYT_DIR}</code>. Run Section 15 of the pipeline notebook '
                        '(<code>export_for_diffcyt.py</code> then <code>diffcyt_analysis.R</code>).'
                        '</div>')


# ═══════════════════════════════════════════════════════════════════════════════
# ASSEMBLE & WRITE
# ═══════════════════════════════════════════════════════════════════════════════
print("Assembling HTML report…")

nav_items = [
    ("summary",     "Summary"),
    ("umap",        "UMAP"),
    ("profiles",    "Cluster Profiles"),
    ("abundance",   "Abundance"),
    ("diffanalysis","Differential"),
    ("functional",  "Functional"),
    ("clinical",    "Clinical"),
    ("diffcyt",     "Diffcyt"),
]
nav_html = "\n".join(
    f'<li class="nav-item"><a class="nav-link px-2 py-1" href="#{sid}">{name}</a></li>'
    for sid, name in nav_items)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spectral Flow Pipeline · long · {REPORT_DATE}</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ font-family: "Segoe UI", system-ui, sans-serif; background: #f4f6f9; color: #212529; }}

  /* Navbar */
  .navbar {{ background: #0d1b2a !important; padding: 0.4rem 1rem; }}
  .navbar-brand {{ color: #e8eaf0 !important; font-weight: 800; font-size: 1.1rem;
                   letter-spacing: 2px; }}
  .nav-link {{ color: #9aafc4 !important; font-size: 0.82rem; }}
  .nav-link:hover {{ color: #ffffff !important; }}

  /* Header banner */
  .report-header {{
    background: linear-gradient(135deg, #0d1b2a 0%, #1b3a5c 60%, #1565c0 100%);
    color: white; padding: 2.5rem 2rem 2rem; margin-bottom: 2.5rem; }}
  .report-header h1 {{ font-size: 2.1rem; font-weight: 800; letter-spacing: 3px; }}
  .report-header .meta {{ color: #90caf9; font-size: 0.9rem; margin-top: 0.5rem; }}

  /* Section headings */
  .section-title {{
    font-size: 1.25rem; font-weight: 700; color: #0d1b2a;
    border-left: 5px solid #1565c0; padding-left: 0.8rem;
    margin-bottom: 1.25rem; scroll-margin-top: 72px; }}

  /* Stat boxes */
  .stat-box {{
    background: white; border-radius: 12px; padding: 1.4rem 1rem;
    text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,.07); height: 100%; }}
  .stat-num {{ font-size: 2.2rem; font-weight: 800; color: #1565c0; }}
  .stat-label {{ color: #6c757d; font-size: 0.82rem; margin-top: 0.25rem; }}

  /* Cards */
  .card {{ border: none; box-shadow: 0 1px 5px rgba(0,0,0,.07); border-radius: 10px; }}
  .card-header {{ background: #f1f4f8; border-bottom: 1px solid #e4e8ef;
                  font-size: 0.88rem; border-radius: 10px 10px 0 0 !important; }}
  .card-body {{ overflow-x: auto; }}

  /* Tables */
  .table {{ font-size: 0.78rem; }}
  .table th {{ text-align: left !important; }}

  /* Layout */
  .container-fluid {{ max-width: 1440px; }}
  section {{ scroll-margin-top: 68px; }}

  /* Footer */
  footer {{ color: #adb5bd; }}
</style>
</head>
<body>

<!-- Sticky navbar -->
<nav class="navbar navbar-expand-lg sticky-top shadow-sm">
  <div class="container-fluid">
    <span class="navbar-brand">Spectral Flow · long</span>
    <ul class="navbar-nav flex-row flex-wrap gap-1 ms-3">
      {nav_html}
    </ul>
    <span class="text-secondary small ms-auto">{REPORT_DATE}</span>
  </div>
</nav>

<!-- Header -->
<div class="report-header">
  <div class="container-fluid">
    <h1>Spectral Flow Pipeline · long · Analysis Report</h1>
    <div class="meta">
      McMaster MIBI Lab &nbsp;·&nbsp; Generated {REPORT_DATE}
      &nbsp;·&nbsp; {n_samples} samples &nbsp;·&nbsp; {n_cells:,} cells
      &nbsp;·&nbsp; {n_clusters} metaclusters &nbsp;·&nbsp; {n_patients} patients
    </div>
  </div>
</div>

<!-- Content -->
<div class="container-fluid px-4 pb-5">
  {section("Cohort Summary",           summary_body,   "summary")}
  {section("UMAP Overview",            umap_body,      "umap")}
  {section("Cluster Profiles",         profiles_body,  "profiles")}
  {section("Cell Abundance",           abundance_body, "abundance")}
  {section("Differential Analysis",    diff_body,      "diffanalysis")}
  {section("Functional Markers (GMM)", func_body,      "functional")}
  {section("Clinical Associations",    clin_body,      "clinical")}
  {section("Diffcyt Analysis",         diffcyt_body,   "diffcyt")}
</div>

<footer class="text-center py-3 border-top mt-4">
  Spectral Flow Pipeline · long · McMaster MIBI Lab · {REPORT_DATE}
</footer>

</body>
</html>
"""

REPORT_PATH.write_text(html, encoding="utf-8")
size_mb = REPORT_PATH.stat().st_size / 1e6
print(f"\n✓ Report written: {REPORT_PATH.name}")
print(f"  Size: {size_mb:.1f} MB")
print(f"  Path: {REPORT_PATH}")
