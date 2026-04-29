"""Build CYTOSHRINK_oneday_pipeline.ipynb from a list of cells.

Run this once (or after editing the cell list) from the oneday/ directory:

    python _build_notebook.py

It writes the .ipynb next to itself. Source-of-truth for the notebook content
lives here so we can regenerate it cleanly without committing notebook diffs
that pickle output state.
"""
import nbformat as nbf
from pathlib import Path

NB_PATH = Path(__file__).with_name("CYTOSHRINK_oneday_pipeline.ipynb")

cells: list[nbf.NotebookNode] = []

def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


# ── 0. Title ────────────────────────────────────────────────────────────────
md(r"""# Spectral Flow Pipeline · one-day

Single-acquisition spectral-flow analysis. Donor-paired condition design (e.g. drug × DMSO).
No CytoNorm — the dataset is one batch by construction.

> Companion variant: see `../long/CYTOSHRINK_long_pipeline.ipynb` for the **long** (longitudinal cohort) pipeline — CytoNorm, mixed ANOVA, clinical associations.

**Workflow**

| Section | Step |
|---|---|
| 1 | Imports |
| 2 | Configuration (load YAML) |
| 3 | Panel + metadata + FCS load |
| 4 | Cofactor estimation (flowVS or python) |
| 5 | Cofactor histogram review (**iterate**: edit `cofactors.csv` → re-run) |
| 6 | Apply cofactors → arcsinh transform |
| 7 | PeacoQC-inspired time-based QC |
| 8 | FlowSOM clustering (delta-area sweep + final) |
| 9 | UMAP — train on subsample, project all cells |
| 10 | Visualisation: UMAP + expression heatmap + frequency table |
| 11 | Cluster annotation (interactive widget) |
| 12 | Differential analysis: paired Wilcoxon vs reference + Friedman omnibus |
| 13 | Export: `.h5ad` + cofactors + frequency tables |
| 14 | Self-contained HTML report |

> **Power note.** With *n* donors paired across conditions, the smallest achievable Wilcoxon *p* is 1 / 2^(*n*-1). For *n* = 3 that's 0.25 — Friedman maxes around 0.12. Don't expect FDR-significant results below ~5 donors; the pipeline still gives you effect sizes (`median_diff`) which are interpretable independent of *p*.
""")

# ── 1. Imports ──────────────────────────────────────────────────────────────
md(r"""## 1 · Imports""")
code(r"""# stdlib
import sys, time, warnings
from pathlib import Path

# third-party
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# oneday helpers (this folder must be on sys.path; the next cell handles that)
HERE = Path.cwd().resolve()
ONEDAY_DIR = HERE if HERE.name == "oneday" else HERE / "python_scripts" / "oneday"
sys.path.insert(0, str(ONEDAY_DIR))

import io_oneday            as io
import cofactors_estimate   as ce
import cofactors_review     as cr
import differential_oneday  as do
import generate_report_oneday as gro

print("oneday helpers loaded from", ONEDAY_DIR)
""")

# ── 2. Configuration ────────────────────────────────────────────────────────
md(r"""## 2 · Configuration

Edit `CONFIG_PATH` below to point at your experiment's YAML config (start from `config_template_oneday.yaml`).""")
code(r"""CONFIG_PATH = Path("/Volumes/LaCie/gdt/config_oneday.yaml")  # ← EDIT ME

cfg = io.load_config(CONFIG_PATH)
OUTPUT_DIR = io.ensure_output_dir(cfg)

print(f"Experiment   : {cfg['experiment_name']}")
print(f"FCS dir      : {cfg['fcs_dir']}")
print(f"Output dir   : {OUTPUT_DIR}")
print(f"Subject col  : {cfg['subject_col']}")
print(f"Condition col: {cfg['condition_col']}  (reference = {cfg['reference_condition']})")
print(f"Cofactor mode: {cfg['cofactor_method']}")
""")

# ── 3. Panel + metadata + FCS load ─────────────────────────────────────────
md(r"""## 3 · Panel, metadata, and FCS load

`load_panel` aligns the panel CSV against the first FCS file's antigen names — so the returned `target` column matches `adata.var_names` regardless of how the panel CSV is keyed. Parenthesised aliases (`CD185 (CXCR5)` → `CXCR5`) are handled automatically.""")
code(r"""panel = io.load_panel(cfg)
print(f"Panel: {len(panel)} markers  |  classes: "
      f"{panel['marker_class'].value_counts().to_dict()}")
panel
""")
code(r"""md_table = io.load_metadata(cfg)
print(f"Metadata: {len(md_table)} samples  "
      f"(missing filenames: {md_table['filename'].isna().sum()})")
md_table
""")
code(r"""# Load FCS → AnnData. config['max_cells_per_file'] caps per-file events; null = all.
adata_raw = io.load_fcs(cfg, md_table, panel, progress=True)
print(f"\nadata_raw: {adata_raw.shape}  ({adata_raw.X.dtype})")
print(f"obs columns: {list(adata_raw.obs.columns)}")
print(f"layers     : {list(adata_raw.layers.keys())}")
""")

# ── 4. Cofactor estimation ─────────────────────────────────────────────────
md(r"""## 4 · Cofactor estimation

Runs flowVS (via `Rscript`) or the pure-Python variance-stabilisation backend, depending on `cofactor_method` in your config. Either way the output is `cofactors.csv` in the canonical schema (target / fluorochrome / fcs_colname / cofactor / source).

If you've already estimated and edited cofactors, set `cofactor_method: load_only` in your config and skip this cell.""")
code(r"""if cfg['cofactor_method'] == 'load_only':
    print("Skipping estimation — loading cofactors from disk.")
    cofactors = io.load_cofactors(cfg, panel)
else:
    t0 = time.time()
    cofactors = ce.estimate_cofactors(cfg, md_table, panel, adata=adata_raw, progress=True)
    print(f"\nEstimated {len(cofactors)} cofactors in {time.time()-t0:.1f}s.")
    print(f"  → wrote {cfg['cofactors_csv']}")

cofactors
""")

# ── 5. Cofactor review ─────────────────────────────────────────────────────
md(r"""## 5 · Cofactor histogram review (**iterate here**)

Renders one panel per marker showing `asinh(x / cofactor)` overlaid by file, with the cofactor and its source annotated.

**Workflow**

1. Run this cell — review the histograms.
2. For markers where the negative population isn't centred at zero, or positive populations are merged into the negative, **edit `cofactors.csv` directly** with a value that looks better.
3. Re-run this cell to confirm the fix.
4. Iterate until satisfied.
5. Move on.

The plot is also saved to `analysis_output/cofactor_review.png` for sharing.""")
code(r"""# Re-load from disk every run so manual edits to cofactors.csv take effect
cofactors = io.load_cofactors(cfg, panel)

review_paths = cr.review_cofactors(
    adata_raw, cofactors, OUTPUT_DIR,
    output_name="cofactor_review",
    per_row=5, save_png=True, save_html=False,
    show_inline=True,
)
print("Saved:", review_paths)
""")

# ── 6. Apply cofactors ─────────────────────────────────────────────────────
md(r"""## 6 · Apply cofactors → arcsinh

Transforms `adata.X` in place. Raw values are preserved in `adata.layers['counts']` so cofactors can be re-applied on top of the raw values without reloading the FCS.""")
code(r"""adata_tf = adata_raw  # alias; transformation is in-place
cr.apply_cofactors(adata_tf, cofactors)
print(f"Transformed.  X[min,max] = [{float(adata_tf.X.min()):.2f}, "
      f"{float(adata_tf.X.max()):.2f}]")
""")

# ── 7. QC ───────────────────────────────────────────────────────────────────
md(r"""## 7 · PeacoQC-inspired time-based QC

Time-bins each file's events and flags bins where the running median deviates from the global median by > `qc_mad` × MAD on at least `qc_min_channels` channels. Lighter than R-PeacoQC's defaults — tuned for short single-day acquisitions.""")
code(r"""from scipy.stats import median_abs_deviation

def peacoqc_python(adata_file, channels, time_channel='Time',
                   n_bins=200, mad_limit=8.0, min_channels=3):
    # Returns boolean keep-mask (True = good cell). No-op if 'Time' is missing.
    if time_channel not in list(adata_file.var_names):
        return np.ones(adata_file.n_obs, dtype=bool)
    chans = [c for c in channels if c in list(adata_file.var_names)]
    time_idx = list(adata_file.var_names).index(time_channel)
    sort_idx = np.argsort(adata_file.X[:, time_idx])
    Xs = adata_file.X[sort_idx]
    bins = np.minimum(np.arange(len(sort_idx)) * n_bins // len(sort_idx), n_bins - 1)

    flag_count = np.zeros(n_bins, dtype=int)
    for ch in chans:
        ci = list(adata_file.var_names).index(ch)
        vals = Xs[:, ci]
        bm = np.array([np.median(vals[bins == b]) if (bins == b).any() else np.nan
                       for b in range(n_bins)])
        valid = ~np.isnan(bm)
        if valid.sum() < 2:
            continue
        gm = np.median(bm[valid])
        mad = median_abs_deviation(bm[valid], nan_policy='omit')
        if mad == 0:
            continue
        flag_count[np.abs(bm - gm) > mad_limit * mad] += 1

    bad_bins = flag_count >= min_channels
    keep_sorted = ~bad_bins[bins]
    keep = np.empty(len(sort_idx), dtype=bool)
    keep[sort_idx] = keep_sorted
    return keep


# 'Time' isn't in our reduced var_names by default — to enable QC, you'd need
# to load it as a special channel. For now, QC is a structural placeholder
# for compatibility with the long pipeline; for one-day acquisitions it tends
# to be a no-op (single batch, short run).
print("Note: QC requires a 'Time' channel in adata.var. With io.load_fcs()'s default")
print("filter, Time is dropped. To enable QC, add 'Time' to keep_targets in load_fcs.")
print("Skipping QC for this run — typical for one-day acquisitions.")

adata_qc = adata_tf
print(f"adata_qc shape: {adata_qc.shape}")
""")

# ── 8. FlowSOM ─────────────────────────────────────────────────────────────
md(r"""## 8 · FlowSOM clustering

Two cells: a delta-area sweep over `k` (use this to choose `flowsom_n_clus` in your config), then the final clustering at the chosen `k`.""")
code(r"""from flowsom import FlowSOM

# Type-marker matrix only (state markers excluded from clustering)
type_markers = panel.loc[panel['marker_class'] == 'type', 'target'].tolist()
type_markers = [t for t in type_markers if t in adata_qc.var_names]
print(f"Type markers ({len(type_markers)}): {type_markers}")

X_cluster = adata_qc[:, type_markers].X
DELTA_SUBSAMPLE = cfg.get('delta_area_subsample', 50_000)

rng_da = np.random.default_rng(cfg.get('flowsom_seed', 42))
if X_cluster.shape[0] > DELTA_SUBSAMPLE:
    idx = rng_da.choice(X_cluster.shape[0], DELTA_SUBSAMPLE, replace=False)
    X_delta = X_cluster[np.sort(idx)]
else:
    X_delta = X_cluster

adata_delta = ad.AnnData(X=X_delta, var=pd.DataFrame(index=type_markers))

cluster_range = list(range(5, 36, 5))
wcss = []
print(f"Delta-area sweep on {X_delta.shape[0]:,} cells, k = {cluster_range}")
for k in tqdm(cluster_range, desc='Sweep'):
    fs = FlowSOM(adata_delta, n_clusters=k, cols_to_use=type_markers,
                 xdim=cfg.get('flowsom_xdim', 10), ydim=cfg.get('flowsom_ydim', 10),
                 seed=cfg.get('flowsom_seed', 42))
    labels = fs.metacluster_labels.values
    centres = np.array([X_delta[labels == i].mean(0) for i in np.unique(labels)])
    wcss.append(sum(((X_delta[labels == i] - centres[j]) ** 2).sum()
                    for j, i in enumerate(np.unique(labels))))
deltas = np.diff(wcss) * -1

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(cluster_range, wcss, 'o-'); ax[0].set(xlabel='k', ylabel='WCSS', title='WCSS')
ax[1].plot(cluster_range[1:], deltas, 'o-', color='darkorange')
ax[1].set(xlabel='k', ylabel='ΔWCSS', title='Delta-area (pick the elbow)')
fig.tight_layout()
fig.savefig(OUTPUT_DIR / 'delta_area.png', dpi=120)
plt.show()
print('\nUpdate `flowsom_n_clus` in your config to the elbow value, then run the next cell.')
""")
code(r"""# Final FlowSOM clustering
N_CLUS = cfg['flowsom_n_clus']
fsom = FlowSOM(
    ad.AnnData(X=adata_qc[:, type_markers].X, var=pd.DataFrame(index=type_markers)),
    n_clusters=N_CLUS, cols_to_use=type_markers,
    xdim=cfg.get('flowsom_xdim', 10), ydim=cfg.get('flowsom_ydim', 10),
    seed=cfg.get('flowsom_seed', 42),
)
adata_qc.obs['som_cluster']  = fsom.cluster_labels.values.astype(str)
adata_qc.obs['metacluster']  = fsom.metacluster_labels.values.astype(str)
print(f"FlowSOM: {cfg.get('flowsom_xdim',10)*cfg.get('flowsom_ydim',10)} SOM nodes → {N_CLUS} metaclusters")
print(adata_qc.obs['metacluster'].value_counts().sort_index().to_string())
""")

# ── 9. UMAP ─────────────────────────────────────────────────────────────────
md(r"""## 9 · UMAP — train + project

Fits UMAP on a per-file subsample (fast), then projects all events through the trained model. All type + state markers are used (clustering vs visualisation can disagree, and that's fine).""")
code(r"""import umap

vis_markers = panel.loc[panel['marker_class'].isin(['type', 'state']), 'target'].tolist()
vis_markers = [t for t in vis_markers if t in adata_qc.var_names]

# Subsample per file for the training set
N_TRAIN_PER_FILE = cfg.get('umap_train_n_per_file', 5000)
rng = np.random.default_rng(cfg.get('umap_seed', 42))
train_idx = []
for fname, grp in adata_qc.obs.groupby('filename', observed=True):
    n = min(N_TRAIN_PER_FILE, len(grp))
    train_idx.extend(rng.choice(grp.index.tolist(), size=n, replace=False))
train_idx = sorted(train_idx)
adata_train = adata_qc[train_idx].copy()
print(f"UMAP training set: {adata_train.n_obs:,} cells")

reducer = umap.UMAP(n_neighbors=cfg.get('umap_n_neighbors', 30),
                    min_dist=cfg.get('umap_min_dist', 0.1),
                    random_state=cfg.get('umap_seed', 42), verbose=False)
emb_train = reducer.fit_transform(adata_train[:, vis_markers].X)
print(f"UMAP fit: {emb_train.shape}")

# Project remaining cells
test_mask = ~adata_qc.obs_names.isin(set(adata_train.obs_names))
adata_test = adata_qc[test_mask].copy()
emb_test = reducer.transform(adata_test[:, vis_markers].X) if adata_test.n_obs else np.empty((0,2))

adata_total = ad.concat([adata_train, adata_test])
adata_total.obs_names_make_unique()
adata_total.obsm['X_umap'] = np.vstack([emb_train, emb_test])
print(f"adata_total: {adata_total.n_obs:,} cells with UMAP coords")
""")

# ── 10. Visualisation ──────────────────────────────────────────────────────
md(r"""## 10 · Visualisation

UMAP plots coloured by metadata + each marker, plus a metacluster expression heatmap.""")
code(r"""UMAP_DIR = OUTPUT_DIR / 'UMAP'
UMAP_DIR.mkdir(exist_ok=True)

X = adata_total.obsm['X_umap']
def umap_scatter(values, title, fname, cmap='tab20', is_categorical=True, s=1):
    fig, ax = plt.subplots(figsize=(6, 5))
    if is_categorical:
        cats = pd.Series(values).astype(str)
        levels = sorted(cats.unique())
        c = pd.Series(cats).map({lv: i for i, lv in enumerate(levels)}).to_numpy()
        sc = ax.scatter(X[:,0], X[:,1], c=c, cmap=cmap, s=s, alpha=0.5)
        # tiny legend
        handles = [plt.Line2D([],[], marker='o', linestyle='', color=plt.get_cmap(cmap)(i % plt.get_cmap(cmap).N), label=lv) for i, lv in enumerate(levels)]
        ax.legend(handles=handles, fontsize=7, loc='best', frameon=False, ncol=2)
    else:
        sc = ax.scatter(X[:,0], X[:,1], c=values, cmap='magma', s=s, alpha=0.6)
        plt.colorbar(sc, ax=ax, fraction=0.046)
    ax.set(title=title, xlabel='UMAP1', ylabel='UMAP2'); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(UMAP_DIR / fname, dpi=140); plt.show()

for col in [cfg['subject_col'], cfg['condition_col'], 'metacluster']:
    umap_scatter(adata_total.obs[col].astype(str), col, f"umap_{col}.png")

# Marker overlays
for marker in vis_markers:
    if marker not in adata_total.var_names:
        continue
    vals = adata_total[:, marker].X.flatten()
    umap_scatter(vals, marker, f"umap_marker_{marker}.png", is_categorical=False)
""")
code(r"""# Expression heatmap: median expression per metacluster (Ward-ordered rows)
import scipy.cluster.hierarchy as sch
import seaborn as sns

mc_means = pd.DataFrame(
    {c: adata_qc[adata_qc.obs['metacluster']==c, vis_markers].X.mean(0)
     for c in sorted(adata_qc.obs['metacluster'].unique())},
    index=vis_markers,
).T  # rows = clusters, cols = markers

# Per-marker z-score for visual comparability
mc_z = (mc_means - mc_means.mean(0)) / mc_means.std(0).replace(0, 1)

linkage = sch.linkage(mc_z.values, method='ward')
order = sch.leaves_list(linkage)
mc_z_ord = mc_z.iloc[order]

fig, ax = plt.subplots(figsize=(max(8, 0.4*len(vis_markers)), max(4, 0.35*len(mc_z_ord))))
sns.heatmap(mc_z_ord, cmap='RdBu_r', center=0, vmin=-2.5, vmax=2.5,
            cbar_kws={'label':'z (per marker)'}, ax=ax,
            xticklabels=True, yticklabels=True)
ax.set(xlabel='Marker', ylabel='Metacluster', title='Median expression per metacluster (z-scored)')
plt.xticks(rotation=45, ha='right'); plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'expression_heatmap.png', dpi=140)
plt.show()
""")

# ── 11. Cluster annotation widget ───────────────────────────────────────────
md(r"""## 11 · Cluster annotation (optional)

Quick text-box widget for naming each metacluster. Saves to `cluster_annotations.csv` and propagates to `adata_qc.obs['annotated_cluster']`. Skip this for an automated run; come back to it before publication.""")
code(r"""# Lightweight inline annotation. Re-run to update.
ANN_PATH = OUTPUT_DIR / 'cluster_annotations.csv'
existing = (pd.read_csv(ANN_PATH).set_index('metacluster')['annotation'].to_dict()
            if ANN_PATH.exists() else {})

import ipywidgets as W
clusters_sorted = sorted(adata_qc.obs['metacluster'].unique(), key=int)
boxes = {c: W.Text(value=existing.get(c, ''), placeholder=f'cluster {c}',
                    description=f'mc {c}', layout=W.Layout(width='420px'))
         for c in clusters_sorted}
btn = W.Button(description='Save annotations', button_style='primary')
out = W.Output()

@out.capture(clear_output=True)
def _save(_):
    df = pd.DataFrame({'metacluster': list(boxes.keys()),
                       'annotation': [b.value for b in boxes.values()]})
    df.to_csv(ANN_PATH, index=False)
    mp = df.set_index('metacluster')['annotation'].to_dict()
    adata_qc.obs['annotated_cluster'] = adata_qc.obs['metacluster'].map(mp)
    adata_total.obs['annotated_cluster'] = adata_total.obs['metacluster'].map(mp)
    print(f"Saved {len(df)} annotations → {ANN_PATH}")

btn.on_click(_save)
display(W.VBox(list(boxes.values()) + [btn, out]))
""")

# ── 12. Differential analysis ──────────────────────────────────────────────
md(r"""## 12 · Differential analysis

Donor-paired Wilcoxon vs reference + Friedman omnibus across all conditions, BH-corrected.""")
code(r"""freqs = do.make_frequency_table(
    adata_qc, subject_col=cfg['subject_col'],
    condition_col=cfg['condition_col'],
    cluster_col='metacluster', filename_col=cfg['filename_col'],
)
print(f"Frequency table: {len(freqs)} rows")

paired = do.paired_wilcoxon_vs_reference(
    freqs, subject_col=cfg['subject_col'],
    condition_col=cfg['condition_col'],
    reference=cfg['reference_condition'],
)
friedman = do.friedman_across_conditions(
    freqs, subject_col=cfg['subject_col'],
    condition_col=cfg['condition_col'],
)
print(f"\nPaired Wilcoxon: {len(paired)} rows")
print(f"Friedman:        {len(friedman)} rows")

# Save Excel files (one per comparison + combined + Friedman)
diff_dir = OUTPUT_DIR / 'differential_analysis'
written = do.write_results(diff_dir, paired=paired, friedman=friedman)
for k, p in written.items():
    print(f"  {k:30s} → {p.name}")

paired.head(10)
""")
code(r"""# Per-cluster donor-line plots for the top-ranked clusters
import matplotlib.pyplot as plt

top_clusters = friedman.sort_values('p').head(6)['metacluster'].tolist()
n = len(top_clusters)
fig, axes = plt.subplots(1, n, figsize=(3.2*n, 3.4), sharey=False)
if n == 1: axes = [axes]
for ax, cl in zip(axes, top_clusters):
    sub = freqs[freqs['metacluster']==cl]
    sub = sub.set_index([cfg['subject_col'], cfg['condition_col']])['freq'].unstack()
    # column ordering: reference first
    cols = [cfg['reference_condition']] + [c for c in sub.columns if c != cfg['reference_condition']]
    sub = sub[cols]
    for subj in sub.index:
        ax.plot(sub.columns, sub.loc[subj], 'o-', alpha=0.7, label=subj)
    fr = friedman[friedman['metacluster']==cl].iloc[0]
    ax.set(title=f"mc {cl}  Friedman p={fr['p']:.2g}", xlabel='', ylabel='freq')
    ax.tick_params(axis='x', labelrotation=30); ax.grid(alpha=0.2)
axes[0].legend(fontsize=7, loc='best')
fig.tight_layout()
fig.savefig(OUTPUT_DIR / 'differential_analysis' / 'trajectories_top_clusters.png', dpi=140)
plt.show()
""")

# ── 13. Export ─────────────────────────────────────────────────────────────
md(r"""## 13 · Export""")
code(r"""h5_path = OUTPUT_DIR / f"{cfg['experiment_name']}_oneday_final.h5ad"
# AnnData export — handle sparse if X is sparse
adata_qc.write_h5ad(h5_path)
print(f"Wrote {h5_path}  ({h5_path.stat().st_size/1e6:.1f} MB)")

# Per-sample frequency table for manual inspection
freqs_wide = freqs.pivot_table(
    index=[cfg['subject_col'], cfg['condition_col'], cfg['filename_col']],
    columns='metacluster', values='freq', aggfunc='mean').reset_index()
freqs_wide.to_excel(OUTPUT_DIR / 'cell_cluster_frequencies.xlsx', index=False)
print(f"Wrote {OUTPUT_DIR / 'cell_cluster_frequencies.xlsx'}")

print("\nDone.")
""")

# ── 14. HTML report ────────────────────────────────────────────────────────
md(r"""## 14 · HTML report

Bundles everything in `analysis_output_oneday/` (cofactor review, delta-area, UMAP gallery, expression heatmap, frequency tables, Wilcoxon + Friedman, trajectories, cluster annotations) into one self-contained HTML you can email or share.""")
code(r"""report_path = gro.build_report(cfg)
print(f"\nOpen the report: {report_path}")
""")


# ── compile + write ─────────────────────────────────────────────────────────
nb = nbf.v4.new_notebook(cells=cells)
nb["metadata"] = {
    "kernelspec":   {"display_name": "Python (cytoshrink)", "name": "cytoshrink",
                     "language": "python"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
NB_PATH.write_text(nbf.writes(nb))
print(f"Wrote {NB_PATH}  ({NB_PATH.stat().st_size/1024:.1f} KB)")
