# Spectral Flow Pipeline · one-day · Overview

Section-by-section reference for `CYTOSHRINK_oneday_pipeline.ipynb`. Section numbers mirror the notebook's markdown headers.

**Inputs:** pre-gated FCS files + `metadata.csv` + `panel.csv` + a `config_oneday.yaml`.
**Outputs:** `<output_dir>/` containing `cofactors.csv`, `cofactor_review.png`, `delta_area.png`, `expression_heatmap.png`, `UMAP/`, `differential_analysis/*.xlsx`, `cell_cluster_frequencies.xlsx`, `<exp>_oneday_final.h5ad`.

---

## 1 · Imports

Adds the `oneday/` folder to `sys.path` and imports the helpers (`io_oneday`, `cofactors_estimate`, `cofactors_review`, `differential_oneday`) plus the usual scientific stack.

## 2 · Configuration

`io.load_config(CONFIG_PATH)` — parses the YAML, expands `~` and env-vars, resolves relative paths against the YAML's folder, and applies defaults. Output dir is **not** created until `io.ensure_output_dir(cfg)` is called (so the same config can be parsed without the volume mounted).

Set `CONFIG_PATH` in this section's first code cell to your experiment's YAML file.

## 3 · Panel + metadata + FCS load

- `io.load_panel(cfg)` — reads the panel CSV (handles both gdt-style `Target,Fluorochrome` and long-pipeline `,fcs_colname,antigen,marker_class` formats), opens the first FCS file, and aligns each panel row to the FCS antigen names ($PnS) using canonical alias matching. Parenthesised aliases (`CD185 (CXCR5)` → `CXCR5`, `LAG-3 (CD223)` → `LAG3`) are handled automatically. The returned DataFrame has columns `target, fluorochrome, fcs_colname, panel_target_raw, marker_class`. `target` matches `adata.var_names`.
- `io.load_metadata(cfg)` — reads `metadata.csv`. If a `filename` column is missing, fuzzy-matches each row to an FCS file via `subject × condition` token containment (with macOS resource-fork files like `._*.fcs` skipped). Adds the `filename` column.
- `io.load_fcs(cfg, metadata, panel)` — reads each FCS file, restricts to non-excluded markers from the panel, drops Time/FSC/SSC/AF channels, and returns one stacked AnnData. Raw values are preserved in `adata.layers['counts']`.

## 4 · Cofactor estimation

`ce.estimate_cofactors(cfg, metadata, panel, adata=adata_raw)` runs the configured backend and writes `cofactors.csv`:

- `cofactor_method: flowVS` — writes a small R script and runs it via `Rscript` subprocess. The script calls `flowCore::read.flowSet` then `flowVS::estParamFlowVS` and dumps cofactors to a CSV that we read back. Falls back to the Python backend if R or flowVS isn't installed.
- `cofactor_method: python` — pure NumPy/SciPy. For each marker, grid-search asinh cofactor minimising the **median** Bartlett's K² across equal-density bins (after Azad et al. 2016 — using the median rather than the sum makes the score robust to a handful of saturated bins, which otherwise pull tiny cofactors to look optimal).
- `cofactor_method: load_only` — skip estimation, just read `cofactors.csv` from disk.

Output schema: `target, fluorochrome, fcs_colname, cofactor, source` where `source` is `flowVS` / `python` / `manual` / `inherited` (the latter when bridging an old cytoshrink-format CSV).

## 5 · Cofactor histogram review (iterate)

`cr.review_cofactors(adata_raw, cofactors, OUTPUT_DIR)` renders a marker-grid of `asinh(x / cofactor)` histograms overlaid by file:

- one panel per marker
- vertical line at zero (the asinh of the input cofactor value)
- cofactor + source annotated in the corner
- title coloured red (heuristic) when the negative population peak appears far from zero

Workflow: re-run this cell, edit any rows of `cofactors.csv` that look off, re-run again. The cell starts by re-reading the CSV from disk so manual edits take effect immediately.

Saves `cofactor_review.png` (and optionally a Plotly HTML) for sharing.

## 6 · Apply cofactors

`cr.apply_cofactors(adata_tf, cofactors)` — `adata.X = arcsinh(adata.layers['counts'] / cofactor)`, per-channel. The raw values stay available in `adata.layers['counts']` so the cofactors can be revised on top of the same AnnData without reloading FCS.

## 7 · PeacoQC-inspired QC

Time-bins each file's events and flags bins where the running median deviates from the global median by `qc_mad`× MAD on at least `qc_min_channels` channels. **Note:** `io.load_fcs` drops `Time` from `adata.var` by default, so this section is a structural placeholder for one-day acquisitions where QC is rarely needed. To enable: extend `io.load_fcs`'s `keep_targets` to retain `Time`, then re-run.

## 8 · FlowSOM clustering

Two cells:

1. **Delta-area sweep** — runs FlowSOM at `k = 5, 10, 15, ..., 35` on a subsample (`delta_area_subsample`, default 50,000 cells), plots WCSS and ΔWCSS, saves `delta_area.png`. Use this to choose a sensible `flowsom_n_clus` for your data.
2. **Final clustering** — runs FlowSOM at the chosen `k` on the full transformed dataset using only the `type` markers. Adds `som_cluster` and `metacluster` columns to `adata.obs`.

## 9 · UMAP

Subsamples each file to `umap_train_n_per_file` cells (default 5,000), fits UMAP using all `type + state` markers, then projects all remaining events through the trained model. Result is `adata_total` with `obsm['X_umap']`.

## 10 · Visualisation

UMAP scatter plots saved per metadata column (subject, condition, metacluster) and per marker (one PNG each in `OUTPUT_DIR/UMAP/`). Plus a metacluster expression heatmap (Ward-ordered rows, z-scored per marker) saved as `expression_heatmap.png`.

## 11 · Cluster annotation (optional)

`ipywidgets` text-box widget — type a name per metacluster, click Save. Annotations written to `cluster_annotations.csv` and propagated to `adata.obs['annotated_cluster']`.

## 12 · Differential analysis

- `do.make_frequency_table(adata, ...)` — long-format per-sample, per-cluster cell frequencies.
- `do.paired_wilcoxon_vs_reference(freqs, ..., reference='DMSO')` — paired Wilcoxon signed-rank: each non-reference condition vs the reference, with subjects (donors) as paired units. BH-corrected across cluster × comparison.
- `do.friedman_across_conditions(freqs, ...)` — Friedman omnibus across all conditions per cluster, BH-corrected.
- `do.write_results(...)` — saves Excel files: one per comparison + a combined sheet + the Friedman table, all in `differential_analysis/`. A trajectory plot of the top-ranked clusters is rendered alongside.

## 13 · Export

- `<exp>_oneday_final.h5ad` — full AnnData with cluster labels and UMAP coords
- `cell_cluster_frequencies.xlsx` — wide-format frequency table for manual inspection / sharing

---

## Future work (not yet wired)

- **Section 14 — GMM functional-marker thresholding** (long pipeline equivalent). The `differential_oneday` module already includes `make_functional_table` + `paired_wilcoxon_func` to operate on `{marker}_pos` columns once the GMM section is added.
- **Tercen operator wrappers** — split the helper modules into operator templates for tercen.com and fhstercen.mcmaster.ca deployment.
