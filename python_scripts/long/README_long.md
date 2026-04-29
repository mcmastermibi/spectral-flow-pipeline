# Spectral Flow Pipeline — long (longitudinal cohort)

Longitudinal flow cytometry analysis pipeline for the McMaster MIBI lab. Takes compensated, CD45 pre-gated FCS files and produces batch-normalised data, FlowSOM clusters, UMAP embeddings, differential abundance results, and functional marker frequencies.

Designed for a paired two-arm longitudinal cohort (baseline → cycle 2 → 12 months, treatments A/B), acquired across multiple batches.

> Sister pipeline: see [`../oneday/README_oneday.md`](../oneday/README_oneday.md) for the **one-day** (single-acquisition) variant — no CytoNorm; flowVS-driven cofactors; donor-paired condition tests.

---

## Pipeline Structure

| Section | Description |
|---|---|
| 0 | Environment setup (one-time) |
| 1 | Imports |
| 2 | Configuration — paths, markers, parameters |
| 3 | Load metadata (`metadata_combined.csv`) |
| 4 | Panel validation |
| 5 | Load FCS files → `adata_raw` |
| 6 | Arcsinh transformation |
| 7 | PeacoQC-inspired time-based QC |
| 8 | CytoNorm batch normalisation |
| 9 | FlowSOM clustering (type markers) + delta-area elbow plot |
| 10 | UMAP (fit on subsample, project all cells) |
| 11 | Visualisation: UMAP plots, expression heatmap, frequency export |
| 11.1 | Cluster annotation widget |
| 12 | Export: `.h5ad` + normalised FCS files |
| 13 | Differential analysis: Wilcoxon, mixed ANOVA, clinical associations |
| 14 | Functional marker analysis: GMM thresholding → per-cluster positivity |

Full section-by-section documentation: [`PIPELINE_OVERVIEW_long.md`](PIPELINE_OVERVIEW_long.md)

---

## Quick Start

**One-time environment setup:**
```bash
conda env create -f ../../environment.yml
conda activate cytoshrink
python -m ipykernel install --user --name cytoshrink --display-name "Python (cytoshrink)"
jupyter lab
```

**Run the notebook:**
Open `python_scripts/long/CYTOSHRINK_long_pipeline.ipynb` and select the **Python (cytoshrink)** kernel.
Edit Section 2 (Configuration) to set your FCS path and metadata columns, then run top to bottom.

Each major section includes a **load cell** at the top — if restarting a kernel mid-pipeline, run the load cell first to restore data from the saved `.h5ad` without re-running everything upstream.

**Generate `metadata_combined.csv` first:**
```bash
python python_scripts/long/00_merge_metadata.py
```

---

## Key Outputs

All outputs are written to `analysis_output/` at the repo root:

| File | Description |
|---|---|
| `cytoshrink_final.h5ad` | Full AnnData: normalised data, UMAP, cluster labels, metadata |
| `Normalised_FCS/` | Per-sample FCS with UMAP coords and metacluster channel appended |
| `cell_cluster_frequencies.xlsx` | Metacluster proportions per sample (+ annotated names if Section 11.1 run) |
| `cluster_annotations.csv` | Manual cluster → cell type name mapping |
| `mixed_anova_results.xlsx` | Mixed ANOVA: condition, treatment, and interaction effects |
| `wilcoxon_*.xlsx` | Paired abundance tests per timepoint transition and treatment arm |
| `spearman_clinical.xlsx` | Cluster frequency correlations with KPS and age |
| `mannwhitney_pdday365.xlsx` | Cluster frequencies by PD event at 365 days |
| `functional_marker_frequencies.xlsx` | Fraction positive per state marker, per cluster, per sample (0–1 proportions) |
| `gmm_thresholds_diagnostic.png` | GMM threshold diagnostic plots for all state markers |
| `UMAP/` | UMAP plots coloured by metadata and marker expression |
| `differential_analysis/` | Wilcoxon / mixed-ANOVA / clinical-association exports |
| `diffcyt_output/` | edgeR DA + limma DS contrasts (R) |
| `CYTOSHRINK_report_<date>.html` | Self-contained interactive report |

---

## Cluster Annotation

After FlowSOM clustering, run **Section 11.1** to label each metacluster with a biological name (e.g. `"CD8 T cell"`). An interactive widget is displayed alongside the expression heatmap. Annotations are saved to `cluster_annotations.csv` and propagated to `adata.obs["annotated_cluster"]`.

Set `meta_col = "annotated_cluster"` in Section 13.1 to use cell type names throughout the differential analysis output.

---

## Functional Marker Analysis

Section 14 fits a 2-component Gaussian Mixture Model to each state marker to determine a positive/negative threshold:

- **Bimodal markers** (GMM peak separation ≥ 0.5 arcsinh): threshold at midpoint between peaks
- **Unimodal/compressed markers**: threshold at mean + 2 × SD of the lower component

`pct_positive` values in `functional_marker_frequencies.xlsx` are **proportions (0–1)**, not percentages (e.g. `0.441` = 44.1% positive).

---

## Environment

Key dependencies (see `../../environment.yml` for full list):

| Package | Purpose |
|---|---|
| Python 3.11 | Runtime |
| anndata / scanpy | Single-cell data structures |
| cytonormpy 1.0.2 | Batch normalisation |
| flowsom | FlowSOM clustering |
| umap-learn | Dimensionality reduction |
| pingouin | Mixed ANOVA, statistical tests |
| fcsparser / fcswrite | FCS file I/O |
| numpy ≥ 2.0 | Numerical arrays |

---

## Folder Layout (this variant)

```
python_scripts/long/
├── README_long.md                    # this file
├── PIPELINE_OVERVIEW_long.md         # section-by-section documentation
├── CYTOSHRINK_long_pipeline.ipynb    # main analysis notebook
├── 00_merge_metadata.py              # merges experimental + clinical metadata
├── export_for_diffcyt.py             # exports CSVs for the R diffcyt step
├── diffcyt_analysis.R                # edgeR / limma differential analysis
├── generate_report.py                # HTML report generator (Section 15)
└── setup_env.sh                      # environment setup commands
```

Inputs (`metadata.csv`, `panel.csv`, `cofactordata.csv`, etc.) live at the repo root. Outputs go to `<repo_root>/analysis_output/`.

---

McMaster MIBI Lab · [mcmastermibi.com](https://mcmastermibi.com)
