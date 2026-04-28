# Spectral Flow Pipeline — one-day (single-acquisition)

Single-batch spectral flow cytometry analysis for the McMaster MIBI lab. Takes pre-gated FCS files from one acquisition and produces transformed, clustered, embedded data with donor-paired condition tests. No batch-correction step (one batch by construction). Cofactors are auto-estimated with a human-in-the-loop histogram review before transformation.

> Sister pipeline: see [`../long/README_long.md`](../long/README_long.md) for the **long** (longitudinal cohort) variant — CytoNorm, mixed ANOVA, clinical associations.

---

## When to use this variant

- All samples acquired on the same instrument in one run (no inter-day batch effects)
- Donor-paired design: each subject contributes a sample for each condition (e.g. drug-vs-DMSO across N donors)
- You want flowVS-style automated cofactor selection with the option to inspect histograms and override per-marker before downstream analysis
- Examples: drug-treatment screens on PBMCs, ex-vivo stimulation panels, TAC-receptor characterisation panels

For multi-batch / longitudinal cohort designs, use the `long` variant instead.

---

## Pipeline structure

| Section | Step |
|---|---|
| 1 | Imports |
| 2 | Configuration — load YAML |
| 3 | Panel + metadata + FCS load |
| 4 | Cofactor estimation (flowVS or python) |
| 5 | **Cofactor histogram review (iterate)** |
| 6 | Apply cofactors → arcsinh |
| 7 | PeacoQC-inspired time-based QC (optional) |
| 8 | FlowSOM clustering — delta-area sweep + final |
| 9 | UMAP — train on subsample, project all cells |
| 10 | Visualisation: UMAP + expression heatmap |
| 11 | Cluster annotation widget (optional) |
| 12 | Differential analysis: paired Wilcoxon vs reference + Friedman omnibus |
| 13 | Export: `.h5ad` + frequency tables |

> Functional-marker GMM thresholding (the long pipeline's Section 14) will be added as a follow-up.

Section-by-section notes: [`PIPELINE_OVERVIEW_oneday.md`](PIPELINE_OVERVIEW_oneday.md).

---

## Quick start

**One-time environment setup** (shared with the `long` variant):
```bash
conda env create -f ../../environment.yml
conda activate cytoshrink
python -m ipykernel install --user --name cytoshrink --display-name "Python (cytoshrink)"
jupyter lab
```

**Per-experiment setup** — copy the config template and edit:
```bash
cp config_template_oneday.yaml /Volumes/LaCie/<experiment>/config_oneday.yaml
# edit fcs_dir, metadata_csv, panel_csv, marker_type_cols, etc.
```

**Run** — open `CYTOSHRINK_oneday_pipeline.ipynb`, set `CONFIG_PATH` in Section 2 to your YAML, then run top to bottom. Iterate on Section 5 (histogram review) until cofactors look right.

---

## Files in this folder

| File | Purpose |
|---|---|
| `CYTOSHRINK_oneday_pipeline.ipynb` | Main analysis notebook |
| `PIPELINE_OVERVIEW_oneday.md` | Section-by-section documentation |
| `config_template_oneday.yaml` | Drop-in YAML template — copy per experiment |
| `io_oneday.py` | Config loader + flexible panel/metadata/cofactor loaders + FCS → AnnData |
| `cofactors_estimate.py` | flowVS (via `Rscript`) and pure-Python variance-stabilisation backends |
| `cofactors_review.py` | Marker-grid histogram render + `apply_cofactors` arcsinh transform |
| `differential_oneday.py` | Donor-paired Wilcoxon vs reference + Friedman omnibus + BH correction |
| `_build_notebook.py` | Builds the notebook from a Python source-of-truth — run after editing cells |

---

## Cofactor workflow (the new bit)

1. **Estimate** (Section 4) — writes `cofactors.csv`. Two backends:
   - `cofactor_method: flowVS` — calls `flowVS::estParamFlowVS` via `Rscript`. Preferred when R + flowVS are installed.
   - `cofactor_method: python` — pure Python; per-channel grid search of asinh cofactor minimising the median Bartlett K² across equal-density bins (after Azad et al. 2016). No R required.
   - `cofactor_method: load_only` — skips estimation, just reads the existing CSV.
   - flowVS auto-falls back to python if R/flowVS isn't detected.
2. **Review** (Section 5) — renders a marker-grid of `asinh(x / cofactor)` overlaid by file. Cofactor + source annotated per panel. Vertical line at zero (= input value of `cofactor` in linear space).
3. **Adjust** — open `cofactors.csv` and edit any row's `cofactor` value; flag the source as `manual`.
4. **Re-review** — re-run the histogram cell. The pipeline reads `cofactors.csv` from disk every run, so manual edits take effect immediately.
5. **Apply** (Section 6) — `arcsinh(x / cofactor)` in place. Raw values are preserved in `adata.layers['counts']`.

---

## Power for paired tests

With *n* donors and *k* conditions paired per donor, the smallest achievable Wilcoxon paired *p*-value is `1 / 2^(n−1)`:

| n donors | min paired Wilcoxon *p* | min Friedman *p* (k=4) |
|---|---|---|
| 3 | 0.25 | ~0.12 |
| 4 | 0.125 | ~0.05 |
| 5 | 0.0625 | ~0.02 |
| 6 | 0.0313 | ~0.005 |

For the gdt run (n=3) you should expect to interpret effect sizes (`median_diff`) and the Friedman *p* directly rather than rely on FDR-significant calls. Add donors if you want BH-corrected statistical significance.

---

## Tercen wrapping (next phase)

Pipeline is structured so each block becomes a Tercen operator without rework:

- `load_fcs_op` — FCS + metadata + panel → events table
- `cofactor_estimate_op` — events → cofactors table
- `cofactor_review_op` — events + cofactors → review plot
- `transform_op` — events + cofactors → transformed events
- `cluster_umap_op` — transformed events → events with cluster + UMAP cols
- `differential_op` — clustered events + metadata → stats tables

Phase B: test the workflow on tercen.com. Phase C: deploy to fhstercen.mcmaster.ca.

---

McMaster MIBI Lab · [mcmastermibi.com](https://mcmastermibi.com)
