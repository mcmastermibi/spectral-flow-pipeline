"""
export_for_diffcyt.py
=====================
Exports data from CYTOSHRINK pipeline outputs into CSV files
suitable for diffcyt differential analysis in R.

Outputs written to:  analysis_output/diffcyt_output/
  counts_wide.csv   – DA input:  rows = metacluster, cols = sample_id, values = n_cells
  funcstate_wide.csv– DS input:  rows = metacluster×marker, cols = sample_id, values = pct_positive
  sample_meta.csv   – sample metadata (sample_id, patient_id, condition, treatment)
  cluster_meta.csv  – cluster metadata (metacluster, annotated_cluster)

Only BL / C2 / 12M conditions are exported (DP and Control excluded).
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
REPO_ROOT    = SCRIPT_DIR.parent.parent      # python_scripts/long/ → python_scripts/ → repo root
ANALYSIS_DIR = REPO_ROOT / "analysis_output"
OUT_DIR      = ANALYSIS_DIR / "diffcyt_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FREQ_XLSX  = ANALYSIS_DIR / "cell_cluster_frequencies.xlsx"
FUNC_XLSX  = ANALYSIS_DIR / "functional_marker_frequencies.xlsx"

KEEP_CONDITIONS = {"BL", "C2", "12M"}

# ── load data ──────────────────────────────────────────────────────────────────
print("Loading cell_cluster_frequencies.xlsx …")
freq = pd.read_excel(FREQ_XLSX)

print("Loading functional_marker_frequencies.xlsx …")
func = pd.read_excel(FUNC_XLSX)

# ── filter to main study conditions ───────────────────────────────────────────
freq = freq[freq["condition"].isin(KEEP_CONDITIONS)].copy()
func = func[func["condition"].isin(KEEP_CONDITIONS)].copy()

print(f"After filtering: {freq['sample_id'].nunique()} samples, "
      f"{freq['metacluster'].nunique()} metaclusters")

# ── 1. sample_meta.csv ────────────────────────────────────────────────────────
sample_meta = (
    freq[["sample_id", "patient_id", "condition", "treatment"]]
    .drop_duplicates()
    .sort_values(["condition", "patient_id"])
    .reset_index(drop=True)
)
sample_meta.to_csv(OUT_DIR / "sample_meta.csv", index=False)
print(f"Wrote sample_meta.csv  ({len(sample_meta)} rows)")

# ── 2. cluster_meta.csv ───────────────────────────────────────────────────────
cluster_meta = (
    freq[["metacluster", "annotated_cluster"]]
    .drop_duplicates()
    .sort_values("metacluster")
    .reset_index(drop=True)
)
# Create a unique display label: prepend metacluster id so duplicates are distinguishable
# (metaclusters 2 and 8 both map to "iNKT-like")
cluster_meta["cluster_label"] = (
    cluster_meta["metacluster"].astype(str) + "_" + cluster_meta["annotated_cluster"]
)
cluster_meta.to_csv(OUT_DIR / "cluster_meta.csv", index=False)
print(f"Wrote cluster_meta.csv  ({len(cluster_meta)} metaclusters)")

# ── 3. counts_wide.csv (DA input) ─────────────────────────────────────────────
# Ensure every (metacluster, sample_id) combination is present; fill missing with 0
all_samples  = freq["sample_id"].unique()
all_clusters = cluster_meta["metacluster"].values

counts_wide = (
    freq.pivot_table(
        index="metacluster", columns="sample_id", values="n_cells",
        aggfunc="sum", fill_value=0
    )
    .reindex(index=all_clusters, fill_value=0)
    .reindex(columns=sorted(all_samples), fill_value=0)
)
counts_wide.index.name = "metacluster"
counts_wide.to_csv(OUT_DIR / "counts_wide.csv")
print(f"Wrote counts_wide.csv  ({counts_wide.shape[0]} clusters × {counts_wide.shape[1]} samples)")

# ── 4. funcstate_wide.csv (DS input) ──────────────────────────────────────────
# Rows = metacluster × marker;  cols = sample_id;  values = pct_positive (0–1)
# Convert pct_positive to number of positive cells for a count-based representation
# (pct_positive × n_cells gives n_positive; we store pct_positive for limma)

funcstate_wide = func.pivot_table(
    index=["metacluster", "marker"], columns="sample_id",
    values="pct_positive", aggfunc="mean"
).reindex(columns=sorted(func["sample_id"].unique()))

# Fill NaN with 0 (cluster not observed in that sample)
funcstate_wide = funcstate_wide.fillna(0)
funcstate_wide.to_csv(OUT_DIR / "funcstate_wide.csv")
print(f"Wrote funcstate_wide.csv  ({funcstate_wide.shape[0]} cluster×marker rows × {funcstate_wide.shape[1]} samples)")

# ── 5. paired_patients.csv – patients with ≥2 paired timepoints ───────────────
# Used by R script to filter paired contrasts
tp_count = (
    freq[["patient_id", "condition"]]
    .drop_duplicates()
    .groupby("patient_id")["condition"]
    .apply(lambda x: sorted(x.tolist()))
    .reset_index()
)
tp_count.columns = ["patient_id", "conditions"]
tp_count["conditions"] = tp_count["conditions"].apply(lambda x: "|".join(x))

has_BL_C2  = tp_count[tp_count["conditions"].str.contains("BL") &
                       tp_count["conditions"].str.contains("C2")]["patient_id"].tolist()
has_BL_12M = tp_count[tp_count["conditions"].str.contains("BL") &
                       tp_count["conditions"].str.contains("12M")]["patient_id"].tolist()

pd.DataFrame({"patient_id": has_BL_C2,
              "contrast": "BL_vs_C2"}).to_csv(OUT_DIR / "paired_BL_C2.csv", index=False)
pd.DataFrame({"patient_id": has_BL_12M,
              "contrast": "BL_vs_12M"}).to_csv(OUT_DIR / "paired_BL_12M.csv", index=False)

print(f"Wrote paired_BL_C2.csv   ({len(has_BL_C2)} patients)")
print(f"Wrote paired_BL_12M.csv  ({len(has_BL_12M)} patients)")
print("\nExport complete.  Files written to:", OUT_DIR)
