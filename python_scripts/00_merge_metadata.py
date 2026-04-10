"""
00_merge_metadata.py
====================
Merges experimental metadata (metadata.csv) with clinical data (HITSlabdata2.csv)
by matching patient_id across both files.

Format difference handled automatically:
  metadata.csv    → patient_id format: 1001-001  (hyphen-separated)
  HITSlabdata2.csv → patient_id format: 1001001   (no hyphen)

Output: /Users/jamiemcnicol/cytoshrink/metadata_combined.csv

Usage:
  python 00_merge_metadata.py
"""

import pandas as pd
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR       = Path("/Users/jamiemcnicol/cytoshrink")
METADATA_CSV   = BASE_DIR / "metadata.csv"
CLINICAL_CSV   = BASE_DIR / "HITSlabdata2.csv"
OUTPUT_CSV     = BASE_DIR / "metadata_combined.csv"

# ── Load files ─────────────────────────────────────────────────────────────
print("Loading metadata.csv ...")
md = pd.read_csv(METADATA_CSV)
print(f"  {len(md)} rows | columns: {list(md.columns)}")

print("Loading HITSlabdata2.csv ...")
clinical = pd.read_csv(CLINICAL_CSV)
print(f"  {len(clinical)} rows | columns: {list(clinical.columns)}")

# ── Normalise patient_id for matching ──────────────────────────────────────
# metadata.csv  → "1001-001"  →  strip hyphen  →  "1001001"
# HITSlabdata2  → "1001001"   (already in this format)

md["_patient_id_key"] = md["patient_id"].astype(str).str.replace("-", "", regex=False)
clinical["_patient_id_key"] = clinical["patient_id"].astype(str).str.replace("-", "", regex=False)

# ── Check coverage before merging ─────────────────────────────────────────
md_patients  = set(md["_patient_id_key"].unique())
clin_patients = set(clinical["_patient_id_key"].unique())

matched   = md_patients & clin_patients
unmatched = md_patients - clin_patients

print(f"\nPatient ID matching:")
print(f"  Unique patients in metadata    : {len(md_patients)}")
print(f"  Unique patients in clinical    : {len(clin_patients)}")
print(f"  Successfully matched           : {len(matched)}")
if unmatched:
    print(f"  ⚠ No clinical match for       : {sorted(unmatched)}")

# ── Rename clinical patient_id to avoid collision, drop join key ───────────
clinical_merge = clinical.drop(columns=["patient_id"]).copy()
# (clinical patient_id is redundant after merge; metadata patient_id is kept)

# ── Left join: keep all metadata rows, attach clinical columns ─────────────
merged = md.merge(clinical_merge, on="_patient_id_key", how="left")
merged = merged.drop(columns=["_patient_id_key"])

# ── Add is_reference column ────────────────────────────────────────────────
# All rows in metadata.csv are Disease (Validation) samples.
# Reference/control FCS files (used to train CytoNorm) have filenames
# starting with "Ref_" and should be added to this file manually, or
# detected from a separate reference FCS directory.
if "is_reference" not in merged.columns:
    merged["is_reference"] = False   # default: all current rows are study samples

# ── Report clinical fill rate ──────────────────────────────────────────────
print(f"\nMerge complete: {len(merged)} rows × {len(merged.columns)} columns")
first_clinical_col = list(clinical.columns)[1]   # first non-patient_id column
fill_rate = merged[first_clinical_col].notna().mean() * 100
print(f"Clinical data fill rate ({first_clinical_col}): {fill_rate:.1f}%")

# ── Save ───────────────────────────────────────────────────────────────────
merged.to_csv(OUTPUT_CSV, index=False)
print(f"\n✓ Saved → {OUTPUT_CSV}")
print(f"\nColumn schema of combined metadata:")
print(f"{'Column':<30} {'Dtype':<15} {'Non-null'}")
print("-" * 60)
for col in merged.columns:
    dtype  = str(merged[col].dtype)
    nonnull = merged[col].notna().sum()
    flag = " ⚠ (some missing)" if nonnull < len(merged) else ""
    print(f"  {col:<28} {dtype:<15} {nonnull}/{len(merged)}{flag}")

print("\nFirst 5 rows:")
print(merged.head().to_string())
