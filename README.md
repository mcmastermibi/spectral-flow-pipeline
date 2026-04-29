# Spectral Flow Pipeline

Spectral flow cytometry analysis pipelines for the McMaster MIBI lab. Two variants share a common environment and core utilities:

| Variant | Use when… | Entry point |
|---|---|---|
| **long** — longitudinal cohort | Multi-batch acquisition with paired timepoints (e.g. BL → C2 → 12M), two treatment arms, and clinical metadata. CytoNorm batch correction, mixed ANOVA, clinical associations. | [`python_scripts/long/README_long.md`](python_scripts/long/README_long.md) |
| **one-day** — single acquisition | One spectral-flow run, donor-paired condition design (e.g. drug-vs-control). flowVS-driven cofactor selection, no batch normalisation, Friedman + paired Wilcoxon (and parametric companions) for condition effects. | [`python_scripts/oneday/README_oneday.md`](python_scripts/oneday/README_oneday.md) |

Both variants use the same conda environment ([`environment.yml`](environment.yml)) and shared helpers in `python_scripts/lib/`.

---

## Quick Start

**One-time environment setup:**
```bash
conda env create -f environment.yml
conda activate cytoshrink
python -m ipykernel install --user --name cytoshrink --display-name "Python (cytoshrink)"
jupyter lab
```

Then open the notebook for the variant you need:

- Longitudinal: `python_scripts/long/CYTOSHRINK_long_pipeline.ipynb`
- One-day: `python_scripts/oneday/CYTOSHRINK_oneday_pipeline.ipynb`

---

## Repository Layout

```
cytoshrink/
├── README.md                              # this file (router)
├── environment.yml                        # shared conda environment
├── python_scripts/
│   ├── lib/                               # shared helpers (FCS load, FlowSOM, UMAP, GMM)
│   ├── long/                              # longitudinal cohort pipeline
│   │   ├── README_long.md
│   │   ├── PIPELINE_OVERVIEW_long.md
│   │   ├── CYTOSHRINK_long_pipeline.ipynb
│   │   ├── 00_merge_metadata.py
│   │   ├── export_for_diffcyt.py
│   │   ├── diffcyt_analysis.R
│   │   ├── generate_report.py
│   │   └── setup_env.sh
│   └── oneday/                            # single-acquisition pipeline (gdt-style)
│       └── ...                            # to be added
├── R_scripts/                             # original R workflow (longitudinal reference)
└── docs/                                  # training materials
```

Inputs (panel, metadata, cofactors, FCS files) and outputs (`analysis_output/`) live outside the `python_scripts/` folder so both variants can share root-level data when relevant.

---

McMaster MIBI Lab · [mcmastermibi.com](https://mcmastermibi.com)
