#!/usr/bin/env bash
# =============================================================================
# CYTOSHRINK — Conda Environment Setup (Apple Silicon / Miniconda)
# Run each block in your Terminal, in order.
# =============================================================================

# ── 1. Confirm you're running native arm64 (not Rosetta) ──────────────────
#    Expected output: arm64
uname -m

# ── 2. Make sure conda-forge is set as the priority channel ───────────────
conda config --add channels conda-forge
conda config --set channel_priority strict

# ── 3. Create the environment from the YAML file ──────────────────────────
#    This takes ~5–10 minutes the first time.
conda env create -f /Users/jamiemcnicol/cytoshrink/environment.yml

# ── 4. Activate the environment ───────────────────────────────────────────
conda activate cytoshrink

# ── 5. Verify key packages installed correctly ────────────────────────────
python - << 'EOF'
import platform, sys
print(f"Python     : {sys.version}")
print(f"Platform   : {platform.machine()}")   # should be arm64

import numpy, pandas, anndata, scanpy, umap, fcsparser, flowsom, cytonormpy
import cytonormpy as cnp

print(f"numpy      : {numpy.__version__}")
print(f"pandas     : {pandas.__version__}")
print(f"anndata    : {anndata.__version__}")
print(f"scanpy     : {scanpy.__version__}")
print(f"umap-learn : {umap.__version__}")
print(f"fcsparser  : {fcsparser.__version__}")

# flowsom and cytonormpy don't always expose __version__, just check import
print("flowsom    : OK")
print("cytonormpy : OK")
print("\n✓ Environment verified.")
EOF

# ── 6. Register the env as a Jupyter kernel ───────────────────────────────
python -m ipykernel install --user --name cytoshrink --display-name "Python (cytoshrink)"

# ── 7. Launch JupyterLab ──────────────────────────────────────────────────
#    Then open:  python_scripts/long/CYTOSHRINK_long_pipeline.ipynb
#    Select kernel:  Python (cytoshrink)
jupyter lab /Users/jamiemcnicol/cytoshrink/python_scripts/long/CYTOSHRINK_long_pipeline.ipynb

# =============================================================================
# TROUBLESHOOTING
# =============================================================================
#
# If step 3 fails with "conflicts" errors:
#   conda env create -f /Users/jamiemcnicol/cytoshrink/environment.yml --solver=libmamba
#   (install mamba first with: conda install -n base conda-libmamba-solver)
#
# If umap-learn fails at runtime with a numba/llvmlite error:
#   conda install -n cytoshrink -c conda-forge numba llvmlite --force-reinstall
#
# If flowsom or cytonormpy fail to import after pip install:
#   conda activate cytoshrink
#   pip install --upgrade flowsom cytonormpy
#
# To update the environment later (e.g. after editing environment.yml):
#   conda env update -n cytoshrink -f /Users/jamiemcnicol/cytoshrink/environment.yml --prune
#
# To remove and recreate from scratch:
#   conda env remove -n cytoshrink
#   conda env create -f /Users/jamiemcnicol/cytoshrink/environment.yml
