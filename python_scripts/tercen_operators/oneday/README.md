# Spectral Flow Pipeline · one-day · Tercen operators

Five Tercen operators that wrap the `oneday` pipeline so it can run as a Tercen workflow. Each is a self-contained folder you can install on tercen.com (and later fhstercen.mcmaster.ca) by pointing Tercen at its GitHub URL.

| Order | Operator | Purpose | Input → Output (Tercen factors) |
|---|---|---|---|
| 1 | [`load_fcs/`](load_fcs) | Read FCS files into Tercen's long-format event table | files → `(.ri = cell, marker, fluorescence value, sample factors)` |
| 2 | [`cofactor_estimate/`](cofactor_estimate) | Per-marker arcsinh cofactor estimation (Python backend) | events → `(marker, cofactor, source)` |
| 3 | [`transform/`](transform) | Apply `asinh(x / cofactor)` per marker | events + cofactors → transformed events |
| 4 | [`cluster_umap/`](cluster_umap) | FlowSOM clustering + UMAP embedding | transformed events → events with `metacluster, umap1, umap2` |
| 5 | [`differential/`](differential) | Donor-paired Wilcoxon + Friedman + RM-ANOVA + paired t | clustered events → significance tables |

## Why operators (vs. the notebook)

Same logic, different runtime. The notebook is great for iterative analysis on one machine; Tercen operators turn the same logic into a UI-driven workflow where collaborators can re-run it on new data without touching Python. Once an operator is published, anyone with Tercen access can drop their FCS files in, wire factors, and get results — including the histogram review and significance plots.

## Repo layout for each operator

```
operator_name/
├── main.py            # Tercen ctx entry point — small, mostly translation
├── lib.py             # Pure-Python computation, importable for unit tests
├── operator.json      # Tercen metadata (name, version, language, description)
├── requirements.txt   # pip dependencies
└── README.md          # what the operator does, how to wire factors in Tercen
```

`lib.py` carries the same functions as the corresponding `python_scripts/oneday/*.py` module so we don't duplicate logic — operators just translate Tercen's `ctx` projection into the function call and back.

## Installation on tercen.com

Once an operator's folder is pushed to a GitHub repo (one repo per operator OR one repo with each subfolder as a release tag — both work), in tercen.com:

1. **Settings → Operators → Install operator**
2. Paste the GitHub URL pointing at the operator folder
3. Tercen builds a Docker container from `requirements.txt` and the operator becomes available in the Step types menu

For multi-operator workflows, install all five then build a workflow that chains them in order.

## Status

| Operator | Status |
|---|---|
| `cofactor_estimate` | scaffolded + implemented (this commit) |
| `load_fcs` | scaffolded; impl pending |
| `transform` | scaffolded; impl pending |
| `cluster_umap` | scaffolded; impl pending |
| `differential` | scaffolded; impl pending |

Implementation is staged so we can validate one operator end-to-end on tercen.com before building the next.
