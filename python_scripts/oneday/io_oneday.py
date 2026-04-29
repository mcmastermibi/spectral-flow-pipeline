"""
io_oneday.py
============
I/O layer for the CYTOSHRINK oneday (single-acquisition) pipeline.

Loads:
    * config_oneday.yaml
    * metadata.csv  (handles both flat experimental tables and
                     longitudinal-style csvs from the long pipeline)
    * panel.csv     (handles both gdt-style 'Target,Fluorochrome' and the
                     long-pipeline ',fcs_colname,antigen,marker_class' formats)
    * cofactors.csv (handles both gdt-style + long-pipeline formats)
    * FCS files     → AnnData

Public API
----------
load_config(path)                            -> dict
load_panel(config)                           -> pd.DataFrame  (canonical schema)
load_metadata(config, fcs_dir=None)          -> pd.DataFrame
load_cofactors(config, panel)                -> pd.DataFrame  (canonical schema)
write_cofactors(path, df)                    -> None
load_fcs(config, metadata, panel)            -> anndata.AnnData

Canonical schemas
-----------------
panel:      [target, fluorochrome, fcs_colname, marker_class]
                target       — biological name as it appears in the FCS file's
                               $PnS (also used as adata.var_names)
                fluorochrome — short detector name (e.g. 'BV605')
                fcs_colname  — full $PnN as written in the FCS (e.g. 'BV605-A')
                marker_class — 'type' | 'state' | 'exclude' | 'none'

cofactors:  [target, fluorochrome, fcs_colname, cofactor, source]
                source — 'flowVS' | 'python' | 'manual' | 'inherited'

metadata:   user-provided columns + 'filename' (added if absent)

Authoring conventions
---------------------
- All file paths in the config may be relative to the YAML's directory; we
  resolve to absolute on load.
- All user-facing warnings go through the `_warn()` helper which prefixes
  '[oneday]' so they're easy to grep in logs.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import yaml  # PyYAML
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "PyYAML is required. Install with `pip install pyyaml` or add 'pyyaml' "
        "to environment.yml."
    ) from e


# ── small utilities ─────────────────────────────────────────────────────────

def _warn(msg: str) -> None:
    warnings.warn(f"[oneday] {msg}", stacklevel=2)


def _expand(p: str | os.PathLike, base: Path | None = None) -> Path:
    """Expand ~ and ${ENV}, then resolve relative to `base` (config dir) if given."""
    s = os.path.expandvars(os.path.expanduser(str(p)))
    pp = Path(s)
    if not pp.is_absolute() and base is not None:
        pp = (base / pp).resolve()
    return pp


_NORM_RE = re.compile(r"[^a-z0-9]+")


def _canonical(name: str) -> str:
    """Aggressive lower-case + alphanumeric-only normalisation."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    return _NORM_RE.sub("", str(name).lower())


def _canonical_aliases(name: str) -> set[str]:
    """All canonical forms of a marker name a user might write.

    Returns the canonical form of the whole string AND of any
    parenthesised aliases. So 'CD185 (CXCR5)' maps to {'cd185cxcr5',
    'cd185', 'cxcr5'} — any of which can match against a config or FCS
    column name.

    Examples
    --------
    >>> _canonical_aliases('CD185 (CXCR5)')  ⊇  {'cd185', 'cxcr5'}
    >>> _canonical_aliases('NKp44 (CD336)')  ⊇  {'nkp44', 'cd336'}
    >>> _canonical_aliases('TCR V_2')        ⊇  {'tcrv2'}
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return set()
    s = str(name)
    out = {_canonical(s)}
    out.add(_canonical(re.sub(r"\([^)]*\)", " ", s)))   # without parens
    for alias in re.findall(r"\(([^)]*)\)", s):         # parens contents
        out.add(_canonical(alias))
    return {x for x in out if x}


def _strip_detector_suffix(name: str) -> str:
    """Drop a trailing '-A' / '-H' (channel parameter) from a detector name."""
    return re.sub(r"[-_][AH]$", "", str(name))


def _list_fcs(fcs_dir: Path) -> list[str]:
    """List FCS basenames in a directory, ignoring macOS resource forks."""
    return sorted(p.name for p in fcs_dir.glob("*.fcs")
                  if not p.name.startswith("._"))


# ── config ──────────────────────────────────────────────────────────────────

def load_config(path: str | os.PathLike) -> dict[str, Any]:
    """Load YAML config and resolve all paths relative to the YAML's folder."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")

    with path.open("r") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    cfg["__config_path__"] = path
    cfg_dir = path.parent

    # path-like keys (resolve relative to config dir)
    for key in ("fcs_dir", "metadata_csv", "panel_csv", "cofactors_csv", "output_dir"):
        if cfg.get(key):
            cfg[key] = _expand(cfg[key], cfg_dir)

    # defaults
    cfg.setdefault("filename_col", "filename")
    cfg.setdefault("extra_metadata_cols", [])
    cfg.setdefault("marker_type_cols", [])
    cfg.setdefault("marker_state_cols", [])
    cfg.setdefault("markers_exclude", [])
    cfg.setdefault("cofactor_method", "flowVS")
    cfg.setdefault("cofactor_python_grid",
                   [50, 100, 200, 500, 800, 1500, 3000, 5000, 8000, 12000, 20000])
    cfg.setdefault("cofactor_subsample_per_file", 20000)
    cfg.setdefault("qc_n_bins", 200)
    cfg.setdefault("qc_mad", 8)
    cfg.setdefault("qc_min_channels", 3)
    cfg.setdefault("flowsom_n_clus", 20)
    cfg.setdefault("flowsom_xdim", 10)
    cfg.setdefault("flowsom_ydim", 10)
    cfg.setdefault("flowsom_seed", 42)
    cfg.setdefault("delta_area_subsample", 50_000)
    cfg.setdefault("umap_train_n_per_file", 5_000)
    cfg.setdefault("umap_n_neighbors", 30)
    cfg.setdefault("umap_min_dist", 0.1)
    cfg.setdefault("umap_seed", 42)
    cfg.setdefault("max_cells_per_file", None)
    cfg.setdefault("gmm_min_separation", 0.5)
    cfg.setdefault("gmm_tail_sd", 2.0)
    cfg.setdefault("experiment_name", "experiment")

    # output dir is created lazily by ensure_output_dir() so a config file with
    # an offline/remote output path doesn't fail at load time.

    # validation
    if cfg["cofactor_method"] not in ("flowVS", "python", "load_only"):
        raise ValueError(f"cofactor_method must be flowVS|python|load_only, "
                         f"got {cfg['cofactor_method']!r}")

    return cfg


def ensure_output_dir(config: dict[str, Any]) -> Path:
    """Create config['output_dir'] (and parents) and return it as a Path.

    Pipeline calls this before its first write. Splitting it out of load_config
    means a config can be parsed and inspected even when the output volume
    isn't currently mounted (e.g. previewing a config in CI / Tercen).
    """
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    return out


# ── panel ───────────────────────────────────────────────────────────────────

def load_panel(config: dict[str, Any]) -> pd.DataFrame:
    """Load panel CSV in either supported format. Aligns panel rows against
    the first FCS file in `fcs_dir` so the returned `target` column matches
    the FCS antigen names (== adata.var_names downstream).

    Output columns
    --------------
    target            — FCS antigen name ($PnS); also adata.var_names
    fluorochrome      — short detector name (e.g. 'BV605')
    fcs_colname       — FCS detector name ($PnN, e.g. 'BV605-A')
    panel_target_raw  — the marker name as written in panel.csv (traceability)
    marker_class      — 'type' | 'state' | 'exclude' | 'none'

    Matching is canonical (case-insensitive, alphanumeric-only) and tries
    parenthesised aliases:  panel row 'CD185 (CXCR5)' will match an FCS
    column named 'CXCR5' or 'CD185'.
    """
    panel_path = Path(config["panel_csv"])
    fcs_dir    = Path(config["fcs_dir"])
    if not panel_path.is_file():
        raise FileNotFoundError(f"panel_csv not found: {panel_path}")

    raw = pd.read_csv(panel_path)
    cols_lower = {c.lower(): c for c in raw.columns}

    # detect format
    has_target_fluor = ("target" in cols_lower and "fluorochrome" in cols_lower)
    has_long_format  = ("fcs_colname" in cols_lower and "antigen" in cols_lower)

    if has_target_fluor:
        panel_raw = pd.DataFrame({
            "panel_target_raw": raw[cols_lower["target"]].astype(str).str.strip(),
            "fluorochrome":     raw[cols_lower["fluorochrome"]].astype(str).str.strip(),
            "fcs_colname":      pd.NA,
        })
    elif has_long_format:
        panel_raw = pd.DataFrame({
            "panel_target_raw": raw[cols_lower["antigen"]].astype(str).str.strip(),
            "fluorochrome":     raw[cols_lower["fcs_colname"]].astype(str)
                                .str.strip().map(_strip_detector_suffix),
            "fcs_colname":      raw[cols_lower["fcs_colname"]].astype(str).str.strip(),
        })
    else:
        raise ValueError(
            f"panel_csv {panel_path.name} must have either columns "
            f"['Target','Fluorochrome'] or ['fcs_colname','antigen']. Got: "
            f"{list(raw.columns)}"
        )

    # drop NaN-like rows
    panel_raw = panel_raw[~panel_raw["panel_target_raw"].str.lower()
                           .isin(["#n/a", "nan", "none", ""])].reset_index(drop=True)

    # peek at first FCS for $PnS / $PnN — source of truth for column names
    fcs_files = _list_fcs(fcs_dir)
    if not fcs_files:
        raise FileNotFoundError(f"no .fcs files in {fcs_dir} (excluding ._ resource forks)")

    import fcsparser
    meta = fcsparser.parse(str(fcs_dir / fcs_files[0]),
                           reformat_meta=True, meta_data_only=True)
    chan = meta["_channels_"]
    pn_n = chan["$PnN"].astype(str).str.strip().tolist()
    pn_s = chan["$PnS"].astype(str).str.strip().tolist()

    # canonical-alias index over the FCS-side antigen names
    fcs_alias_to_idx: dict[str, int] = {}
    for i, antigen in enumerate(pn_s):
        for a in _canonical_aliases(antigen):
            fcs_alias_to_idx.setdefault(a, i)
    # also let detector names be matched (some panels list only detector)
    fcs_det_alias_to_idx: dict[str, int] = {}
    for i, det in enumerate(pn_n):
        for a in _canonical_aliases(_strip_detector_suffix(det)):
            fcs_det_alias_to_idx.setdefault(a, i)

    aligned: list[dict[str, Any]] = []
    unmatched_panel: list[str] = []
    for _, row in panel_raw.iterrows():
        candidates = (_canonical_aliases(row["panel_target_raw"])
                      | _canonical_aliases(row["fluorochrome"]))
        idx = next((fcs_alias_to_idx[a] for a in candidates
                    if a in fcs_alias_to_idx), None)
        if idx is None:
            idx = next((fcs_det_alias_to_idx[a] for a in candidates
                        if a in fcs_det_alias_to_idx), None)
        if idx is None:
            unmatched_panel.append(row["panel_target_raw"])
            continue
        aligned.append({
            "target":           pn_s[idx],
            "fluorochrome":     row["fluorochrome"] or _strip_detector_suffix(pn_n[idx]),
            "fcs_colname":      pn_n[idx],
            "panel_target_raw": row["panel_target_raw"],
        })
    if unmatched_panel:
        _warn(f"panel rows not found in FCS file {fcs_files[0]!r}: {unmatched_panel}")

    df = pd.DataFrame(aligned)

    # marker_class assignment using FCS-side antigen + alias matching
    type_aliases  = {a for m in config["marker_type_cols"]  for a in _canonical_aliases(m)}
    state_aliases = {a for m in config["marker_state_cols"] for a in _canonical_aliases(m)}
    excl_aliases  = {a for m in config["markers_exclude"]   for a in _canonical_aliases(m)}

    def _classify(target: str) -> str:
        a = _canonical_aliases(target)
        if a & excl_aliases:  return "exclude"
        if a & type_aliases:  return "type"
        if a & state_aliases: return "state"
        return "none"

    df["marker_class"] = df["target"].map(_classify)

    # warn about config markers that have no panel + FCS row
    matched_aliases = {a for t in df["target"] for a in _canonical_aliases(t)}
    for label, requested in (("type", config["marker_type_cols"]),
                             ("state", config["marker_state_cols"]),
                             ("exclude", config["markers_exclude"])):
        missing = [m for m in requested
                   if not (_canonical_aliases(m) & matched_aliases)]
        if missing:
            _warn(f"{label} markers not found in panel ∩ FCS: {missing}")

    return df.reset_index(drop=True)


# ── metadata ────────────────────────────────────────────────────────────────

def load_metadata(config: dict[str, Any], fcs_dir: Path | None = None) -> pd.DataFrame:
    """Load metadata CSV. If `filename` column is absent, fuzzy-match each row
    to an FCS file via subject × condition tokens.

    Returns a DataFrame guaranteed to contain `filename` (basename only, no path).
    """
    path = Path(config["metadata_csv"])
    if not path.is_file():
        raise FileNotFoundError(f"metadata_csv not found: {path}")

    md = pd.read_csv(path)
    md.columns = [c.strip() for c in md.columns]

    fname_col   = config["filename_col"]
    subject_col = config["subject_col"]
    cond_col    = config["condition_col"]

    for c in (subject_col, cond_col):
        if c not in md.columns:
            raise ValueError(f"metadata_csv missing required column: {c!r}. "
                             f"Available: {list(md.columns)}")

    if fname_col in md.columns and md[fname_col].notna().all():
        return md

    # fuzzy match
    fcs_dir = Path(fcs_dir or config["fcs_dir"])
    if not fcs_dir.is_dir():
        raise FileNotFoundError(f"fcs_dir not found: {fcs_dir}")

    fcs_files = _list_fcs(fcs_dir)
    if not fcs_files:
        raise FileNotFoundError(f"no .fcs files in {fcs_dir} (excluding ._ resource forks)")

    fcs_canon = {f: _canonical(Path(f).stem) for f in fcs_files}

    matched: list[str | None] = []
    for _, row in md.iterrows():
        subj_c = _canonical(row[subject_col])
        cond_c = _canonical(row[cond_col])
        # require both tokens to be substrings of the canonicalised filename
        hits = [f for f, fc in fcs_canon.items()
                if subj_c and cond_c and subj_c in fc and cond_c in fc]
        if len(hits) == 1:
            matched.append(hits[0])
        elif len(hits) > 1:
            # ambiguous — pick shortest filename (most specific)
            matched.append(sorted(hits, key=len)[0])
            _warn(f"multiple FCS matches for {subj_c!r}×{cond_c!r}: {hits}; "
                  f"using {matched[-1]!r}")
        else:
            matched.append(None)

    md = md.copy()
    md[fname_col] = matched

    n_missing = md[fname_col].isna().sum()
    if n_missing:
        _warn(f"could not match {n_missing} metadata row(s) to an FCS file: "
              f"{md[md[fname_col].isna()][[subject_col, cond_col]].to_dict('records')}")
    n_unused = len(fcs_files) - md[fname_col].notna().sum()
    if n_unused > 0:
        used = set(md[fname_col].dropna())
        _warn(f"{n_unused} FCS file(s) not referenced by metadata: "
              f"{sorted(set(fcs_files) - used)}")

    return md


# ── cofactors ───────────────────────────────────────────────────────────────

_COFACTOR_SCHEMA = ["target", "fluorochrome", "fcs_colname", "cofactor", "source"]


def load_cofactors(config: dict[str, Any], panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load cofactors CSV in either format. Returns canonical schema.

    Old (cytoshrink) format: index column, then 'markerstotransform' (a detector
    like 'BUV395-A'), then 'cofactors'. We bridge the detector to a target via
    `panel` (if provided) so the returned table is target-keyed.

    New format: target, fluorochrome, fcs_colname, cofactor, source — passed
    through with light validation.
    """
    path = Path(config["cofactors_csv"])
    if not path.is_file():
        raise FileNotFoundError(f"cofactors_csv not found: {path}")

    raw = pd.read_csv(path)
    cols_lower = {c.lower(): c for c in raw.columns}

    if "markerstotransform" in cols_lower and "cofactors" in cols_lower:
        # old format — bridge via panel
        df = pd.DataFrame({
            "fcs_colname": raw[cols_lower["markerstotransform"]].astype(str).str.strip(),
            "cofactor":    pd.to_numeric(raw[cols_lower["cofactors"]], errors="coerce"),
        })
        df["fluorochrome"] = df["fcs_colname"].map(_strip_detector_suffix)
        if panel is not None:
            lookup = (panel.dropna(subset=["fcs_colname"])
                          .set_index(panel["fcs_colname"].astype(str).str.strip())
                          ["target"].to_dict())
            df["target"] = df["fcs_colname"].map(lookup).fillna(df["fluorochrome"])
        else:
            df["target"] = df["fluorochrome"]
        df["source"] = "inherited"

    elif "target" in cols_lower and "cofactor" in cols_lower:
        # new canonical format
        df = pd.DataFrame({
            "target":       raw[cols_lower["target"]].astype(str).str.strip(),
            "fluorochrome": raw.get(cols_lower.get("fluorochrome"),
                                    pd.Series([pd.NA] * len(raw))),
            "fcs_colname":  raw.get(cols_lower.get("fcs_colname"),
                                    pd.Series([pd.NA] * len(raw))),
            "cofactor":     pd.to_numeric(raw[cols_lower["cofactor"]], errors="coerce"),
            "source":       raw.get(cols_lower.get("source"),
                                    pd.Series(["manual"] * len(raw))),
        })
    else:
        raise ValueError(
            f"cofactors_csv {path.name} must have either ['markerstotransform',"
            f"'cofactors'] or ['target','cofactor']. Got: {list(raw.columns)}"
        )

    df = df.dropna(subset=["cofactor"]).reset_index(drop=True)
    return df[_COFACTOR_SCHEMA]


def write_cofactors(path: str | os.PathLike, df: pd.DataFrame) -> None:
    """Write canonical-schema cofactors CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.reindex(columns=_COFACTOR_SCHEMA).copy()
    out.to_csv(path, index=False)


# ── FCS load → AnnData ──────────────────────────────────────────────────────

def load_fcs(
    config: dict[str, Any],
    metadata: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    progress: bool = True,
) -> "anndata.AnnData":
    """Read all FCS files referenced in `metadata[filename_col]` and stack into
    one AnnData.

    Channel handling
    ----------------
    - FCS columns are antigen names ($PnS); we keep them as adata.var_names.
    - The FCS-side detector ($PnN, e.g. 'BV605-A') is recorded in adata.var
      as 'fcs_colname' and 'fluorochrome' so cofactor lookups can use either.
    - Markers with marker_class == 'exclude' are not loaded.
    - Time / FSC / SSC channels are dropped automatically.

    Subsampling
    -----------
    If config['max_cells_per_file'] is an int, each file is uniformly
    subsampled to that many events.

    Output AnnData
    --------------
    .X        : float32, raw fluorescence values
    .obs      : metadata columns + 'filename'
    .var      : panel rows for the kept markers (target, fluorochrome,
                fcs_colname, marker_class)
    .uns      : {'experiment_name', 'config_path'}
    """
    import anndata as ad
    import fcsparser

    fcs_dir = Path(config["fcs_dir"])
    fname_col = config["filename_col"]

    md = metadata.dropna(subset=[fname_col]).reset_index(drop=True)
    if md.empty:
        raise ValueError("no metadata rows have a non-null filename — cannot load")

    max_cells = config.get("max_cells_per_file")
    rng = np.random.default_rng(0)

    drop_canon = {_canonical(s) for s in
                  ("Time", "Time-A", "FSC-H", "FSC-A", "SSC-H", "SSC-A",
                   "SSC-B-H", "SSC-B-A", "AF-A")}

    keep_targets = panel.loc[panel["marker_class"] != "exclude", "target"].tolist()
    keep_targets = [t for t in keep_targets if _canonical(t) not in drop_canon]

    iterator = list(md.iterrows())
    if progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(iterator, desc="Reading FCS", unit="file")
        except ImportError:
            pass

    blocks: list[np.ndarray] = []
    obs_rows: list[dict[str, Any]] = []

    for _, row in iterator:
        fpath = fcs_dir / row[fname_col]
        if not fpath.is_file():
            _warn(f"missing FCS file: {fpath} — skipping")
            continue
        _, df = fcsparser.parse(str(fpath), reformat_meta=False)
        present = [t for t in keep_targets if t in df.columns]
        miss    = [t for t in keep_targets if t not in df.columns]
        if miss:
            _warn(f"{fpath.name}: missing channels {miss}")
        if max_cells is not None and len(df) > max_cells:
            idx = rng.choice(len(df), size=int(max_cells), replace=False)
            df = df.iloc[np.sort(idx)]
        blocks.append(df[present].to_numpy(dtype=np.float32, copy=False))
        for _ in range(len(df)):
            obs_rows.append(row.to_dict())

    if not blocks:
        raise RuntimeError("no FCS files loaded")

    common = present  # all files restricted to the same kept targets

    X = np.vstack(blocks)
    obs = pd.DataFrame(obs_rows).reset_index(drop=True)

    var = (panel.set_index("target")
                .reindex(common)
                .reset_index())

    adata = ad.AnnData(X=X, obs=obs,
                       var=var.set_index("target", drop=False).rename_axis(None))
    adata.uns["experiment_name"] = config.get("experiment_name", "experiment")
    adata.uns["config_path"] = str(config.get("__config_path__", ""))
    adata.layers["counts"] = adata.X.copy()
    return adata
