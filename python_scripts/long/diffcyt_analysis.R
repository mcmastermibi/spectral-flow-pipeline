#!/usr/bin/env Rscript
# diffcyt_analysis.R
# ==================
# Differential Abundance (DA) and Differential State (DS) analysis for the
# CYTOSHRINK pipeline.  Uses edgeR (DA) and limma (DS) directly — no diffcyt
# SummarizedExperiment wrappers — which avoids SE dimension-mismatch errors.
#
# Contrasts
#   1. BL vs C2    – paired  (patient as block)
#   2. BL vs 12M   – paired  (patient as block)
#   3. Arm A vs B  @ BL
#   4. Arm A vs B  @ C2
#   5. Arm A vs B  @ 12M
#
# Inputs  (analysis_output/diffcyt_output/)
#   counts_wide.csv, funcstate_wide.csv, sample_meta.csv,
#   cluster_meta.csv, paired_BL_C2.csv, paired_BL_12M.csv
#
# Outputs (analysis_output/diffcyt_output/)
#   da_<contrast>.csv, ds_<contrast>.csv   – result tables
#   da_<contrast>_heatmap.png              – frequency heatmap for top DA clusters
#   ds_<contrast>_heatmap.png              – pct-positive heatmap for top DS rows

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
  library(pheatmap)
  library(dplyr)
})

# ── paths ──────────────────────────────────────────────────────────────────────
.args     <- commandArgs(trailingOnly = FALSE)
.file_arg <- .args[grep("^--file=", .args)]
if (length(.file_arg) > 0) {
  script_dir <- dirname(normalizePath(sub("^--file=", "", .file_arg[1]), mustWork = FALSE))
} else {
  script_dir <- getwd()
}
repo_root <- dirname(dirname(script_dir))   # python_scripts/long/ → python_scripts/ → repo root
out_dir   <- file.path(repo_root, "analysis_output", "diffcyt_output")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("Reading CSVs from:", out_dir, "\n")

# ── load data ──────────────────────────────────────────────────────────────────
counts_wide    <- read.csv(file.path(out_dir, "counts_wide.csv"),
                           row.names = 1, check.names = FALSE)
funcstate_wide <- read.csv(file.path(out_dir, "funcstate_wide.csv"),
                           check.names = FALSE, stringsAsFactors = FALSE)
sample_meta    <- read.csv(file.path(out_dir, "sample_meta.csv"),
                           stringsAsFactors = FALSE)
cluster_meta   <- read.csv(file.path(out_dir, "cluster_meta.csv"),
                           stringsAsFactors = FALSE)
paired_BL_C2   <- read.csv(file.path(out_dir, "paired_BL_C2.csv"),
                            stringsAsFactors = FALSE)
paired_BL_12M  <- read.csv(file.path(out_dir, "paired_BL_12M.csv"),
                            stringsAsFactors = FALSE)

# Build a lookup: metacluster (as string) -> cluster_label
cluster_meta$metacluster <- as.character(cluster_meta$metacluster)
cl_label <- setNames(cluster_meta$cluster_label, cluster_meta$metacluster)

# Counts matrix: rows = metaclusters (character), cols = sample_ids
counts_mat <- as.matrix(counts_wide)
storage.mode(counts_mat) <- "integer"

# Functional state: separate index columns from numeric matrix
fs_index  <- funcstate_wide[, c("metacluster", "marker"), drop = FALSE]
fs_index$metacluster <- as.character(fs_index$metacluster)
fs_index$row_label <- paste0(cl_label[fs_index$metacluster], " | ", fs_index$marker)
fs_mat    <- as.matrix(funcstate_wide[, !(names(funcstate_wide) %in%
                                           c("metacluster", "marker")), drop = FALSE])
storage.mode(fs_mat) <- "numeric"

cat(sprintf("counts_mat:  %d clusters × %d samples\n", nrow(counts_mat), ncol(counts_mat)))
cat(sprintf("funcstate:   %d rows × %d samples\n",     nrow(fs_mat),     ncol(fs_mat)))

# ── helper: order heatmap columns by condition then treatment ─────────────────
# Returns a reordered version of the matrix (and matching ann_col).
# condition_order : e.g. c("BL","C2","12M")  – if NULL, skips condition sort
# treat_order     : e.g. c("A","B")           – if NULL, skips treatment sort
sort_heatmap_cols <- function(mat, ann_col,
                              condition_order = NULL,
                              treat_order     = NULL) {
  ord <- seq_len(ncol(mat))
  if (!is.null(condition_order) && "condition" %in% names(ann_col)) {
    cond_rank <- match(ann_col$condition, condition_order)
    cond_rank[is.na(cond_rank)] <- length(condition_order) + 1L
    ord <- ord[order(cond_rank[ord])]
  }
  if (!is.null(treat_order) && "treatment" %in% names(ann_col)) {
    treat_rank <- match(ann_col$treatment[ord], treat_order)
    treat_rank[is.na(treat_rank)] <- length(treat_order) + 1L
    ord <- ord[order(treat_rank)]
  }
  list(mat = mat[, ord, drop = FALSE],
       ann = ann_col[ord, , drop = FALSE])
}

# ── helper: save pheatmap to PNG ───────────────────────────────────────────────
# ann_row    : optional data.frame with a "significance" column ("*" or "ns")
# Rows are always z-scored (scale = "row") so the colorscale is diverging by default.
.diverging_pal <- colorRampPalette(c("#4575B4", "white", "#D73027"))(50)

save_pheatmap <- function(mat, ann_col, title, filepath,
                          ann_row      = NULL,
                          colorscale   = .diverging_pal,
                          cluster_cols = FALSE) {
  n_cols <- ncol(mat)
  width  <- max(800, n_cols * 12 + 300)
  height <- max(500, nrow(mat) * 22 + 160)

  # Fixed palette for known annotation levels.
  # Specifying ALL levels prevents pheatmap from drifting when NA is present.
  .fixed_pal <- c(
    "A"   = "#E8A838",   # warm yellow
    "B"   = "#3BAF8E",   # teal green
    "BL"  = "#F4A4A4",   # soft pink
    "C2"  = "#C9A8E0",   # lavender
    "12M" = "#7EC8E3"    # sky blue
  )

  # Keep NA as real R NA — pheatmap renders those cells white with no
  # legend entry, which is cleaner than a labelled white swatch
  ann_col <- as.data.frame(ann_col)
  for (col in names(ann_col)) ann_col[[col]] <- as.character(ann_col[[col]])
  # Drop any column where every value is NA (nothing to annotate)
  all_na <- sapply(ann_col, function(x) all(is.na(x) | x == "NA"))
  if (any(!all_na)) ann_col <- ann_col[, !all_na, drop = FALSE]
  # Put real NA back so pheatmap leaves cells blank
  for (col in names(ann_col)) ann_col[[col]][ann_col[[col]] == "NA"] <- NA

  # Annotation colours: row annotations + complete column palette
  ann_colors <- list()
  if (!is.null(ann_row)) {
    if ("significance" %in% names(ann_row))
      ann_colors[["significance"]] <- c("*" = "#FFD700",  "ns" = "#CCCCCC")
  }
  # For each column annotation, build a complete colour map from the fixed
  # palette so the colours stay stable regardless of how many NA rows exist
  for (.ac in names(ann_col)) {
    .real_levels <- na.omit(unique(ann_col[[.ac]]))
    .cols <- .fixed_pal[.real_levels[.real_levels %in% names(.fixed_pal)]]
    # Anything not in the fixed palette gets a grey fallback
    .missing <- setdiff(.real_levels, names(.fixed_pal))
    if (length(.missing))
      .cols <- c(.cols, setNames(rep("#AAAAAA", length(.missing)), .missing))
    if (length(.cols)) ann_colors[[.ac]] <- .cols
  }

  png(filepath, width = width, height = height, res = 96)
  tryCatch(
    pheatmap(mat,
             scale             = "row",        # z-score each row independently
             annotation_col    = ann_col,
             annotation_row    = ann_row,
             annotation_colors = ann_colors,
             cluster_rows      = TRUE, cluster_cols = cluster_cols,
             color             = colorscale,
             na_col            = "#D3D3D3",
             main              = title,
             fontsize          = 9, fontsize_row = 8, fontsize_col = 7,
             show_colnames     = n_cols <= 60),
    error = function(e) plot.new())
  dev.off()
}

# ── DA: edgeR GLM ─────────────────────────────────────────────────────────────
run_da <- function(cnt, meta, design, contrast_vec, label, out_dir, cl_label,
                   condition_order = NULL, treat_order = NULL) {
  cat(sprintf("  DA %s: %d clusters × %d samples\n", label, nrow(cnt), ncol(cnt)))

  # ── statistical analysis (CSV) ──────────────────────────────────────────────
  res <- tryCatch({
    y   <- DGEList(counts = cnt)
    y   <- calcNormFactors(y, method = "TMM")
    y   <- estimateDisp(y, design, robust = TRUE)
    fit <- glmQLFit(y, design, robust = TRUE)
    lrt <- glmQLFTest(fit, contrast = contrast_vec)
    topTags(lrt, n = Inf, sort.by = "PValue")$table
  }, error = function(e) {
    cat(sprintf("  [DA %s] Model error: %s\n", label, conditionMessage(e)))
    NULL
  })
  if (is.null(res)) return(invisible(NULL))

  # cluster_id comes from rownames set by edgeR (same as rownames of cnt)
  res$cluster_id    <- rownames(res)
  res$cluster_label <- cl_label[res$cluster_id]
  res$p_adj         <- res$FDR
  res$significant   <- res$FDR < 0.05

  front <- c("cluster_label", "cluster_id", "logFC", "logCPM", "F", "PValue", "p_adj", "significant")
  other <- setdiff(names(res), front)
  res   <- res[, c(front, other), drop = FALSE]

  write.csv(res, file.path(out_dir, paste0("da_", label, ".csv")), row.names = FALSE)
  cat(sprintf("    → %d clusters tested, %d FDR<0.05\n",
              nrow(res), sum(res$significant, na.rm = TRUE)))

  # ── heatmap (isolated) ──────────────────────────────────────────────────────
  tryCatch({
    # Show ALL clusters in heatmap, ordered by p-value
    all_cls <- res$cluster_id[order(res$PValue)]
    all_pos <- match(all_cls, rownames(cnt))
    all_pos <- all_pos[!is.na(all_pos)]

    freq_pct <- sweep(cnt, 2, colSums(cnt), "/") * 100
    hm_mat   <- freq_pct[all_pos, , drop = FALSE]
    hm_labels <- cl_label[rownames(hm_mat)]
    rownames(hm_mat) <- hm_labels

    # Row annotation: significance only
    res_ord <- res[order(res$PValue), ]
    sig_vec <- ifelse(res_ord$significant[seq_along(all_pos)], "*", "ns")
    ann_row <- data.frame(significance = sig_vec,
                          row.names    = hm_labels,
                          stringsAsFactors = FALSE)

    meta_df  <- as.data.frame(meta)
    ann_cols_use <- intersect(c("condition", "treatment"), names(meta_df))
    col_idx  <- match(colnames(hm_mat), meta_df$sample_id)
    valid    <- !is.na(col_idx)
    hm_mat   <- hm_mat[, valid, drop = FALSE]
    ann_col  <- meta_df[col_idx[valid], ann_cols_use, drop = FALSE]
    rownames(ann_col) <- colnames(hm_mat)

    # Sort columns: condition order then treatment order
    sorted  <- sort_heatmap_cols(hm_mat, ann_col, condition_order, treat_order)
    hm_mat  <- sorted$mat
    ann_col <- sorted$ann

    save_pheatmap(hm_mat, ann_col,
                  paste("DA –", gsub("_", " ", label), "| Frequency (%)"),
                  file.path(out_dir, paste0("da_", label, "_heatmap.png")),
                  ann_row = ann_row)
    cat("    → DA heatmap saved\n")

  }, error = function(e) {
    cat(sprintf("  [DA %s] Heatmap error: %s\n", label, conditionMessage(e)))
  })
}

# ── DS: limma on logit-transformed pct_positive ───────────────────────────────
run_ds <- function(fs, meta, design, contrast_vec, label, out_dir, fs_index,
                   condition_order = NULL, treat_order = NULL) {
  # fs : numeric matrix, rows = cluster×marker, cols = sample_ids
  # Small offset avoids log(0); logit transform stabilises proportions for limma

  cat(sprintf("  DS %s: %d rows × %d samples\n", label, nrow(fs), ncol(fs)))

  # ── statistical analysis (CSV) ──────────────────────────────────────────────
  efit <- tryCatch({
    fs_logit <- log((fs + 0.01) / (1 - fs + 0.01))
    fit  <- lmFit(fs_logit, design)
    cfit <- contrasts.fit(fit, contrast_vec)
    eBayes(cfit)
  }, error = function(e) {
    cat(sprintf("  [DS %s] Model error: %s\n", label, conditionMessage(e)))
    NULL
  })
  if (is.null(efit)) return(invisible(NULL))

  res <- tryCatch(
    topTable(efit, number = Inf, sort.by = "P"),
    error = function(e) {
      cat(sprintf("  [DS %s] topTable error: %s\n", label, conditionMessage(e)))
      NULL
    })
  if (is.null(res)) return(invisible(NULL))

  # Record the sorted order as integer positions in fs (avoid name-matching issues)
  sorted_pos <- match(rownames(res), rownames(fs))          # integer positions
  sorted_pos[is.na(sorted_pos)] <- seq_len(sum(is.na(sorted_pos)))  # fallback

  res$row_label   <- fs_index$row_label[sorted_pos]
  res$cluster_id  <- fs_index$metacluster[sorted_pos]
  res$marker_id   <- fs_index$marker[sorted_pos]
  res$p_adj       <- res$adj.P.Val
  res$significant <- res$adj.P.Val < 0.05

  front <- c("row_label", "cluster_id", "marker_id", "logFC", "AveExpr",
             "t", "P.Value", "p_adj", "significant")
  other <- setdiff(names(res), front)
  res   <- res[, c(front, other), drop = FALSE]

  write.csv(res, file.path(out_dir, paste0("ds_", label, ".csv")), row.names = FALSE)
  cat(sprintf("    → %d rows tested, %d FDR<0.05\n",
              nrow(res), sum(res$significant, na.rm = TRUE)))

  # ── heatmap (isolated — failure here does not abort the function) ───────────
  tryCatch({
    # Show ALL rows, ordered by p-value (sorted_pos already encodes this order)
    all_pos <- sorted_pos
    all_pos <- all_pos[all_pos >= 1L & all_pos <= nrow(fs)]  # safety clip

    # Use logit-transformed values for the heatmap so the scale is symmetric
    # (same transformation used in the statistics) — avoids 0/1 floor/ceiling
    # compression that makes raw pct_positive look different from frequency data
    fs_logit_hm <- log((fs + 0.01) / (1 - fs + 0.01))
    hm_mat    <- fs_logit_hm[all_pos, , drop = FALSE]
    hm_labels <- fs_index$row_label[all_pos]
    rownames(hm_mat) <- hm_labels

    # Row annotations: significance only
    sig_vec <- ifelse(res$significant[seq_along(all_pos)], "*", "ns")
    ann_row <- data.frame(significance = sig_vec,
                          row.names    = hm_labels,
                          stringsAsFactors = FALSE)

    meta_df  <- as.data.frame(meta)
    ann_cols_use <- intersect(c("condition", "treatment"), names(meta_df))
    col_idx  <- match(colnames(hm_mat), meta_df$sample_id)
    valid    <- !is.na(col_idx)
    hm_mat   <- hm_mat[, valid, drop = FALSE]
    ann_col  <- meta_df[col_idx[valid], ann_cols_use, drop = FALSE]
    rownames(ann_col) <- colnames(hm_mat)

    # Sort columns: condition order then treatment order
    sorted  <- sort_heatmap_cols(hm_mat, ann_col, condition_order, treat_order)
    hm_mat  <- sorted$mat
    ann_col <- sorted$ann

    save_pheatmap(hm_mat, ann_col,
                  paste("DS –", gsub("_", " ", label), "| pct positive"),
                  file.path(out_dir, paste0("ds_", label, "_heatmap.png")),
                  ann_row    = ann_row,
                  )
    cat("    → DS heatmap saved\n")

  }, error = function(e) {
    cat(sprintf("  [DS %s] Heatmap error: %s\n", label, conditionMessage(e)))
  })
}

# ── helper: align matrix columns to a sample_id vector ───────────────────────
align_cols <- function(mat, sample_ids) {
  # Keep only columns that exist in the matrix; fill missing with 0
  present <- intersect(sample_ids, colnames(mat))
  out     <- matrix(0L, nrow = nrow(mat), ncol = length(sample_ids),
                    dimnames = list(rownames(mat), sample_ids))
  out[, present] <- mat[, present, drop = FALSE]
  out
}

# ─────────────────────────────────────────────────────────────────────────────
# CONTRAST 1 & 2 — Paired timepoint contrasts
# ─────────────────────────────────────────────────────────────────────────────
run_paired <- function(tp_pair, paired_patients_df, label) {
  tp1 <- tp_pair[1]; tp2 <- tp_pair[2]

  meta_sub <- sample_meta %>%
    filter(patient_id %in% paired_patients_df$patient_id,
           condition   %in% tp_pair) %>%
    arrange(patient_id, condition)

  # Keep only patients with both timepoints represented
  complete_pids <- meta_sub %>%
    group_by(patient_id) %>%
    filter(n_distinct(condition) == 2) %>%
    pull(patient_id) %>% unique()
  meta_sub <- meta_sub %>% filter(patient_id %in% complete_pids) %>%
    arrange(patient_id, condition)

  n_pat <- length(complete_pids)
  cat(sprintf("\n--- Paired contrast: %s | %d patients, %d samples ---\n",
              label, n_pat, nrow(meta_sub)))
  if (n_pat < 3) { cat("  Too few paired patients — skipping.\n"); return(invisible(NULL)) }

  sids  <- meta_sub$sample_id

  # Design: ~ 0 + condition + patient_id  (patient blocks the pairing)
  meta_sub$condition  <- factor(meta_sub$condition,  levels = tp_pair)
  meta_sub$patient_id <- factor(meta_sub$patient_id)
  design <- model.matrix(~ condition + patient_id, data = meta_sub)
  # Contrast tests tp2 vs tp1 (the condition coefficient, column 2)
  contrast_vec <- numeric(ncol(design))
  contrast_vec[2] <- 1

  cnt <- align_cols(counts_mat, sids)
  storage.mode(cnt) <- "integer"
  run_da(cnt, meta_sub, design, contrast_vec, label, out_dir, cl_label,
         condition_order = c("BL","C2","12M"), treat_order = c("A","B"))

  fs  <- align_cols(fs_mat, sids)
  rownames(fs) <- rownames(fs_mat)
  run_ds(fs, meta_sub, design, contrast_vec, label, out_dir, fs_index,
         condition_order = c("BL","C2","12M"), treat_order = c("A","B"))
}

run_paired(c("BL","C2"),  paired_BL_C2,  "BL_vs_C2")
run_paired(c("BL","12M"), paired_BL_12M, "BL_vs_12M")

# ─────────────────────────────────────────────────────────────────────────────
# CONTRASTS 3–5 — Arm A vs B at each timepoint
# ─────────────────────────────────────────────────────────────────────────────
run_arm <- function(timepoint) {
  label <- paste0("ArmA_vs_ArmB_", timepoint)

  meta_sub <- sample_meta %>%
    filter(condition == timepoint, treatment %in% c("A","B")) %>%
    arrange(treatment, patient_id)

  cat(sprintf("\n--- Arm contrast: %s | %d samples ---\n", label, nrow(meta_sub)))
  if (nrow(meta_sub) < 4) { cat("  Too few samples — skipping.\n"); return(invisible(NULL)) }

  sids <- meta_sub$sample_id

  # Design: ~ 0 + treatment  →  Arm B intercept + ArmA coefficient
  meta_sub$treatment <- factor(meta_sub$treatment, levels = c("B","A"))  # B = reference
  design <- model.matrix(~ treatment, data = meta_sub)
  # contrast_vec: tests treatmentA (column 2)
  contrast_vec <- c(0, 1)

  cnt <- align_cols(counts_mat, sids)
  storage.mode(cnt) <- "integer"
  run_da(cnt, meta_sub, design, contrast_vec, label, out_dir, cl_label,
         treat_order = c("A","B"))

  fs  <- align_cols(fs_mat, sids)
  rownames(fs) <- rownames(fs_mat)
  run_ds(fs, meta_sub, design, contrast_vec, label, out_dir, fs_index,
         treat_order = c("A","B"))
}

for (tp in c("BL","C2","12M")) run_arm(tp)

cat("\n\nAll contrasts complete.  Results in:", out_dir, "\n")
