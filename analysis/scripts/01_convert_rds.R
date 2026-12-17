# One-time, memory-lean export of the Seurat v5 object to files Python reads (brief Appendix B, amended:
# binary CSC export instead of writeMM of the full matrix; see docs/decisions/002-binary-csc-export.md).
# Usage: Rscript scripts/01_convert_rds.R <path/to/K562_Day14_CRISPRi.Rds> <out_dir> <path/to/h.all.gmt>
# Loads SeuratObject only (not Seurat) to keep the footprint small; never densifies; writes:
#   counts_csc_i.int32.bin, counts_csc_p.float64.bin, counts_csc_x.int32.bin  (genes x cells CSC = R dgCMatrix slots)
#   genes_all.csv, cells.csv, object_summary.txt, counts_hallmark.mtx (cross-check, Hallmark member genes only), genes_hallmark.csv
suppressPackageStartupMessages({ library(SeuratObject); library(Matrix) })
args <- commandArgs(trailingOnly = TRUE)
path <- args[1]; out <- args[2]; gmt_path <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
t0 <- Sys.time()
log <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ..., "\n", sep = "")
mem <- function() { g <- gc(); sprintf("R heap %.2f GB (max %.2f GB)", sum(g[, 2]) / 1024, sum(g[, 6]) / 1024) }

log("reading ", path)
obj <- readRDS(path)
log("loaded: ", mem())
summ <- file(file.path(out, "object_summary.txt"), "w")
w <- function(...) { cat(..., "\n", file = summ, sep = ""); cat(..., "\n", sep = "") }
w("class: ", paste(class(obj), collapse = ","))
w("object_version: ", as.character(obj@version))
w("assays: ", paste(names(obj@assays), collapse = ","))
w("default_assay: ", DefaultAssay(obj))
for (a in names(obj@assays)) {
  as <- obj[[a]]
  w("assay ", a, ": class=", paste(class(as), collapse = ","), " layers=", paste(tryCatch(Layers(as), error = function(e) "NA"), collapse = ","),
    " features=", nrow(as), " cells=", ncol(as))
}
w("n_cells: ", ncol(obj), " n_features_default: ", nrow(obj))
w("meta_columns: ", paste(colnames(obj@meta.data), collapse = ","))
w("project_name: ", tryCatch(Project(obj), error = function(e) "NA"))
w("reductions: ", paste(names(obj@reductions), collapse = ","), " graphs: ", paste(names(obj@graphs), collapse = ","))
w("commands: ", paste(names(obj@commands), collapse = ","))
w("misc_names: ", paste(names(obj@misc), collapse = ","))
if ("modality" %in% colnames(obj@meta.data)) { tb <- table(obj$modality, useNA = "ifany"); w("modality: ", paste(names(tb), tb, sep = "=", collapse = ",")) }
if ("orig.ident" %in% colnames(obj@meta.data)) { tb <- table(obj$orig.ident, useNA = "ifany"); w("orig.ident: ", paste(names(tb), tb, sep = "=", collapse = ",")) }

counts <- tryCatch(LayerData(obj[["RNA"]], layer = "counts"), error = function(e) obj@assays$RNA@layers$counts)
if (!inherits(counts, "dgCMatrix")) { log("coercing counts of class ", class(counts)[1], " to dgCMatrix"); counts <- as(counts, "CsparseMatrix") }
genes <- rownames(counts); if (is.null(genes)) genes <- rownames(obj[["RNA"]])
cells <- colnames(counts); if (is.null(cells)) cells <- colnames(obj)
stopifnot(length(genes) == nrow(counts), length(cells) == ncol(counts))
w("counts_dim: ", nrow(counts), "x", ncol(counts), " nnz: ", length(counts@x), " class_x: ", class(counts@x), " class_p: ", class(counts@p))
w("counts_integral: ", all(counts@x == round(counts@x)), " max_count: ", max(counts@x))
w("duplicated_gene_symbols: ", sum(duplicated(genes)))
w("n_MT_genes: ", sum(grepl("^MT-", genes)))
log("counts extracted: ", mem())

# metadata + per-cell QC
meta <- obj@meta.data; meta$cell <- rownames(meta)
gcol <- if ("Guide" %in% colnames(meta)) "Guide" else grep("guide", colnames(meta), ignore.case = TRUE, value = TRUE)[1]
w("guide_column_used: ", gcol)
meta$target <- sub("_[ACGT]+$", "", meta[[gcol]])
meta$is_control <- grepl("CONTROL", meta[[gcol]])
meta$total_counts <- Matrix::colSums(counts)
meta$n_genes_detected <- diff(counts@p)
mt <- grepl("^MT-", genes)
meta$pct_mito <- 100 * Matrix::colSums(counts[mt, , drop = FALSE]) / meta$total_counts
stopifnot(identical(rownames(meta), cells))
write.csv(meta, file.path(out, "cells.csv"), row.names = FALSE)
write.csv(data.frame(index0 = seq_along(genes) - 1L, gene = genes), file.path(out, "genes_all.csv"), row.names = FALSE)
rm(obj); invisible(gc()); log("object freed, meta written: ", mem())

# binary CSC export (R slots i (0-based int), p (0-based int), x)
chunked_write <- function(v, con, conv) { n <- length(v); step <- 5e7L; s <- 1L
  while (s <= n) { e <- min(n, s + step - 1L); writeBin(conv(v[s:e]), con); s <- e + 1L } }
con <- file(file.path(out, "counts_csc_i.int32.bin"), "wb"); chunked_write(counts@i, con, as.integer); close(con)
con <- file(file.path(out, "counts_csc_p.float64.bin"), "wb"); writeBin(as.double(counts@p), con); close(con)
con <- file(file.path(out, "counts_csc_x.int32.bin"), "wb"); chunked_write(counts@x, con, function(z) as.integer(round(z))); close(con)
log("binary CSC written: ", mem())

# Hallmark-restricted MTX cross-check
gmt <- readLines(gmt_path)
hallmark <- unique(unlist(lapply(strsplit(gmt, "\t"), function(x) x[-(1:2)])))
keep <- genes %in% hallmark
w("hallmark_genes_in_gmt: ", length(hallmark), " present_in_object: ", sum(keep))
sub <- counts[keep, , drop = FALSE]
writeMM(sub, file.path(out, "counts_hallmark.mtx"))
write.csv(data.frame(index0_all = which(keep) - 1L, gene = genes[keep]), file.path(out, "genes_hallmark.csv"), row.names = FALSE)
w("elapsed_sec: ", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))))
close(summ)
log("done. cells: ", ncol(counts), " genes: ", nrow(counts), " hallmark genes: ", sum(keep), " ", mem())
