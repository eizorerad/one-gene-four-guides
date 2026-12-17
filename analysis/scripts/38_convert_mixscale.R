# One-time, memory-lean export of one Mixscale pathway object (Zenodo 10520190) for protocol external-replication-v1.
# Usage: Rscript scripts/38_convert_mixscale.R <path/to/Seurat_object_<P>_Perturb_seq.rds> <out_root> <pathway> <line>...
# Loads SeuratObject only; never densifies. For every requested cell line writes <out_root>/mixscale_<line>_<pathway>/:
#   counts_csc_i.int32.bin, counts_csc_p.float64.bin, counts_csc_x.int32.bin  (genes x cells CSC of the line's cells,
#   all genes of the RNA assay, R dgCMatrix slots), genes_all.csv, cells.csv (metadata + recomputed totals),
#   object_summary.txt. The deposited object is untrusted data: nothing in it is executed, only slots are read.
suppressPackageStartupMessages({ library(SeuratObject); library(Matrix) })
args <- commandArgs(trailingOnly = TRUE)
path <- args[1]; out_root <- args[2]; pathway <- args[3]; lines <- args[-(1:3)]
stopifnot(length(lines) >= 1)
t0 <- Sys.time()
log <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ..., "\n", sep = "")
mem <- function() { g <- gc(); sprintf("R heap %.2f GB (max %.2f GB)", sum(g[, 2]) / 1024, sum(g[, 6]) / 1024) }

log("reading ", path)
obj <- readRDS(path)
log("loaded: ", mem())
rna <- obj@assays$RNA
counts <- if (.hasSlot(rna, "counts")) rna@counts else LayerData(rna, layer = "counts")
if (!inherits(counts, "dgCMatrix")) { log("coercing counts of class ", class(counts)[1]); counts <- as(counts, "CsparseMatrix") }
meta <- obj@meta.data
summary_lines <- c(
  paste0("class: ", paste(class(obj), collapse = ",")),
  paste0("object_version: ", as.character(obj@version)),
  paste0("assays: ", paste(names(obj@assays), collapse = ",")),
  paste0("rna_assay_class: ", paste(class(rna), collapse = ",")),
  paste0("n_cells: ", ncol(counts), " n_genes: ", nrow(counts), " nnz: ", length(counts@x)),
  paste0("meta_columns: ", paste(colnames(meta), collapse = ",")),
  paste0("cell_types: ", paste(sort(unique(as.character(meta$cell_type))), collapse = ",")),
  paste0("reductions: ", paste(names(obj@reductions), collapse = ",")))
rm(obj, rna); invisible(gc())
log("object freed: ", mem())
genes <- rownames(counts); cells <- colnames(counts)
stopifnot(!is.null(genes), !is.null(cells), identical(rownames(meta), cells), !anyDuplicated(cells))
# import integrity (protocol §5), before any value is cast: integral, positive stored counts; unique gene symbols
stopifnot(all(counts@x == round(counts@x)), all(counts@x > 0), !anyDuplicated(genes))
summary_lines <- c(summary_lines,
  paste0("counts_integral: ", all(counts@x == round(counts@x)), " min_x: ", min(counts@x), " max_x: ", max(counts@x)),
  paste0("duplicated_gene_symbols: ", sum(duplicated(genes))))

chunked_write <- function(v, con, conv) { n <- length(v); step <- 5e7L; s <- 1L
  while (s <= n) { e <- min(n, s + step - 1L); writeBin(conv(v[s:e]), con); s <- e + 1L } }
mt <- grepl("^MT-", genes)
for (ln in lines) {
  keep <- which(as.character(meta$cell_type) == ln)
  stopifnot(length(keep) > 0)
  out <- file.path(out_root, paste0("mixscale_", ln, "_", pathway))
  if (dir.exists(out)) stop("export destination exists: ", out)
  dir.create(out, recursive = TRUE)
  sub <- counts[, keep, drop = FALSE]
  m <- meta[keep, , drop = FALSE]
  m$cell <- rownames(m)
  m$source_row <- keep
  m$total_counts <- Matrix::colSums(sub)
  m$n_genes_detected <- diff(sub@p)
  m$pct_mito_recomputed <- 100 * Matrix::colSums(sub[mt, , drop = FALSE]) / m$total_counts
  for (cn in colnames(m)) if (is.factor(m[[cn]])) m[[cn]] <- as.character(m[[cn]])
  write.csv(m, file.path(out, "cells.csv"), row.names = FALSE)
  write.csv(data.frame(index0 = seq_along(genes) - 1L, gene = genes), file.path(out, "genes_all.csv"), row.names = FALSE)
  con <- file(file.path(out, "counts_csc_i.int32.bin"), "wb"); chunked_write(sub@i, con, as.integer); close(con)
  con <- file(file.path(out, "counts_csc_p.float64.bin"), "wb"); writeBin(as.double(sub@p), con); close(con)
  con <- file(file.path(out, "counts_csc_x.int32.bin"), "wb"); chunked_write(sub@x, con, function(z) as.integer(round(z))); close(con)
  writeLines(c(summary_lines, paste0("line: ", ln, " pathway: ", pathway, " cells: ", ncol(sub), " nnz: ", length(sub@x)),
               paste0("elapsed_sec: ", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))))),
             file.path(out, "object_summary.txt"))
  log(ln, ": ", ncol(sub), " cells, nnz ", length(sub@x), "; ", mem())
  rm(sub, m); invisible(gc())
}
log("done ", mem())
