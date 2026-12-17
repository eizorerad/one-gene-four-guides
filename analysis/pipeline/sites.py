"""Recover the promoter annotations used for the exploratory overlap count."""

from study import DATA, RAW, TABLE, RUNS
import gc

import numpy as np
import pandas as pd
from scipy import sparse

from ogfg.sequence_scan import read_2bit, gencode_tss, PromoterWindows, mark_mismatches

tss = gencode_tss(
    RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
).replace({"gene": {"HSPB11": "IFT25"}})
meta = pd.read_csv(DATA / "cells.csv")
genes = pd.read_csv(DATA / "genes_all.csv")["gene"]
coverage = (
    meta.loc[~meta.is_control]
    .groupby(["target", "Guide"])
    .size()
    .rename("cells")
    .reset_index()
)
panel = coverage.groupby("target").agg(
    guides=("Guide", "size"), min_cells=("cells", "min")
)
PANEL_GENES = panel.index[panel.guides == 4].tolist()
indices = np.memmap(DATA / "counts_csc_i.int32.bin", dtype="<i4", mode="r")
values = np.memmap(DATA / "counts_csc_x.int32.bin", dtype="<i4", mode="r")
indptr = np.fromfile(DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int32)
X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))
assert np.allclose(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts)


def normalise(counts, totals):
    """Notebook-01 normalisation: log1p(10^4 * x / total over all genes)."""
    out = (
        sparse.diags(10_000 / np.asarray(totals, dtype=float))
        @ counts.astype(np.float32)
    ).tocsr()
    out.data = np.log1p(out.data)
    return out.astype(np.float32)


# Whole-transcriptome summaries per guide (all 30k genes), used for gene-level questions.
groups = pd.Series(np.where(meta.is_control, "CONTROL", meta.Guide), index=meta.index)
group_names = pd.Index(sorted(groups.unique()))
indicator = sparse.csr_matrix(
    (
        np.ones(len(meta), np.float32),
        (group_names.get_indexer(groups), np.arange(len(meta))),
    ),
    shape=(len(group_names), len(meta)),
)
group_n = np.asarray(indicator.sum(axis=1)).ravel()
L = normalise(X, meta.total_counts.to_numpy())
gene_mean = (indicator @ L).toarray() / group_n[:, None]
L.data **= 2
gene_sq = (indicator @ L).toarray() / group_n[:, None]
L.data[:] = 1
gene_detect = (indicator @ L).toarray() / group_n[:, None]
del L
gc.collect()
control_detect = pd.Series(gene_detect[group_names.get_loc("CONTROL")], index=genes)
expressed = control_detect >= 0.05


def private_z(guide):
    """Per-gene z of one guide against the pooled cells of its three sibling guides (all genes)."""
    target = guide.split("_")[0]
    siblings = [g for g in coverage.Guide[coverage.target == target] if g != guide]
    k = group_names.get_loc(guide)
    s = group_names.get_indexer(siblings)
    n_s = group_n[s].sum()
    mean_s = (gene_mean[s] * group_n[s, None]).sum(axis=0) / n_s
    var_s = (gene_sq[s] * group_n[s, None]).sum(axis=0) / n_s - mean_s**2
    var_k = gene_sq[k] - gene_mean[k] ** 2
    se = np.sqrt(var_k / group_n[k] + var_s / n_s)
    z = pd.Series((gene_mean[k] - mean_s) / np.where(se > 0, se, np.nan), index=genes)
    return z[expressed.to_numpy()].drop(target, errors="ignore")


private = {g: private_z(g) for g in coverage.Guide[coverage.target.isin(PANEL_GENES)]}

del X
pd.Series(
    {k: int((z < -5).sum()) for k, z in private.items()}, name="private_decreases"
).to_csv(TABLE / "private.csv", index_label="guide_id")
# %% [scan]
genome = read_2bit(
    RAW / "genome_hg38/hg38.2bit",
    sorted(set(tss.chrom) & {f"chr{c}" for c in [*range(1, 23), "X", "Y"]}),
)
windows = PromoterWindows(tss, genome, half_width=500)
del genome
gc.collect()
site_tables = []
for guide in private:
    spacer = guide.split("_")[1]
    hits = windows.scan(spacer, max_mismatches=3)
    hits.insert(0, "Guide", guide)
    hits["alignment"] = [mark_mismatches(spacer, p) for p in hits.protospacer]
    site_tables.append(hits)
sites = pd.concat(site_tables, ignore_index=True)
assert all(
    (
        (sites.Guide == g) & (sites.gene == g.split("_")[0]) & (sites.mismatches == 0)
    ).any()
    for g in private
)

out = RUNS / "20260927T202534Z_notebook01_5"
out.mkdir(exist_ok=True)
best = sites.sort_values("mismatches").drop_duplicates(["Guide", "gene"])
best["private_z"] = [
    private[g].get(gene, np.nan) for g, gene in zip(best.Guide, best.gene)
]
best.to_csv(out / "promoter_sites_le3mm.csv", index=False)
