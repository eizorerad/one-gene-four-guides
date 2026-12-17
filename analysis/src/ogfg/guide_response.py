"""Per-guide transcriptome response (notebook 01.6b): a group of cells against control cells, gene by gene.

A group is one guide subsampled to a common number of cells, or the same number of control cells. It is
compared with calibration control cells, either the whole pool or cells drawn to the group's distribution
of total UMI (`matched_reference`), so that fewer molecules per cell cannot pass for a response.

* effect: log2 of the ratio of mean CP10k, the knockdown definition of notebooks 01-01.6;
* test: two-sided Wilcoxon rank-sum (Mann-Whitney U), normal approximation with continuity correction and
  the tie correction of the zero tie (ties among non-zero CP10k values are rare and left out, which makes
  the variance very slightly larger, i.e. the test very slightly conservative);
* q: Benjamini-Hochberg within one comparison, kept in log10 so that p far below 1e-308 stays finite.

`welch_log1p` is the statistic of notebook 01.5's private z (Welch z on log1p CP10k), kept to show how it
behaves on control cells.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats

FLOOR = -8.0          # log2 ratio reported when the group has no molecule of the gene (as in notebook 01.6)
SPAN = 2.0e4          # larger than any CP10k value: one offset per gene lets one searchsorted call serve all genes


def cp10k(counts: sparse.spmatrix, totals: np.ndarray) -> sparse.csr_matrix:
    """Cells x genes counts -> float32 CP10k with the all-gene UMI denominator."""
    scale = sparse.diags((1e4 / np.asarray(totals, dtype=np.float64)).astype(np.float32))
    return (scale @ sparse.csr_matrix(counts).astype(np.float32)).tocsr()


def depth_bins(log_depth: np.ndarray, reference_rows: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin of every cell by log depth; edges are quantiles of the reference cells, so bins hold equal reference shares."""
    edges = np.quantile(log_depth[reference_rows], np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(log_depth, edges)


def matched_reference(group_rows: np.ndarray, reference_rows: np.ndarray, depth_bin: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """Reference cells with the group's shares of depth bins: the largest sample the bins allow, no repeats."""
    n_bins = int(depth_bin.max()) + 1
    group_counts = np.bincount(depth_bin[group_rows], minlength=n_bins)
    share = group_counts / group_counts.sum()
    pools = [reference_rows[depth_bin[reference_rows] == b] for b in range(n_bins)]
    size = min(len(reference_rows), *[int(len(p) / s) for p, s in zip(pools, share) if s > 0])
    picked = [rng.choice(p, int(np.floor(size * s)), replace=False) for p, s in zip(pools, share) if s > 0]
    return np.sort(np.concatenate(picked))


def nearest_depth_cells(group_rows: np.ndarray, pool_rows: np.ndarray, log_depth: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    """For every group cell, in random order, the not yet used pool cell with the closest log depth."""
    group_rows, pool_rows = np.asarray(group_rows), np.asarray(pool_rows)
    if len(group_rows) > len(pool_rows):
        raise ValueError("the pool is smaller than the group")
    pool_depth = log_depth[pool_rows]
    available = np.ones(len(pool_rows), dtype=bool)
    picked = np.empty(len(group_rows), dtype=np.int64)
    for k in rng.permutation(len(group_rows)):
        gap = np.where(available, np.abs(pool_depth - log_depth[group_rows[k]]), np.inf)
        j = int(np.argmin(gap))
        available[j] = False
        picked[k] = pool_rows[j]
    return np.sort(picked)


def bh_log10(log10p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values in log10, computed from log10 p (stable when p underflows)."""
    log10p = np.asarray(log10p, dtype=np.float64)
    m = len(log10p)
    order = np.argsort(log10p)
    ranked = log10p[order] + np.log10(m) - np.log10(np.arange(1, m + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 0.0)
    return out


def two_sided_log10p(z: np.ndarray) -> np.ndarray:
    return np.minimum((np.log(2.0) + stats.norm.logsf(np.abs(z))) / np.log(10.0), 0.0)


def log2_ratio(group_mean: np.ndarray, reference_mean: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(group_mean > 0, np.log2(group_mean / reference_mean), FLOOR)
    return np.maximum(ratio, FLOOR)


class SortedReference:
    """CP10k of reference cells for chosen genes: per-gene sorted values, flattened with a per-gene offset."""

    def __init__(self, values: sparse.csr_matrix, rows: np.ndarray, genes: np.ndarray):
        block = values[rows][:, genes].toarray().astype(np.float64).T          # genes x cells
        if block.max(initial=0.0) >= SPAN:
            raise ValueError("CP10k value above SPAN; raise SPAN")
        self.rows, self.genes, self.n = np.asarray(rows), np.asarray(genes), block.shape[1]
        self.mean = block.mean(axis=1)
        self.zeros = (block == 0).sum(axis=1)
        block.sort(axis=1)
        self.offset = np.arange(block.shape[0], dtype=np.float64)[:, None] * SPAN
        self.flat = (block + self.offset).ravel()


def rank_sum(values: sparse.csr_matrix, rows: np.ndarray, reference: SortedReference) -> dict:
    """Group (rows) against the reference for every gene of the reference; z > 0 means higher in the group."""
    group = values[rows][:, reference.genes].toarray().astype(np.float64).T     # genes x cells
    n1, n2 = group.shape[1], reference.n
    shifted = group + reference.offset
    start = (np.arange(group.shape[0]) * n2)[:, None]
    below = np.searchsorted(reference.flat, shifted, side="left") - start
    not_above = np.searchsorted(reference.flat, shifted, side="right") - start
    u = below.sum(axis=1) + 0.5 * (not_above - below).sum(axis=1)               # pairs with group > reference
    n = n1 + n2
    t0 = (group == 0).sum(axis=1) + reference.zeros
    variance = n1 * n2 / 12.0 * ((n + 1) - (t0 ** 3 - t0) / (n * (n - 1)))
    centred = u - n1 * n2 / 2.0
    z = np.zeros_like(centred)
    ok = variance > 0
    z[ok] = (centred[ok] - 0.5 * np.sign(centred[ok])) / np.sqrt(variance[ok])
    log10p = two_sided_log10p(z)
    mean = group.mean(axis=1)
    return {"log2fc": log2_ratio(mean, reference.mean), "z": z, "log10p": log10p, "log10q": bh_log10(log10p),
            "mean_cp10k": mean, "mean_cp10k_reference": reference.mean,
            "detected": 1.0 - (group == 0).mean(axis=1), "detected_reference": 1.0 - reference.zeros / n2}


def welch_log1p(values: sparse.csr_matrix, rows: np.ndarray, reference_rows: np.ndarray, genes: np.ndarray) -> dict:
    """Welch z on log1p(CP10k), group against reference (the private-z statistic of notebook 01.5)."""
    def moments(r):
        block = values[r][:, genes].astype(np.float64)
        block.data = np.log1p(block.data)
        mean = np.asarray(block.mean(axis=0)).ravel()
        square = np.asarray(block.multiply(block).mean(axis=0)).ravel()
        return mean, np.maximum(square - mean ** 2, 0.0) * len(r) / (len(r) - 1), len(r)

    m1, v1, n1 = moments(rows)
    m2, v2, n2 = moments(reference_rows)
    se = np.sqrt(v1 / n1 + v2 / n2)
    z = np.zeros_like(m1)
    ok = se > 0
    z[ok] = (m1[ok] - m2[ok]) / se[ok]
    log10p = two_sided_log10p(z)
    return {"z": z, "log10p": log10p, "log10q": bh_log10(log10p)}
