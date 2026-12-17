"""Gene-level comparisons of the Mixscale series (protocol mixscale-series-v1: L6 private-gene panels, N4 recurrent
private decreases): a group of cells against a reference group, gene by gene.

The statistic is the one of decisions 031 / 032 (notebook 01.6b), implemented here independently because the module
used there (`src/ogfg/guide_response.py`) is another session's untracked file:

* effect: log2 of the ratio of mean CP10k (all-gene denominator), floored at -8 when the group has no molecule;
* test: two-sided Wilcoxon rank-sum (Mann-Whitney U), normal approximation with continuity correction and the tie
  correction of the zero tie only (ties among non-zero CP10k values are rare; leaving them out makes the variance very
  slightly larger, i.e. the test very slightly conservative);
* q: Benjamini-Hochberg within one panel, in log10 so that tiny p stay finite;
* depth matching: reference cells drawn to the group's shares of 10 depth bins whose edges are calibration quantiles of
  log10 total UMI (decision 031 §3), the largest such sample without repeats.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats

FLOOR = -8.0


def cp10k(counts: sparse.spmatrix, totals: np.ndarray) -> sparse.csr_matrix:
    """Cells x genes counts -> float32 CP10k with the all-gene UMI denominator."""
    scale = sparse.diags((1e4 / np.asarray(totals, dtype=np.float64)).astype(np.float32))
    return (scale @ sparse.csr_matrix(counts).astype(np.float32)).tocsr()


def depth_bins(log_depth: np.ndarray, calibration_rows: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Bin index of every cell; edges at the calibration cells' quantiles (equal calibration shares per bin)."""
    edges = np.quantile(np.asarray(log_depth)[calibration_rows], np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(log_depth, edges)


def matched_reference(group_rows, reference_rows, bins, rng: np.random.Generator) -> np.ndarray:
    """Reference rows with the group's shares of depth bins: the largest sample the bins allow, without repeats."""
    group_rows, reference_rows = np.asarray(group_rows), np.asarray(reference_rows)
    n_bins = int(np.max(bins)) + 1
    share = np.bincount(bins[group_rows], minlength=n_bins) / len(group_rows)
    pools = [reference_rows[bins[reference_rows] == b] for b in range(n_bins)]
    size = min([len(reference_rows)] + [int(len(p) / s) for p, s in zip(pools, share) if s > 0])
    picked = [rng.choice(p, int(np.floor(size * s)), replace=False) for p, s in zip(pools, share) if s > 0]
    return np.sort(np.concatenate(picked))


def bh_log10(log10p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q in log10 from log10 p."""
    log10p = np.asarray(log10p, dtype=np.float64)
    m = len(log10p)
    if m == 0:
        return log10p
    order = np.argsort(log10p)
    ranked = log10p[order] + np.log10(m) - np.log10(np.arange(1, m + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 0.0)
    return out


def rank_sum_dense(group: np.ndarray, reference: np.ndarray) -> dict:
    """Genes x cells blocks (non-negative CP10k) -> per gene U, z (> 0: higher in the group), log10 p two-sided."""
    group = np.asarray(group, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    n1, n2 = group.shape[1], reference.shape[1]
    ref_sorted = np.sort(reference, axis=1)
    u = np.empty(group.shape[0])
    for k in range(group.shape[0]):                 # pairs with group > reference, ties counted one half
        lo = np.searchsorted(ref_sorted[k], group[k], side="left")
        hi = np.searchsorted(ref_sorted[k], group[k], side="right")
        u[k] = lo.sum() + 0.5 * (hi - lo).sum()
    n = n1 + n2
    t0 = (group == 0).sum(axis=1) + (reference == 0).sum(axis=1)
    variance = n1 * n2 / 12.0 * ((n + 1) - (t0 ** 3 - t0) / (n * (n - 1)))
    centred = u - n1 * n2 / 2.0
    z = np.zeros_like(centred)
    ok = variance > 0
    z[ok] = (centred[ok] - 0.5 * np.sign(centred[ok])) / np.sqrt(variance[ok])
    log10p = np.minimum((np.log(2.0) + stats.norm.logsf(np.abs(z))) / np.log(10.0), 0.0)
    return dict(U=u, z=z, log10p=log10p)


def compare(values: sparse.csr_matrix, group_rows, reference_rows, genes) -> dict:
    """One panel: the group's cells against the reference cells on the chosen gene columns of a cells x genes CP10k
    matrix. Returns log2 fold change, z, log10 p, BH log10 q (within the panel) and detection rates."""
    genes = np.asarray(genes)
    g = values[np.asarray(group_rows)][:, genes].toarray().T
    r = values[np.asarray(reference_rows)][:, genes].toarray().T
    test = rank_sum_dense(g, r)
    gm, rm = g.mean(axis=1, dtype=np.float64), r.mean(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lfc = np.where(gm > 0, np.log2(gm / rm), FLOOR)
    return dict(log2fc=np.maximum(lfc, FLOOR), z=test["z"], log10p=test["log10p"], log10q=bh_log10(test["log10p"]),
                detected=(g > 0).mean(axis=1), detected_reference=(r > 0).mean(axis=1))
