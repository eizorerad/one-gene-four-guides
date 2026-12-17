"""Notebook 01.10, module M1: normalisation schemes, thinning (closure) simulation and spike-in power map.

Helpers only; the draws themselves are run by `scripts/78_nb01_10_m1.py`. A "block" is a dense cells x tested-genes
array of raw UMI of the chosen cells. Conditional simulations (thinning, spike-ins) are stress tests of a procedure
under stated scenarios; they do not estimate how much of a real response is an artefact.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import guide_response as gr
from .guide_specific import Capture, DEPTH_BINS


def depth_bins_of(cap: Capture, log_depth: np.ndarray) -> np.ndarray:
    """Depth bin of arbitrary cells on the bin edges of the calibration controls (same edges as `cap.depth_bin`)."""
    edges = np.quantile(cap.log_depth[cap.cal], np.linspace(0, 1, DEPTH_BINS + 1)[1:-1])
    return np.digitize(log_depth, edges)


def matched_reference_bins(group_bins: np.ndarray, reference_rows: np.ndarray, reference_bins: np.ndarray,
                           rng: np.random.Generator) -> np.ndarray:
    """`guide_response.matched_reference` for a group given by its depth bins (the group need not be a set of rows)."""
    counts = np.bincount(group_bins, minlength=DEPTH_BINS)
    share = counts / counts.sum()
    pools = [reference_rows[reference_bins == b] for b in range(DEPTH_BINS)]
    size = min(len(reference_rows), *[int(len(p) / s) for p, s in zip(pools, share) if s > 0])
    picked = [rng.choice(p, int(np.floor(size * s)), replace=False) for p, s in zip(pools, share) if s > 0]
    return np.sort(np.concatenate(picked))


def counts_universe(cap: Capture) -> sparse.csr_matrix:
    """Raw UMI of the tested genes, float32 (exact below 2^24), cells x tested genes."""
    return cap.X[:, cap.universe].astype(np.float32).tocsr()


def block_cp10k(block: np.ndarray, totals: np.ndarray) -> sparse.csr_matrix:
    return sparse.csr_matrix((block * (1e4 / np.asarray(totals, dtype=np.float64))[:, None]).astype(np.float32))


def thin_block(rng: np.random.Generator, block: np.ndarray, columns: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Binomial thinning of `columns` to `keep` probabilities. Returns the new block and the molecules removed per cell."""
    out = block.copy()
    sub = block[:, columns].astype(np.int64)
    kept = rng.binomial(sub, np.broadcast_to(keep, sub.shape))
    out[:, columns] = kept
    return out, (sub - kept).sum(axis=1)


def add_block(rng: np.random.Generator, block: np.ndarray, totals: np.ndarray, columns: np.ndarray, fraction: np.ndarray,
              factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Poisson addition raising `columns` by `factor`-fold on average: lambda = totals * fraction * (factor - 1)."""
    out = block.copy()
    added = rng.poisson(np.outer(totals, fraction) * (factor - 1.0))
    out[:, columns] = block[:, columns] + added
    return out, added.sum(axis=1)


def tmm_factor(group_mean: np.ndarray, reference_mean: np.ndarray, trim_m: float = 0.30, trim_a: float = 0.05) -> float:
    """TMM scaling factor of a group against a reference from their per-gene mean CP10k (unweighted, edgeR trimming)."""
    ok = (group_mean > 0) & (reference_mean > 0)
    m = np.log2(group_mean[ok] / reference_mean[ok])
    a = 0.5 * np.log2(group_mean[ok] * reference_mean[ok])
    keep = np.ones(len(m), dtype=bool)
    lo_m, hi_m = np.quantile(m, [trim_m, 1 - trim_m])
    lo_a, hi_a = np.quantile(a, [trim_a, 1 - trim_a])
    keep &= (m >= lo_m) & (m <= hi_m) & (a >= lo_a) & (a <= hi_a)
    return float(2.0 ** m[keep].mean())


def stable_gene_set(cap: Capture, size: int = 500, min_detection: float = 0.5) -> np.ndarray:
    """Columns (of the tested genes) with the lowest variation of mean CP10k across the control guides, from the
    CONSTRUCTION controls only (no guide cell is used to choose the stable set)."""
    guide = cap.meta.Guide.to_numpy()
    rows = cap.con
    detection = cap.CP[rows].getnnz(axis=0) / len(rows)
    means = []
    for g in sorted(set(guide[rows])):
        r = rows[guide[rows] == g]
        means.append(np.asarray(cap.CP[r].mean(axis=0)).ravel())
    means = np.array(means)
    cv = means.std(axis=0) / np.maximum(means.mean(axis=0), 1e-12)
    cv[detection < min_detection] = np.inf
    return np.argsort(cv)[:size]


def gene_fraction(cap: Capture, rows: np.ndarray) -> np.ndarray:
    """Per tested gene: share of all-gene UMI in the given cells (the null model of the Pearson residuals)."""
    return np.asarray(cap.X[rows][:, cap.universe].sum(axis=0)).ravel() / cap.totals[rows].sum()


def pearson_residuals(block: np.ndarray, totals: np.ndarray, fraction: np.ndarray, theta: float = 100.0, clip: float = 10.0) -> np.ndarray:
    """Analytic Pearson residuals (Lause et al. 2021) of a counts block with a depth-proportional mean and fixed theta."""
    mu = np.outer(totals, fraction)
    residual = (block - mu) / np.sqrt(mu + mu ** 2 / theta)
    return np.clip(residual, -clip, clip)
