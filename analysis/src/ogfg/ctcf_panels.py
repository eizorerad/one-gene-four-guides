"""Gene-level response tables for the CTCF task (decision 300): notebook 01.6b's panels, with every tested gene kept.

`ogfg.guide_response.rank_sum` (01.6b's engine, unchanged) serves the CP10k readings. The depth-residualised reading
needs a rank-sum test on real-valued data, where ties are no longer confined to zeros, so it has its own function here:

* `rank_sum_dense`: two-sided Wilcoxon rank-sum, normal approximation, continuity correction and the full tie correction,
  for every column of a group block against a reference block (z > 0 means higher in the group). On non-negative data
  whose only ties are zeros it equals `guide_response.rank_sum`; on any data it equals `scipy.stats.mannwhitneyu`
  (asymptotic, continuity-corrected); both are tested.
* `depth_residual`: log1p(CP10k) minus a calibration-only least-squares slope times centred log2 UMI, the definition of
  `ogfg.depth_adjust.residualise` applied to gene columns.
* `depth_sensitivity`: Spearman correlation of every gene's CP10k with log UMI over chosen cells.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats

from . import guide_response as gr


def tie_term(block: np.ndarray) -> np.ndarray:
    """Per column, the sum over groups of tied values of t^3 - t."""
    block = np.asarray(block)
    n, g = block.shape
    if n == 0:
        return np.zeros(g)
    ordered = np.sort(block, axis=0)
    new = np.ones_like(ordered, dtype=bool)
    new[1:] = ordered[1:] != ordered[:-1]
    starts = np.flatnonzero(new.T.ravel())                 # column-major: every column starts a new run
    lengths = np.diff(np.append(starts, n * g)).astype(np.float64)
    column = starts // n
    return np.bincount(column, weights=lengths ** 3 - lengths, minlength=g)


def rank_sum_dense(group: np.ndarray, reference: np.ndarray) -> dict:
    """Group (cells x genes) against reference (cells x genes), column by column."""
    group, reference = np.asarray(group, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    n1, n2 = group.shape[0], reference.shape[0]
    combined = np.vstack([group, reference])
    ranks = stats.rankdata(combined, axis=0)
    u = ranks[:n1].sum(axis=0) - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    variance = n1 * n2 / 12.0 * ((n + 1) - tie_term(combined) / (n * (n - 1)))
    centred = u - n1 * n2 / 2.0
    z = np.zeros_like(centred)
    ok = variance > 0
    z[ok] = (centred[ok] - 0.5 * np.sign(centred[ok])) / np.sqrt(variance[ok])
    log10p = gr.two_sided_log10p(z)
    return {"z": z, "log10p": log10p, "log10q": gr.bh_log10(log10p),
            "mean": group.mean(axis=0), "mean_reference": reference.mean(axis=0)}


def log1p_block(values: sparse.csr_matrix, rows: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """Dense log1p(CP10k) of chosen rows and genes, float64."""
    block = values[rows][:, genes].toarray().astype(np.float64)
    return np.log1p(block)


def depth_slope(calibration_block: np.ndarray, log2_umi_calibration: np.ndarray) -> tuple[np.ndarray, float]:
    """Calibration-only OLS slope of every column on centred log2 UMI (with intercept), and the centre."""
    log2_umi_calibration = np.asarray(log2_umi_calibration, dtype=np.float64)
    centre = float(log2_umi_calibration.mean())
    design = np.c_[np.ones(len(log2_umi_calibration)), log2_umi_calibration - centre]
    slope = np.linalg.lstsq(design, calibration_block, rcond=None)[0][1]
    return slope, centre


def depth_residual(block: np.ndarray, log2_umi: np.ndarray, slope: np.ndarray, centre: float) -> np.ndarray:
    """Block minus slope x (log2 UMI - centre): the intercept is not subtracted (as `depth_adjust.residualise`)."""
    return np.asarray(block, dtype=np.float64) - np.outer(np.asarray(log2_umi, dtype=np.float64) - centre, slope)


def depth_sensitivity(values: sparse.csr_matrix, rows: np.ndarray, genes: np.ndarray, log_depth: np.ndarray) -> np.ndarray:
    """Spearman correlation of each gene's CP10k with log depth over `rows` (0 where a gene is constant)."""
    block = values[rows][:, genes].toarray().astype(np.float64)
    ranks = stats.rankdata(block, axis=0)
    depth_ranks = stats.rankdata(np.asarray(log_depth)[rows])
    ranks -= ranks.mean(axis=0)
    depth_ranks -= depth_ranks.mean()
    denominator = np.sqrt((ranks ** 2).sum(axis=0) * (depth_ranks ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (ranks * depth_ranks[:, None]).sum(axis=0) / denominator
    return np.where(denominator > 0, rho, 0.0)
