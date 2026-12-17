"""The depth-residualised reading of a 01.6b panel (TASK §3: a depth-residualised variant beside every primary reading).

Depth is a confounder in this project, not a nuisance: halving the counts of the same cells moves all 50 programmes by
0.743 SD. The primary L1 reading controls it by **matching** — each panel is compared with calibration controls drawn to
its distribution of total UMI (decision 031). This module gives the second, structurally different control, by
**residualising**: every gene's log1p(CP10k) is regressed on centred log2 UMI over the calibration controls only, and
the fitted slope is removed from every cell, exactly as `depth_adjust.residualise` does for programme scores (centre at
the calibration mean, intercept not subtracted, no guide cell in the fit). The residualised group is then compared with
**all** calibration controls by the rank-sum test, with the general tie correction (residuals of zero counts differ by
cell depth, so the zero tie of the CP10k test no longer applies).

Matching and residualising fail in different ways — matching discards controls and can only equalise the depth
*distribution*; residualising assumes a linear, calibration-estimated dependence — so agreement between the two readings
is informative and disagreement is a finding to report, not to adjudicate.

Written for this task; it does not import the CTCF task's module of similar purpose, so that the two tasks stay
independent and a later comparison between them is a real replication.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats

from . import guide_response as gr


def log1p_cp10k(values: sparse.csr_matrix, rows: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """Dense float64 log1p(CP10k) of the chosen cells and genes."""
    return np.log1p(values[np.asarray(rows)][:, np.asarray(genes)].toarray().astype(np.float64))


def calibration_slope(calibration: np.ndarray, log2_umi_calibration: np.ndarray) -> tuple[np.ndarray, float]:
    """Per gene, the calibration-only OLS slope on centred log2 UMI (with an intercept), and the centre."""
    u = np.asarray(log2_umi_calibration, dtype=np.float64)
    if len(u) < 3:
        raise ValueError("at least three calibration cells are needed")
    centre = float(u.mean())
    design = np.c_[np.ones(len(u)), u - centre]
    return np.linalg.lstsq(design, np.asarray(calibration, dtype=np.float64), rcond=None)[0][1], centre


def residualise(block: np.ndarray, log2_umi: np.ndarray, slope: np.ndarray, centre: float) -> np.ndarray:
    """`block - (log2_umi - centre) * slope`: the slope removed, the intercept kept (as `depth_adjust.residualise`)."""
    return np.asarray(block, dtype=np.float64) - np.outer(np.asarray(log2_umi, dtype=np.float64) - centre, slope)


def rank_sum_dense(group: np.ndarray, reference: np.ndarray) -> dict:
    """Column-wise two-sided Wilcoxon rank-sum of `group` against `reference` (cells x genes), normal approximation
    with continuity and the general tie correction; z > 0 means higher in the group. BH in log10 within the call."""
    group = np.asarray(group, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    n1, n2 = group.shape[0], reference.shape[0]
    if n1 < 1 or n2 < 1:
        raise ValueError("both samples need at least one cell")
    combined = np.vstack([group, reference])
    ranks = stats.rankdata(combined, axis=0)
    u = ranks[:n1].sum(axis=0) - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    ties = np.zeros(combined.shape[1])
    for j in range(combined.shape[1]):              # sum over tie groups of (t^3 - t)
        _, counts = np.unique(combined[:, j], return_counts=True)
        counts = counts[counts > 1].astype(np.float64)
        ties[j] = float(((counts ** 3) - counts).sum())
    variance = n1 * n2 / 12.0 * ((n + 1) - ties / (n * (n - 1)))
    centred = u - n1 * n2 / 2.0
    z = np.zeros_like(centred)
    ok = variance > 0
    z[ok] = (centred[ok] - 0.5 * np.sign(centred[ok])) / np.sqrt(variance[ok])
    log10p = gr.two_sided_log10p(z)
    return {"z": z, "log10p": log10p, "log10q": gr.bh_log10(log10p),
            "mean_difference": group.mean(axis=0) - reference.mean(axis=0)}
