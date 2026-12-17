"""Programme scores (brief §4.1–4.2).

y_cg = log1p(target_sum * x_cg / total_c); measurable gene = detected in >= f of calibration controls;
S_cp = mean over retained members of y_cg; sigma_p = SD over calibration controls; z = (mean_A S - mean_C S) / sigma.
Exclusions are handled by subtracting the excluded members from per-cell programme sums, so scores can be
recomputed per exclusion variant (target-only exclusion is per perturbed gene) without re-reading counts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def normalise_log1p(counts_cells_x_genes: sp.csr_matrix, totals: np.ndarray, target_sum: float = 1e4) -> sp.csr_matrix:
    """Row-normalise by the cell's *total over all genes* (totals), scale and log1p. Sparsity preserved."""
    m = sp.csr_matrix(counts_cells_x_genes, dtype=np.float64)
    scale = target_sum / np.asarray(totals, dtype=np.float64)
    m = sp.diags(scale) @ m
    m.data = np.log1p(m.data)
    return sp.csr_matrix(m, dtype=np.float32)


def measurable_genes(counts_cells_x_genes: sp.csr_matrix, calib_rows: np.ndarray, min_fraction: float) -> np.ndarray:
    """Boolean mask over genes: detected (count > 0) in >= min_fraction of calibration-control cells."""
    sub = counts_cells_x_genes[calib_rows]
    det = np.asarray((sub > 0).sum(axis=0)).ravel() / sub.shape[0]
    return det >= min_fraction


def programme_matrix(sets: dict[str, list[str]], genes: pd.Index | list[str]) -> tuple[sp.csr_matrix, list[str]]:
    """Indicator matrix genes x programmes for the given (already filtered) gene list."""
    gidx = {g: i for i, g in enumerate(genes)}
    names = sorted(sets)
    rows, cols = [], []
    for j, p in enumerate(names):
        for g in sets[p]:
            if g in gidx:
                rows.append(gidx[g]); cols.append(j)
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(genes), len(names)))
    return M, names


def programme_sums(Y: sp.csr_matrix, M: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell sums of y over programme members (cells x P) and member counts (P,)."""
    sums = np.asarray((Y @ M).todense(), dtype=np.float64)
    n = np.asarray(M.sum(axis=0)).ravel()
    return sums, n


def scores_with_exclusion(sums: np.ndarray, n: np.ndarray, Y_excl: np.ndarray | None, M_excl: np.ndarray | None,
                          min_genes: int) -> tuple[np.ndarray, np.ndarray]:
    """Programme scores after removing excluded genes.
    Y_excl: cells x E dense y-values of the excluded genes; M_excl: E x P indicator (which excluded genes are members).
    Returns S (cells x P, NaN for dropped programmes) and a boolean mask of retained programmes (>= min_genes)."""
    if Y_excl is None or M_excl is None or M_excl.shape[0] == 0:
        s, nn = sums, n.astype(float)
    else:
        s = sums - Y_excl @ M_excl
        nn = n - M_excl.sum(axis=0)
    keep = nn >= min_genes
    S = np.full_like(sums, np.nan, dtype=np.float64)
    S[:, keep] = s[:, keep] / nn[keep]
    return S, keep


def sigma_p(S: np.ndarray, calib_rows: np.ndarray) -> np.ndarray:
    """SD over calibration-control cells (ddof=1)."""
    return np.nanstd(S[calib_rows], axis=0, ddof=1)


def z_vector(S: np.ndarray, sigma: np.ndarray, A_rows: np.ndarray, C_rows: np.ndarray) -> np.ndarray:
    """Response vector z_p(A, C) = (mean_A S_p - mean_C S_p) / sigma_p; programmes with sigma 0 or NaN -> NaN."""
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (S[A_rows].mean(axis=0) - S[C_rows].mean(axis=0)) / sigma
    z[~np.isfinite(z)] = np.nan
    return z


def knockdown_stat(y_target: np.ndarray, pert_rows: np.ndarray, calib_rows: np.ndarray) -> dict:
    """Target knockdown per guide (brief §4.4): z-like statistic of the target gene's own normalised expression,
    perturbed vs calibration controls; also mean log-expression and fraction detected."""
    a, c = y_target[pert_rows], y_target[calib_rows]
    sd = c.std(ddof=1)
    return {"mean_y_pert": float(a.mean()), "mean_y_ctrl": float(c.mean()),
            "z_knockdown": float((a.mean() - c.mean()) / sd) if sd > 0 else float("nan"),
            "log2_ratio_of_means_expm1": float(np.log2((np.expm1(a).mean() + 1e-9) / (np.expm1(c).mean() + 1e-9))),
            "frac_detected_pert": float((a > 0).mean()), "frac_detected_ctrl": float((c > 0).mean()),
            "n_pert": int(len(a)), "n_ctrl": int(len(c))}
