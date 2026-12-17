"""Comparison metrics (brief §4.2): cosine disagreement, RMSE, magnitude, per-programme differences.
All functions ignore programmes that are NaN in either vector (dropped programmes)."""
from __future__ import annotations

import numpy as np


def _pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def magnitude(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.nansum(a * a)))


def d_cos(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine similarity; scale-invariant for positive scaling; 0 for identical direction; NaN if a norm is 0."""
    a, b = _pair(a, b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(1.0 - np.dot(a, b) / (na * nb))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _pair(a, b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def sq_error(a: np.ndarray, b: np.ndarray) -> float:
    """Squared L2 error (sum over programmes) — the quantity of the additive model (brief §4.3)."""
    a, b = _pair(a, b)
    return float(np.sum((a - b) ** 2))


def per_programme_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)


def cosine_margin(query: np.ndarray, dictionary: np.ndarray, true_index: int) -> tuple[float, int, float]:
    """Recognition helpers (optional analysis): (margin, rank of the true entry (1 = best), top-1 hit)."""
    q = np.asarray(query, dtype=np.float64)
    sims = []
    for row in dictionary:
        a, b = _pair(q, row)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        sims.append(np.dot(a, b) / (na * nb) if na > 0 and nb > 0 else -np.inf)
    sims = np.asarray(sims)
    others = np.delete(sims, true_index)
    margin = float(sims[true_index] - others.max())
    rank = int(1 + (sims > sims[true_index]).sum())
    return margin, rank, float(rank == 1)
