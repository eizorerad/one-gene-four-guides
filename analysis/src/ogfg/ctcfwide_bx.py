"""B-X, the within-spacer across-line test of the external CTCF task (decision 502 §6 with Amendment 1 §A1.1-A1.5).

Data: one row per guide-in-line (gene, spacer, line) with an exposure x (footprint CTCF rank, standardised per line), an
outcome y, a nuisance z (footprint accessibility rank, standardised per line) and a weight w. Within each gene, every
variable is projected off spacer and line fixed effects by weighted least squares on the gene's own observation mask
(A1.1); residuals at floating-point scale are set to zero. The statistic is the weighted correlation of the
nuisance-partialled exposure and outcome residuals. Its null permutes, within each gene, the line labels of the gene's
exposure block among the lines in which the gene has outcomes (A1.2); the projection and the nuisance regression are
redone in every draw. Known-null calibration and power re-sign the outcome residuals by gene (Rademacher) after
removing any observed association (A1.2, A1.5).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np
import pandas as pd

ZERO = 1e-9


def projector(spacers: np.ndarray, lines: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """I - X (X'WX)^+ X'W for spacer and line fixed effects (one gene, its observed rows)."""
    s_levels, s_idx = np.unique(spacers, return_inverse=True)
    l_levels, l_idx = np.unique(lines, return_inverse=True)
    n = len(spacers)
    X = np.zeros((n, len(s_levels) + max(len(l_levels) - 1, 0)))
    X[np.arange(n), s_idx] = 1.0
    for j in range(1, len(l_levels)):
        X[l_idx == j, len(s_levels) + j - 1] = 1.0
    W = np.diag(weights)
    return np.eye(n) - X @ np.linalg.pinv(X.T @ W @ X) @ X.T @ W


def zero_small(values: np.ndarray, scale: float) -> np.ndarray:
    out = np.array(values, dtype=float, copy=True)
    out[np.abs(out) <= ZERO * max(scale, 1e-300)] = 0.0
    return out


@dataclass
class Design:
    """Projected quantities of one endpoint, ready for the statistic and its null."""
    genes: np.ndarray            # gene label per row
    w: np.ndarray
    xr: np.ndarray               # projected exposure
    yr: np.ndarray               # projected outcome
    zr: np.ndarray | None        # projected nuisance (None = no nuisance)
    blocks: list                 # per gene: (row indices, projector, exposure matrix, line labels, spacer codes, line codes)
    scale_x: float = 1.0         # SD of the raw exposure: the floating-point zero threshold of every projected exposure


def build(table: pd.DataFrame, x: str, y: str, z: str | None, w: str, exposure: pd.DataFrame) -> Design:
    """`table`: rows with gene, spacer, line and the columns named; `exposure`: (spacer, line) -> x for every spacer of
    the gene in every line (used to permute blocks). Rows with a missing x, y, z or w are dropped first."""
    cols = ["gene", "spacer", "line", x, y, w] + ([z] if z else [])
    t = table.dropna(subset=cols).reset_index(drop=True)
    scale = {c: float(t[c].std(ddof=0)) if len(t) > 1 else 1.0 for c in [x, y] + ([z] if z else [])}
    xr, yr = np.zeros(len(t)), np.zeros(len(t))
    zr = np.zeros(len(t)) if z else None
    blocks = []
    lookup = exposure.set_index(["spacer", "line"])["x"]
    for gene, rows in t.groupby("gene", sort=True).groups.items():
        rows = np.asarray(rows)
        sub = t.loc[rows]
        if sub.line.nunique() < 2 or sub.spacer.nunique() < 2:
            continue                                      # no within-spacer, across-line contrast in this gene
        P = projector(sub.spacer.to_numpy(), sub.line.to_numpy(), sub[w].to_numpy(float))
        xr[rows] = P @ sub[x].to_numpy(float)
        yr[rows] = P @ sub[y].to_numpy(float)
        if z:
            zr[rows] = P @ sub[z].to_numpy(float)
        line_labels = sorted(sub.line.unique())
        spacer_labels = sorted(sub.spacer.unique())
        E = np.array([[lookup.get((s, l), np.nan) for l in line_labels] for s in spacer_labels])
        s_code = np.searchsorted(spacer_labels, sub.spacer.to_numpy())
        l_code = np.searchsorted(line_labels, sub.line.to_numpy())
        blocks.append((rows, P, E, line_labels, s_code, l_code))
    xr, yr = zero_small(xr, scale[x]), zero_small(yr, scale[y])
    if z:
        zr = zero_small(zr, scale[z])
    return Design(t.gene.to_numpy(), t[w].to_numpy(float), xr, yr, zr, blocks, scale[x])


def partial(v: np.ndarray, zr: np.ndarray | None, w: np.ndarray) -> np.ndarray:
    """Weighted residual of v (vector or rows x draws matrix) on zr, pooled over all rows."""
    if zr is None:
        return v
    denom = float((w * zr * zr).sum())
    if denom <= 0:
        return v
    if v.ndim == 1:
        return v - zr * float((w * zr * v).sum()) / denom
    return v - zr[:, None] * ((w * zr) @ v)[None, :] / denom


def correlation(xp: np.ndarray, yp: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted correlation through the origin of projected (mean-zero within gene) residuals; xp may be a matrix."""
    num = (w * yp) @ xp
    den = np.sqrt(((w[:, None] * xp * xp) if xp.ndim == 2 else w * xp * xp).sum(axis=0) * float((w * yp * yp).sum()))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def statistic(d: Design) -> float:
    return float(correlation(partial(d.xr, d.zr, d.w), partial(d.yr, d.zr, d.w), d.w))


def permuted_exposures(d: Design, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Projected, nuisance-partialled exposure under n_draws within-gene line-block permutations (rows x draws)."""
    out = np.zeros((len(d.w), n_draws))
    for rows, P, E, line_labels, s_code, l_code in d.blocks:
        k = len(line_labels)
        perms = np.array(list(itertools.permutations(range(k))))
        pick = perms[rng.integers(0, len(perms), n_draws)]          # draws x k
        Xstar = E[s_code[:, None], pick[:, l_code].T]               # rows x draws: exposure of line pi(l)
        out[rows] = P @ Xstar
    out[np.abs(out) <= ZERO * max(d.scale_x, 1e-300)] = 0.0
    return partial(out, d.zr, d.w)


def permutation_p(d: Design, xp_null: np.ndarray, yp: np.ndarray | None = None) -> tuple[float, float]:
    """Two-sided permutation p of the statistic (observed or for a supplied outcome residual), with T."""
    yp = partial(d.yr, d.zr, d.w) if yp is None else yp
    xp = partial(d.xr, d.zr, d.w)
    t = float(correlation(xp, yp, d.w))
    null = correlation(xp_null, yp, d.w)
    p = (1 + int(np.sum(np.abs(null) >= abs(t) - 1e-12))) / (1 + xp_null.shape[1])
    return p, t


def gene_signs(genes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    labels, idx = np.unique(genes, return_inverse=True)
    return rng.choice([-1.0, 1.0], size=len(labels))[idx]


def null_outcome(d: Design) -> np.ndarray:
    """Outcome residual with the observed (partialled) exposure association removed."""
    xp, yp = partial(d.xr, d.zr, d.w), partial(d.yr, d.zr, d.w)
    denom = float((d.w * xp * xp).sum())
    beta = float((d.w * xp * yp).sum()) / denom if denom > 0 else 0.0
    return yp - beta * xp


def planted(d: Design, e: np.ndarray, eta: float) -> np.ndarray:
    """e + beta_eta u with incremental partial R^2 eta (A1.5): beta = sqrt(eta/(1-eta) e'We / u'Wu)."""
    u = partial(d.xr, d.zr, d.w)
    uu = float((d.w * u * u).sum())
    if eta <= 0 or uu <= 0:
        return e
    beta = np.sqrt(eta / (1 - eta) * float((d.w * e * e).sum()) / uu)
    return e + beta * u


def holm(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    order = np.argsort(pvalues)
    reject = [False] * len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] <= alpha / (len(pvalues) - rank):
            reject[i] = True
        else:
            break
    return reject


def wild_bootstrap_p(d: Design, n_draws: int, rng: np.random.Generator) -> float:
    """Secondary null: gene-clustered Rademacher re-signing of the outcome residual, studentised statistic."""
    xp, yp = partial(d.xr, d.zr, d.w), partial(d.yr, d.zr, d.w)
    labels, idx = np.unique(d.genes, return_inverse=True)

    def studentised(y):
        contrib = np.bincount(idx, weights=d.w * xp * y, minlength=len(labels))
        se = np.sqrt((contrib ** 2).sum())
        return contrib.sum() / se if se > 0 else 0.0

    t = studentised(yp)
    hits = 0
    for _ in range(n_draws):
        s = rng.choice([-1.0, 1.0], size=len(labels))[idx]
        hits += abs(studentised(yp * s)) >= abs(t) - 1e-12
    return (1 + hits) / (1 + n_draws)


def cluster_interval(d: Design, n_draws: int, rng: np.random.Generator, level: float = 0.95) -> tuple[float, float]:
    """Gene-clustered percentile bootstrap interval of the statistic (projected values held fixed)."""
    xp, yp = partial(d.xr, d.zr, d.w), partial(d.yr, d.zr, d.w)
    labels, idx = np.unique(d.genes, return_inverse=True)
    sxy = np.bincount(idx, weights=d.w * xp * yp, minlength=len(labels))
    sxx = np.bincount(idx, weights=d.w * xp * xp, minlength=len(labels))
    syy = np.bincount(idx, weights=d.w * yp * yp, minlength=len(labels))
    draws = rng.integers(0, len(labels), size=(n_draws, len(labels)))
    counts = np.apply_along_axis(lambda r: np.bincount(r, minlength=len(labels)), 1, draws)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (counts @ sxy) / np.sqrt((counts @ sxx) * (counts @ syy))
    lo, hi = np.nanpercentile(t, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)
