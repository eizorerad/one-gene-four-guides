"""Alternative cell representations for the unchanged criterion (protocol alt-representation-v1).

Only the step "cell -> feature vector" differs from the frozen analysis. Every builder returns, per target, the
same dictionary that `common_direction.prepare_data` returns, so `common_direction.run_target`,
`guide_transfer.run_target` and the part-1 measurement are reused unchanged. Set scores follow the frozen float32
arithmetic of `prepare_data` exactly, so the Hallmark representation built here equals the frozen one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

SEED = 20260908
N_MAIN, N_REF, REPEATS = 120, 60, 100


def control_pools(meta: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Each control guide split once into calibration / construction / evaluation (notebook 01, seed 20260908)."""
    pool = pd.Series("perturbation", index=meta.index)
    for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([seed, k]))
        for name, ix in zip(["calibration", "construction", "evaluation"], np.array_split(rng.permutation(group.index), 3)):
            pool.loc[ix] = name
    return pool


def log_normalise(X: sparse.csr_matrix, totals: np.ndarray) -> sparse.csr_matrix:
    """y = log1p(1e4 * x / L) with L the all-gene UMI total, in the exact float path of `prepare_data`."""
    Y = sparse.diags(10_000 / np.asarray(totals)) @ X.astype(np.float32)
    Y.data = np.log1p(Y.data)
    return Y.astype(np.float32).tocsr()


def measurable(X: sparse.csr_matrix, cal: np.ndarray, fraction: float = 0.01) -> np.ndarray:
    """Detected (count > 0) in at least `fraction` of the calibration controls."""
    return np.asarray(X[cal].getnnz(axis=0)).ravel() / len(cal) >= fraction


def membership_matrix(sets: dict[str, set], symbols: pd.Index, usable: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """genes x sets float32 indicator over usable genes, sets in sorted order (as `prepare_data`)."""
    names = sorted(sets)
    M = np.array([[g in sets[p] and usable[i] for p in names] for i, g in enumerate(symbols)], dtype=np.float32)
    return M, names


def random_sets(sizes: dict[str, int], universe: np.ndarray, draw: int, seed: int = SEED) -> dict[str, set]:
    """Representation B: one draw of sets with the given sizes, members without replacement from `universe`."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7001, draw]))
    return {name: set(rng.choice(universe, size=sizes[name], replace=False)) for name in sorted(sizes)}


def size_filtered(sets: dict[str, list[str]], usable_symbols: set, low: int, high: int) -> dict[str, set]:
    """Representation C: sets whose number of usable members lies in [low, high]."""
    out = {}
    for name, members in sets.items():
        kept = set(members) & usable_symbols
        if low <= len(kept) <= high:
            out[name] = kept
    return out


def pca_axes(Y_cal: np.ndarray, components: int) -> dict:
    """Representation A: principal axes of the calibration controls after centring/scaling every gene.

    Uses the eigendecomposition of the cell Gram matrix (exact for the leading components); the sign of each axis
    is fixed so that its largest-magnitude loading is positive. Genes with SD 0 must be removed beforehand."""
    Y_cal = np.asarray(Y_cal, dtype=np.float64)
    mean = Y_cal.mean(axis=0)
    sd = Y_cal.std(axis=0, ddof=1)
    if (sd <= 0).any():
        raise ValueError("Constant genes must be removed before the PCA fit.")
    Zc = (Y_cal - mean) / sd
    values, vectors = np.linalg.eigh(Zc @ Zc.T)
    order = np.argsort(values)[::-1][:components]
    values, vectors = values[order], vectors[:, order]
    if values[-1] <= 0:
        raise ValueError("Fewer positive components than requested.")
    loadings = (Zc.T @ vectors) / np.sqrt(values)
    sign = np.sign(loadings[np.abs(loadings).argmax(axis=0), np.arange(components)])
    loadings *= sign
    explained = values / (Zc ** 2).sum()
    return dict(mean=mean, sd=sd, loadings=loadings, singular_values=np.sqrt(values), explained=explained)


def project(Y: sparse.csr_matrix, axes: dict) -> np.ndarray:
    """Scores of every row of Y on the PCA axes: ((Y - mean) / sd) @ loadings, without densifying Y."""
    weights = axes["loadings"] / axes["sd"][:, None]
    return np.asarray(Y @ weights, dtype=np.float64) - (axes["mean"] / axes["sd"]) @ axes["loadings"]


def target_dict(target: str, panel: list[str], meta: pd.DataFrame, z: np.ndarray, names: np.ndarray,
                cal: np.ndarray, con: np.ndarray, eva: np.ndarray) -> dict:
    """The per-target dictionary of `common_direction.prepare_data`, from a scaled cells x features matrix z.

    `meta` and the rows of z are the selected cells (controls + cohort cells) in source order."""
    ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
    rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
    return {"target": target, "target_index": panel.index(target), "ids": ids,
            "cells": [meta.cell.iloc[r].to_numpy() for r in rows],
            "groups": [z[r].astype(np.float64) for r in rows], "names": np.asarray(names),
            "cal": z[cal].mean(axis=0, dtype=np.float64), "build": z[con].mean(axis=0, dtype=np.float64),
            "eval": z[eva].mean(axis=0, dtype=np.float64)}


def set_scores(Y: sparse.csr_matrix, membership: np.ndarray, target_column: int | None, cal: np.ndarray,
               min_genes: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Set means with the target removed, scaled by the calibration SD; float32 path of `prepare_data`.

    Returns z (cells x retained sets) and the boolean mask of retained sets."""
    members = membership.copy()
    if target_column is not None:
        members[target_column] = 0
    n = members.sum(axis=0)
    keep = n >= min_genes
    scores = (Y @ sparse.csr_matrix(members[:, keep])).toarray() / n[keep]
    scale = scores[cal].std(axis=0, ddof=1)
    valid = np.isfinite(scale) & (scale > 0)
    mask = keep.copy()
    mask[keep] = valid
    return scores[:, valid] / scale[valid], mask


def gene_scores(Y: sparse.csr_matrix, drop_column: int | None, cal: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Representation D: every gene its own feature, scaled by its calibration SD, only for `rows` (float64).

    Returns z (len(rows) x retained genes) and the boolean mask of retained genes."""
    columns = np.ones(Y.shape[1], dtype=bool)
    if drop_column is not None:
        columns[drop_column] = False
    sub = Y[cal][:, columns].toarray().astype(np.float64)
    scale = sub.std(axis=0, ddof=1)
    valid = scale > 0
    mask = columns.copy()
    mask[columns] = valid
    z = Y[rows][:, mask].toarray().astype(np.float64) / scale[valid]
    return z, mask


def part1_measure(d: dict, gene_number: int, n_main: int = N_MAIN, n_ref: int = N_REF, repeats: int = REPEATS,
                  seed: int = SEED) -> dict:
    """Notebook-01 design at one N: per repeat 60 reference cells per guide, the next N construction cells.

    Returns `same`, `other`, E (1 - cosine, means over guides then repeats) and the per-repeat values."""
    groups = d["groups"]
    same_r, other_r = [], []
    off = ~np.eye(4, dtype=bool)
    for repeat in range(repeats):
        builds, refs = [], []
        for i, g in enumerate(groups):
            order = np.random.default_rng(np.random.SeedSequence([seed, gene_number, repeat, i])).permutation(len(g))
            refs.append(g[order[:n_ref]].mean(axis=0) - d["eval"])
            builds.append(g[order[n_ref:][:n_main]].mean(axis=0) - d["build"])
        a, b = np.vstack(builds), np.vstack(refs)
        norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
        distance = 1 - np.clip(np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0), -1, 1)
        same_r.append(np.diagonal(distance).mean())
        other_r.append(distance[off].mean())
    same, other = float(np.mean(same_r)), float(np.mean(other_r))
    return dict(same=same, other=other, E=other - same, same_repeats=np.array(same_r), other_repeats=np.array(other_r))


def envelope(comparison: pd.DataFrame, scenario: str = "original_norms") -> pd.DataFrame:
    """Per target: splits whose observed E exceeds the highest 95% model quantile over all splits (report §3)."""
    rows = comparison.loc[comparison.scenario == scenario]
    out = rows.groupby("target").apply(lambda g: pd.Series({
        "above_every_split_range": int((g.observed_E > g.E_q95.max()).sum()),
        "above_own_range": int((g.observed_E > g.E_q95).sum()),
        "highest_upper_bound": g.E_q95.max(),
        "observed_E_median": g.observed_E.median(),
        "same_gap_median": (g.observed_same - g.model_same).median(),
        "available_splits": int(g.status.eq("available").sum())}), include_groups=False)
    return out
