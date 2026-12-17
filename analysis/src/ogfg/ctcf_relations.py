"""Relation statistics of the CTCF task's question B (decision 300 §4 as amended by consultation 301).

B1 reuses notebook 01.6's within-gene machinery (`ogfg.guide_context`): the mean over genes of the within-gene Spearman
correlation, with knockdown labels permuted within genes as the reference. What is added here is the diagnostic that must
be printed **before** the join (how many genes can carry the test at all, how many ties the feature has, the smallest
attainable p) and B2's conditional statistic.

B2 asks whether promoter CTCF adds information about knockdown depth **beyond target expression**, over 16 genes:

* `partial_spearman(x, y, z)` — Spearman of the residuals of rank(x) and rank(y) after removing rank(z) linearly;
* `freedman_lane_p` — the Freedman–Lane permutation null: the reduced model y ~ z is fitted once, its residuals are
  permuted, the permuted response is rebuilt as fitted + permuted residual, and the statistic is recomputed. Permuting
  raw labels instead would destroy the x-z relationship and test a different hypothesis.

Nothing here reads a CTCF file; the functions take arrays, so they are tested on planted data.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def within_gene_diagnostics(feature: np.ndarray, gene_ids: np.ndarray) -> dict:
    """What a within-gene rank test can see in this feature before any outcome is joined."""
    feature, gene_ids = np.asarray(feature, dtype=float), np.asarray(gene_ids)
    genes = np.unique(gene_ids)
    informative, tied, constant, distinct = [], 0, 0, []
    for g in genes:
        values = feature[gene_ids == g]
        values = values[np.isfinite(values)]
        n_distinct = len(np.unique(values))
        distinct.append(n_distinct)
        if len(values) < 2 or n_distinct < 2:
            constant += 1
            continue
        informative.append(g)
        if n_distinct < len(values):
            tied += 1
    return {"genes": len(genes), "informative_genes": len(informative), "constant_genes": constant,
            "genes_with_ties": tied, "informative_gene_ids": informative,
            "median_distinct_values": float(np.median(distinct)) if distinct else float("nan")}


def attainable_p(n_informative: int, n_per_gene: int = 4, two_sided: bool = True) -> float:
    """Tie-free bound: every informative gene ordered perfectly under label permutation.

    Valid only when the feature has no ties inside any gene. With ties a gene cannot reach |rho| = 1 and several
    orders share its maximum, so this number is wrong in both directions; use `attainable_p_exact`, which enumerates
    the orders of the actual feature values (consultation 303)."""
    if n_informative <= 0:
        return 1.0
    from math import factorial
    probability = (1.0 / factorial(n_per_gene)) ** n_informative
    return min(1.0, (2.0 if two_sided else 1.0) * probability)


def attainable_p_exact(feature: np.ndarray, gene_ids: np.ndarray, n_draws: int | None = None,
                       two_sided: bool = True) -> dict:
    """Optimistic extremal mass of the mean within-gene Spearman, by enumerating each gene's label orders.

    For every informative gene the outcome labels take all n! orders with equal probability; the gene's own largest
    |rho| and the share of orders attaining it follow from the feature values themselves, ties included. The product
    of those shares is the probability that every gene simultaneously attains its maximum -- an optimistic bound on
    the smallest p the statistic can reach. With `n_draws` the Monte-Carlo floor 1/(1 + n_draws) is returned beside
    it: a permutation p can never go below that however extreme the data."""
    from itertools import permutations
    feature, gene_ids = np.asarray(feature, dtype=float), np.asarray(gene_ids)
    share, best_rho, informative = 1.0, [], 0
    for g in np.unique(gene_ids):
        values = feature[gene_ids == g]
        values = values[np.isfinite(values)]
        if len(values) < 2 or len(np.unique(values)) < 2:
            continue
        informative += 1
        orders = list(permutations(range(len(values))))
        rhos = np.array([stats.spearmanr(values, o).statistic for o in orders])
        top = np.nanmax(rhos)                       # the signed maximum: the mean is extremal only if every gene agrees
        share *= float(np.mean(np.isclose(rhos, top)))
        best_rho.append(float(top))
    mass = min(1.0, (2.0 if two_sided else 1.0) * share) if informative else 1.0
    out = {"informative_genes": informative, "extremal_mass": mass,
           "max_rho_per_gene": best_rho,
           "max_mean_rho": float(np.mean(best_rho)) if best_rho else float("nan")}
    if n_draws:
        out["monte_carlo_floor"] = 1.0 / (1 + n_draws)
        out["reportable_floor"] = max(mass, 1.0 / (1 + n_draws))
    return out


def _rank(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(np.asarray(a, dtype=float))


def _residual(y: np.ndarray, design: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ coefficients


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of x and y given z: Pearson correlation of the rank residuals on rank(z)."""
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    design = np.c_[np.ones(len(rz)), rz]
    ex, ey = _residual(rx, design), _residual(ry, design)
    if ex.std() == 0 or ey.std() == 0:
        return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def freedman_lane_p(x: np.ndarray, y: np.ndarray, z: np.ndarray, n_draws: int, seed) -> dict:
    """Two-sided Freedman-Lane permutation p for the partial Spearman of x and y given z.

    The nuisance relationship y ~ z is preserved: the reduced model is fitted on ranks, its residuals are permuted, and
    the response is rebuilt before the statistic is recomputed."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    observed = partial_spearman(x, y, z)
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    design = np.c_[np.ones(len(rz)), rz]
    coefficients, *_ = np.linalg.lstsq(design, ry, rcond=None)
    fitted = design @ coefficients
    residual = ry - fitted
    ex_fixed = _residual(rx, design)
    rng = np.random.default_rng(seed)
    extreme = extreme_reranked = 0
    null = np.empty(n_draws)
    for k in range(n_draws):
        rebuilt = fitted + rng.permutation(residual)
        # Freedman-Lane on the rank-transformed model: the rebuilt response stays on the rank scale it was fitted on
        # (Winkler et al.; consultation 304). Re-ranking it is a variant, reported beside this one.
        ey = _residual(rebuilt, design)
        null[k] = 0.0 if ex_fixed.std() == 0 or ey.std() == 0 else float(np.corrcoef(ex_fixed, ey)[0, 1])
        extreme += abs(null[k]) >= abs(observed) - 1e-12
        extreme_reranked += abs(partial_spearman(x, rebuilt, z)) >= abs(observed) - 1e-12
    return {"statistic": observed, "p": (1 + extreme) / (1 + n_draws), "n_draws": n_draws,
            "p_reranked_variant": (1 + extreme_reranked) / (1 + n_draws),
            "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "p_floor": 1.0 / (1 + n_draws)}


def leave_one_out(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Partial Spearman with each observation (a gene) removed in turn."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    out = np.empty(len(x))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        out[i] = partial_spearman(x[keep], y[keep], z[keep])
    return out
