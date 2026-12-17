"""The perturbed / non-perturbed classifier of the Mixscape series (protocol mixscape-series-v1 §4.6 and Amendment 1
A1.2), a numpy implementation of the Mixscape idea.

Everything here was fixed before any response of the capture was read. The caller supplies a standardised expression
matrix (cells x measurable genes, log1p CP10k minus the calibration-NT mean, divided by the calibration-NT SD, clipped)
so that the heavy loading stays in the script; this module holds the procedure and its stopping rules.

Steps per target (A1.2): a 40-component PCA fitted on calibration-NT cells only; a cell's perturbation signature is its
standardised expression minus the mean of its 20 nearest calibration-NT neighbours in that PC space, within its
replicate side; gene-level DE of the tested cells against calibration NT (two-sided Mann-Whitney U, BH q < 0.05,
|delta mean signature| >= 0.1); a score = projection of the signature on the (KO-like minus NT) mean direction over
those genes, divided by that direction's squared norm; a two-component Gaussian mixture with the NT component fixed
inside EM and re-estimated between iterations. Iteration 1 tests every assigned cell, later iterations only the cells
called KO-like. The labels are "KO-like" (a phenotype), never measured editing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

PCS = 40
NEIGHBOURS = 20
Q = 0.05
MIN_DELTA = 0.1
MIN_GENES = 5
MAX_ITERATIONS = 10
EM_TOL = 1e-8
EM_MAX = 500
KO_SD_FLOOR = 0.1
MIN_SEPARATION = 0.5
MIN_WEIGHT = 0.01
POSTERIOR = 0.5


@dataclass
class Result:
    labels: np.ndarray                    # bool per tested cell: KO-like
    scores: np.ndarray                    # float per tested cell
    iterations: int
    genes: np.ndarray                     # indices of the DE genes of the last iteration
    weight: float                         # fitted KO weight
    ko_mean: float
    ko_sd: float
    nt_mean: float
    nt_sd: float
    separation: float                     # d' = (ko_mean - nt_mean) / nt_sd
    status: str                           # "classified", "no classifier", "degenerate", "oscillation", "exhausted"
    flags: list = field(default_factory=list)


def pca_axes(Z_cal: np.ndarray, components: int = PCS) -> np.ndarray:
    """Right singular vectors of the calibration-NT matrix (already centred by the standardisation), sign fixed so the
    largest-magnitude loading of each axis is positive. Exact SVD, no randomness."""
    Z_cal = np.asarray(Z_cal, dtype=np.float64)
    components = min(components, *Z_cal.shape)
    _, _, vh = np.linalg.svd(Z_cal, full_matrices=False)
    loadings = vh[:components].T
    sign = np.sign(loadings[np.abs(loadings).argmax(axis=0), np.arange(components)])
    sign[sign == 0] = 1.0
    return loadings * sign


def neighbour_means(Z: np.ndarray, pcs: np.ndarray, rows: np.ndarray, pool: np.ndarray, side=None,
                    k: int = NEIGHBOURS) -> np.ndarray:
    """Mean standardised expression of the k nearest `pool` cells of each row, in PC space, within the row's side.

    `side` (per cell, any hashable) restricts the pool; a row that is itself in the pool excludes itself. Ties are
    broken by cell order (stable argsort), as the protocol requires."""
    Z, pcs = np.asarray(Z, dtype=np.float32), np.asarray(pcs, dtype=np.float64)
    out = np.empty((len(rows), Z.shape[1]), dtype=np.float32)
    sides = np.zeros(len(Z), dtype=int) if side is None else np.asarray(side)
    for i, r in enumerate(rows):
        candidates = pool[sides[pool] == sides[r]] if side is not None else pool
        candidates = candidates[candidates != r]
        if len(candidates) < k:
            raise ValueError(f"fewer than {k} pool cells on the side of cell {r}")
        distance = np.linalg.norm(pcs[candidates] - pcs[r], axis=1)
        nearest = candidates[np.argsort(distance, kind="stable")[:k]]
        out[i] = Z[nearest].mean(axis=0)
    return out


def bh(p: np.ndarray, q: float = Q) -> np.ndarray:
    """Benjamini-Hochberg mask at level q."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    thresholds = q * (np.arange(1, len(p) + 1)) / len(p)
    passed = p[order] <= thresholds
    mask = np.zeros(len(p), dtype=bool)
    if passed.any():
        mask[order[:np.flatnonzero(passed)[-1] + 1]] = True
    return mask


def de_genes(signature_cells: np.ndarray, signature_control: np.ndarray, q: float = Q,
             min_delta: float = MIN_DELTA) -> np.ndarray:
    """Genes with BH q < `q` (two-sided Mann-Whitney U) and |mean difference| >= `min_delta`, in signature units."""
    a, b = np.asarray(signature_cells, dtype=np.float64), np.asarray(signature_control, dtype=np.float64)
    delta = a.mean(axis=0) - b.mean(axis=0)
    constant = (a.max(axis=0) == a.min(axis=0)) & (b.max(axis=0) == b.min(axis=0))
    p = np.ones(a.shape[1])
    usable = ~constant
    if usable.any():
        p[usable] = stats.mannwhitneyu(a[:, usable], b[:, usable], alternative="two-sided", axis=0).pvalue
    return np.flatnonzero(bh(p, q) & (np.abs(delta) >= min_delta))


def em_mixture(scores: np.ndarray, nt_mean: float, nt_sd: float, tol: float = EM_TOL, steps: int = EM_MAX) -> dict:
    """Two Gaussians with the NT component fixed; returns the fitted KO component, its weight and the posteriors.

    The KO component starts at the median and SD of the scores with weight 0.5, its SD is floored at `KO_SD_FLOOR` x the
    NT SD, and it is required to sit above the NT component (the direction is built so)."""
    x = np.asarray(scores, dtype=np.float64)
    floor = KO_SD_FLOOR * nt_sd
    mean = float(np.median(x))
    sd = max(float(x.std(ddof=1)) if len(x) > 1 else floor, floor)
    weight, previous = 0.5, -np.inf
    converged, iterations = False, 0
    for iterations in range(1, steps + 1):
        a = (1 - weight) * stats.norm.pdf(x, nt_mean, nt_sd)
        b = weight * stats.norm.pdf(x, mean, sd)
        total = a + b
        total[total <= 0] = np.finfo(float).tiny
        posterior = b / total
        likelihood = float(np.log(total).sum())
        weight = float(posterior.mean())
        if posterior.sum() > 0:
            mean = float((posterior * x).sum() / posterior.sum())
            sd = max(float(np.sqrt((posterior * (x - mean) ** 2).sum() / posterior.sum())), floor)
        if abs(likelihood - previous) < tol:
            converged = True
            break
        previous = likelihood
    a = (1 - weight) * stats.norm.pdf(x, nt_mean, nt_sd)
    b = weight * stats.norm.pdf(x, mean, sd)
    total = a + b
    total[total <= 0] = np.finfo(float).tiny
    return dict(weight=weight, mean=mean, sd=sd, posterior=b / total, converged=converged, steps=iterations)


def classify(signature: np.ndarray, signature_control: np.ndarray, max_iterations: int = MAX_ITERATIONS) -> Result:
    """The iterative procedure of A1.2 on one target's cells against the calibration-NT signatures."""
    signature = np.asarray(signature, dtype=np.float64)
    signature_control = np.asarray(signature_control, dtype=np.float64)
    tested = np.ones(len(signature), dtype=bool)
    seen, flags, genes = [], [], np.array([], dtype=int)
    scores = np.zeros(len(signature))
    fit = dict(weight=np.nan, mean=np.nan, sd=np.nan)
    nt_mean = nt_sd = np.nan
    status = "exhausted"
    for iteration in range(1, max_iterations + 1):
        genes = de_genes(signature[tested], signature_control)
        if len(genes) < MIN_GENES:
            if iteration == 1:
                return Result(np.zeros(len(signature), dtype=bool), scores, iteration, genes, np.nan, np.nan, np.nan,
                              np.nan, np.nan, np.nan, "no classifier", flags + [f"{len(genes)} DE genes at iteration 1"])
            flags.append(f"iteration {iteration}: only {len(genes)} DE genes; labels of the previous iteration kept")
            status = "classified"
            break
        direction = signature[tested][:, genes].mean(axis=0) - signature_control[:, genes].mean(axis=0)
        norm = float(direction @ direction)
        if norm <= 0:
            flags.append(f"iteration {iteration}: zero direction")
            status = "degenerate"
            break
        scores = signature[:, genes] @ direction / norm
        control_scores = signature_control[:, genes] @ direction / norm
        nt_mean, nt_sd = float(control_scores.mean()), float(control_scores.std(ddof=1))
        if nt_sd <= 0:
            flags.append(f"iteration {iteration}: zero NT spread")
            status = "degenerate"
            break
        fit = em_mixture(scores, nt_mean, nt_sd)
        if not fit["converged"]:
            flags.append(f"iteration {iteration}: EM did not converge in {fit['steps']} steps")
        # a Python bool: `~degenerate` would be the integer -1 and turn the labels into a 0/1 integer array, which the
        # next iteration's `signature[tested]` would read as row indices (the bug found 2026-10-23, decision 039)
        degenerate = bool(fit["weight"] < MIN_WEIGHT or fit["mean"] < nt_mean + MIN_SEPARATION * nt_sd)
        labels = (fit["posterior"] > POSTERIOR) & (not degenerate)
        if degenerate:
            flags.append(f"iteration {iteration}: degenerate mixture (weight {fit['weight']:.3f})")
            status = "degenerate"
            tested = labels
            break
        if not labels.any():
            flags.append(f"iteration {iteration}: no KO-like cells")
            status = "degenerate"
            tested = labels
            break
        key = labels.tobytes()
        if key in seen:
            status = "classified" if key == seen[-1] else "oscillation"
            if status == "oscillation":
                flags.append(f"iteration {iteration}: labels repeat an earlier set")
            tested = labels
            break
        seen.append(key)
        tested = labels
        status = "classified"
    separation = (fit["mean"] - nt_mean) / nt_sd if np.isfinite(fit["mean"]) and nt_sd else np.nan
    return Result(tested, scores, iteration, genes, float(fit["weight"]), float(fit["mean"]), float(fit["sd"]),
                  float(nt_mean), float(nt_sd), float(separation), status, flags)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson interval for a KO-like fraction (descriptive; it conditions on the fitted labels)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(centre - half), float(centre + half))


# ---------------------------------------------------------------------------------------------- cross-fitting (A1.3)
@dataclass
class Fit:
    labels: np.ndarray                    # bool per fitted cell: KO-like
    status: str
    flags: list
    model: dict | None                    # the model of the iteration whose labels are kept; None when nobody is KO-like


def classify_fit(signature: np.ndarray, signature_control: np.ndarray, max_iterations: int = MAX_ITERATIONS) -> Fit:
    """The procedure of `classify`, returning in addition the fitted model (DE genes, direction, NT and KO components) of
    the iteration whose labels are kept, so that held-out cells can be scored by `score_new` (cross-fitting, A1.3).

    Both functions were corrected on 2026-10-23 (decision 039): their KO-like labels had become a 0/1 integer array, which
    the next iteration used as row indices. The rules are the same; the differences are bookkeeping: when
    an iteration stops on too few DE genes, the model of the previous iteration is returned with its labels; and running
    out of iterations is reported as "exhausted" and flagged, as A1.2 requires (`classify` reports it as "classified" — no
    finished run reached that case: every calibration draw stopped by degeneracy at iterations 2-4)."""
    signature = np.asarray(signature, dtype=np.float64)
    control = np.asarray(signature_control, dtype=np.float64)
    tested = np.ones(len(signature), dtype=bool)
    seen, flags, kept, status = [], [], None, "exhausted"
    for iteration in range(1, max_iterations + 1):
        genes = de_genes(signature[tested], control)
        if len(genes) < MIN_GENES:
            if iteration == 1:
                return Fit(np.zeros(len(signature), dtype=bool), "no classifier",
                           [f"{len(genes)} DE genes at iteration 1"], None)
            flags.append(f"iteration {iteration}: only {len(genes)} DE genes; labels of the previous iteration kept")
            status = "classified"
            break
        direction = signature[tested][:, genes].mean(axis=0) - control[:, genes].mean(axis=0)
        norm = float(direction @ direction)
        if norm <= 0:
            flags.append(f"iteration {iteration}: zero direction")
            status, kept, tested = "degenerate", None, np.zeros(len(signature), dtype=bool)
            break
        scores = signature[:, genes] @ direction / norm
        control_scores = control[:, genes] @ direction / norm
        nt_mean, nt_sd = float(control_scores.mean()), float(control_scores.std(ddof=1))
        if nt_sd <= 0:
            flags.append(f"iteration {iteration}: zero NT spread")
            status, kept, tested = "degenerate", None, np.zeros(len(signature), dtype=bool)
            break
        fit = em_mixture(scores, nt_mean, nt_sd)
        if not fit["converged"]:
            flags.append(f"iteration {iteration}: EM did not converge in {fit['steps']} steps")
        # a Python bool: `~degenerate` would be the integer -1 and turn the labels into a 0/1 integer array, which the
        # next iteration's `signature[tested]` would read as row indices (the bug found 2026-10-23, decision 039)
        degenerate = bool(fit["weight"] < MIN_WEIGHT or fit["mean"] < nt_mean + MIN_SEPARATION * nt_sd)
        labels = (fit["posterior"] > POSTERIOR) & (not degenerate)
        if degenerate or not labels.any():
            flags.append(f"iteration {iteration}: " + ("degenerate mixture" if degenerate else "no KO-like cells")
                         + f" (weight {fit['weight']:.3f})")
            status, kept, tested = "degenerate", None, np.zeros(len(signature), dtype=bool)
            break
        model = dict(genes=genes, direction=direction, norm=norm, nt_mean=nt_mean, nt_sd=nt_sd, weight=fit["weight"],
                     ko_mean=fit["mean"], ko_sd=fit["sd"], iteration=iteration,
                     separation=(fit["mean"] - nt_mean) / nt_sd)
        key = labels.tobytes()
        if key in seen:
            status = "classified" if key == seen[-1] else "oscillation"
            if status == "oscillation":
                flags.append(f"iteration {iteration}: labels repeat an earlier set")
            kept, tested = model, labels
            break
        seen.append(key)
        kept, tested, status = model, labels, "classified"
    else:                                  # the loop ran out without a stopping rule firing (A1.2: flagged, last kept)
        status = "exhausted"
        flags.append(f"{max_iterations} iterations exhausted; labels of the last iteration kept")
    return Fit(tested if kept is not None else np.zeros(len(signature), dtype=bool), status, flags, kept)


def score_new(signature_new: np.ndarray, model: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Scores and KO-like labels of held-out cells under a fitted model (projection on its direction over its genes, then
    the posterior of its fixed two-component mixture). No model → no KO-like cells."""
    x = np.asarray(signature_new, dtype=np.float64)
    if model is None:
        return np.full(len(x), np.nan), np.zeros(len(x), dtype=bool)
    scores = x[:, model["genes"]] @ model["direction"] / model["norm"]
    a = (1 - model["weight"]) * stats.norm.pdf(scores, model["nt_mean"], model["nt_sd"])
    b = model["weight"] * stats.norm.pdf(scores, model["ko_mean"], model["ko_sd"])
    total = a + b
    total[total <= 0] = np.finfo(float).tiny
    return scores, (b / total) > POSTERIOR
