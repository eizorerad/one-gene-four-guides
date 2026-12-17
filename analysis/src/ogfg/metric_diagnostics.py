"""Two diagnostics of the project's metric (protocol `docs/protocol/metric-diagnostics-v1.md`).

A1, the norm gate (after CBIO7215 D18a): a guide's cross-fitted squared response length against the null of a unit of
the same cell count. A2, the shared reference (after CBIO7215 D8): placebo units at the frozen budget, and the model's
simulated vectors with the calibration mean placed on both sides (frozen) or not (two alternative placements).
Closed forms only; the frozen modules are imported, never changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common_direction import compare_responses


def loc2_ustat(X: np.ndarray, k: np.ndarray, e: np.ndarray) -> float:
    """Average over all splits of the n cells into two halves of (mean(a) - k)·(mean(b) - e), in closed form.

    Equals [|sum x|^2 - sum |x|^2] / (n (n - 1)) - mean(x)·(k + e) + k·e; unbiased for (mu - k)·(mu - e)."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n < 2:
        raise ValueError("At least two cells are required.")
    total = X.sum(axis=0)
    u = (total @ total - np.einsum("ij,ij->", X, X)) / (n * (n - 1))
    return float(u - (total / n) @ (np.asarray(k) + np.asarray(e)) + np.asarray(k) @ np.asarray(e))


def trace_sigma2(Z: np.ndarray) -> float:
    """tr(S^2) of the sample covariance (ddof = 1) of the rows of Z, through the smaller Gram matrix."""
    Z = np.asarray(Z, dtype=np.float64)
    centred = Z - Z.mean(axis=0)
    n = len(centred)
    gram = centred.T @ centred if centred.shape[1] <= n else centred @ centred.T
    return float(np.einsum("ij,ij->", gram, gram) / (n - 1) ** 2)


def loc2_null_sd(tr_s2: float, n: int, n_k: int, n_e: int) -> float:
    """Exact SD of loc2_ustat for n fresh null cells against independent pool means of n_k and n_e cells."""
    return float(np.sqrt(tr_s2 * (2 / (n * (n - 1)) + (1 / n_k + 1 / n_e) / n + 1 / (n_k * n_e))))


def inner_null_sd(tr_s2: float, m_a: int, m_b: int, n_k: int, n_e: int) -> float:
    """Exact SD of (mean of m_a cells - k)·(mean of m_b other cells - e) under the null (mean 0)."""
    return float(np.sqrt(tr_s2 * (1 / m_a + 1 / n_k) * (1 / m_b + 1 / n_e)))


def placebo_rounds(pool_size: int, sizes, per_size: int, rng: np.random.Generator) -> list[tuple[int, np.ndarray, int]]:
    """Placebo units as groups of pool rows, `per_size` of every size: (size index, rows, round).

    Each round permutes the pool and cuts disjoint groups of the sizes in turn while rows remain and a size still needs
    groups (the rounds of CBIO7215 D18c). Units of one round share no row."""
    sizes = [int(s) for s in sizes]
    if per_size < 1 or not sizes or min(sizes) < 2 or max(sizes) > pool_size:
        raise ValueError("Every size must lie between 2 and the pool size, with at least one unit per size.")
    need = [per_size] * len(sizes)
    units, round_number = [], 0
    while any(need):
        order, position, cut = rng.permutation(pool_size), 0, True
        while cut:
            cut = False
            for index, size in enumerate(sizes):
                if need[index] and position + size <= pool_size:
                    units.append((index, np.sort(order[position:position + size]), round_number))
                    position, need[index], cut = position + size, need[index] - 1, True
        round_number += 1
    return units


def gate_guides(d: dict, zcal: np.ndarray, min_z: float, per_size: int, rng: np.random.Generator,
                n_k: int, n_e: int) -> pd.DataFrame:
    """One row per guide of a target dictionary `d` (the frozen per-target dict) with calibration features `zcal`."""
    tr_s2 = trace_sigma2(zcal)
    sizes = [len(g) for g in d["groups"]]
    placebo = {i: [] for i in range(len(sizes))}
    for index, rows, _ in placebo_rounds(len(zcal), sizes, per_size, rng):
        placebo[index].append(loc2_ustat(zcal[rows], d["build"], d["eval"]))
    tr_ctrl = float(np.trace(np.atleast_2d(np.cov(zcal, rowvar=False))))
    # exact finite-pool expectation of the round-based placebo (Amendment 1.3(b))
    c = zcal.mean(axis=0)
    expected_placebo = float((c - d["build"]) @ (c - d["eval"]) - tr_ctrl / len(zcal))
    out = []
    for i, g in enumerate(d["groups"]):
        n = len(g)
        loc2 = loc2_ustat(g, d["build"], d["eval"])
        sd0 = loc2_null_sd(tr_s2, n, n_k, n_e)
        values = np.asarray(placebo[i])
        p_mean, p_sd = float(values.mean()), float(values.std(ddof=1))
        p_se = p_sd / np.sqrt(len(values))
        z_emp = (loc2 - max(p_mean, 0.0)) / (p_sd / np.sqrt(max(1 - n / len(zcal), 0.05)))
        noise_ratio = float(np.trace(np.atleast_2d(np.cov(g, rowvar=False))) / tr_ctrl)
        out.append(dict(guide=f"g{i + 1}", Guide=d["ids"][i], cells=n, loc2=loc2, length=np.sqrt(max(loc2, 0.0)),
                        sd0=sd0, z=loc2 / sd0, placebo_mean=p_mean, placebo_sd=p_sd, placebo_se=p_se,
                        placebo_expected_mean=expected_placebo,
                        placebo_mean_check_z=(p_mean - expected_placebo) / p_se,
                        placebo_sd_ratio=p_sd / sd0, z_emp=z_emp, noise_ratio=noise_ratio, tr_sigma2=tr_s2,
                        features=zcal.shape[1], passes=bool(loc2 / sd0 >= min_z), passes_emp=bool(z_emp >= min_z)))
    return pd.DataFrame(out)


def validate_null(zcal: np.ndarray, sizes, draws: int, rng: np.random.Generator, n_k: int, n_e: int) -> pd.DataFrame:
    """Amendment 1.3(a): loc2 of pseudo-units and pseudo-references drawn independently with replacement from the
    calibration cells (F-hat), standardised by the formula with F-hat's own covariance (ddof 0). One row per draw."""
    zcal = np.asarray(zcal, dtype=np.float64)
    m = len(zcal)
    tr_pop = trace_sigma2(zcal) * ((m - 1) / m) ** 2
    rows = []
    for n in sizes:
        sd = loc2_null_sd(tr_pop, int(n), n_k, n_e)
        for draw in range(draws):
            unit = zcal[rng.integers(0, m, size=int(n))]
            k = zcal[rng.integers(0, m, size=n_k)].mean(axis=0)
            e = zcal[rng.integers(0, m, size=n_e)].mean(axis=0)
            centre = zcal.mean(axis=0)
            rows.append(dict(size=int(n), draw=draw, z=loc2_ustat(unit - centre, k - centre, e - centre) / sd))
    return pd.DataFrame(rows)


def validation_verdict(frame: pd.DataFrame, k: float, variance_ratio_floor: float, sd_ratio_floor: float) -> dict:
    """Pass/fail of the unconditional check in Monte Carlo SE units (Amendment 2): |mean z| <= k SE; the pooled
    variance ratio within 1 +- max(floor, k SE); every size's SD ratio within 1 +- max(floor, k SE)."""
    z = frame.z.to_numpy()
    n = len(z)
    se_mean = z.std(ddof=1) / np.sqrt(n)
    variance = float(np.mean((z - z.mean()) ** 2))
    se_variance = float(np.sqrt(max(np.mean((z - z.mean()) ** 4) - variance ** 2, 0) / n))
    sizes = []
    for size, part in frame.groupby("size"):
        x = part.z.to_numpy()
        v = float(np.mean((x - x.mean()) ** 2))
        se_v = float(np.sqrt(max(np.mean((x - x.mean()) ** 4) - v ** 2, 0) / len(x)))
        sd, se_sd = np.sqrt(v), se_v / (2 * np.sqrt(v))
        sizes.append((size, sd, abs(sd - 1) <= max(sd_ratio_floor, k * se_sd)))
    ok = bool(abs(z.mean()) <= k * se_mean and abs(variance - 1) <= max(variance_ratio_floor, k * se_variance)
              and all(s[2] for s in sizes))
    return dict(draws=n, sizes=len(sizes), mean_z=float(z.mean()), se_mean_z=float(se_mean),
                pooled_variance_ratio=variance, se_pooled_variance=se_variance,
                size_sd_ratio_min=float(min(s[1] for s in sizes)), size_sd_ratio_max=float(max(s[1] for s in sizes)),
                sizes_failing=int(sum(not s[2] for s in sizes)), passed=ok)


def stratified_pool_cov(zcal: np.ndarray, calibration_guides: np.ndarray, pool_guides: np.ndarray) -> np.ndarray:
    """Covariance of a stratified pool mean, V = sum_g n_g S_g / N^2 (Amendment 1.11): S_g the within-control-guide
    covariance of the calibration cells (ddof 1), n_g the pool's number of cells of guide g, N the pool size."""
    zcal = np.asarray(zcal, dtype=np.float64)
    calibration_guides, pool_guides = np.asarray(calibration_guides), np.asarray(pool_guides)
    total = len(pool_guides)
    V = np.zeros((zcal.shape[1], zcal.shape[1]))
    for guide in np.unique(pool_guides):
        n_g = int((pool_guides == guide).sum())
        S_g = np.atleast_2d(np.cov(zcal[calibration_guides == guide], rowvar=False))
        V += n_g * S_g
    return V / total ** 2


def matrix_root(V: np.ndarray) -> np.ndarray:
    """Symmetric square root of a covariance matrix (eigenvalues below 0 set to 0)."""
    values, vectors = np.linalg.eigh((V + V.T) / 2)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


def budget_placebo(zcal: np.ndarray, k: np.ndarray, e: np.ndarray, m_a: int, m_b: int, design: str, rounds: int,
                   rng: np.random.Generator, n_k: int, n_e: int) -> pd.DataFrame:
    """Placebo units at a fixed budget (protocol §4.2): T = a·b, its z against the exact null SD, and 1 - cos.

    design: "observed" (a = mean - k, b = mean - e), "shared" (both minus k), "model_zero" (cells resampled with
    replacement from the centred calibration cells and placed at the calibration mean, as the zero scenario)."""
    tr_s2 = trace_sigma2(zcal)
    sd = inner_null_sd(tr_s2, m_a, m_b, n_k, n_e)
    centre = zcal.mean(axis=0)
    rows = []
    if design == "model_zero":
        units = [(0, rng.integers(0, len(zcal), size=m_a + m_b), r) for r in range(rounds * (len(zcal) // (m_a + m_b)))]
    else:
        units = placebo_rounds(len(zcal), [m_a + m_b], rounds * (len(zcal) // (m_a + m_b)), rng)
    for _, idx, r in units:
        idx = rng.permutation(idx)          # rounds return sorted rows; the two parts must be a random split
        part_a, part_b = zcal[idx[:m_a]].mean(axis=0), zcal[idx[m_a:]].mean(axis=0)
        if design == "observed":
            a, b = part_a - k, part_b - e
        elif design == "shared":
            a, b = part_a - k, part_b - k
        elif design == "model_zero":
            a, b = part_a - centre + centre - k, part_b - centre + centre - e
        else:
            raise ValueError(design)
        t = float(a @ b)
        rows.append(dict(round=r, T=t, z=t / sd, same=1 - t / (np.linalg.norm(a) * np.linalg.norm(b))))
    return pd.DataFrame(rows).assign(design=design, m_a=m_a, m_b=m_b, null_sd=sd)


def summarise_placebo(frame: pd.DataFrame) -> dict:
    z = frame.z.to_numpy()
    return dict(units=len(z), mean_z=float(z.mean()), se_mean_z=float(z.std(ddof=1) / np.sqrt(len(z))),
                fraction_above_1645=float((z > 1.645).mean()), mean_same=float(frame.same.mean()),
                mean_T=float(frame["T"].mean()))


def calibration_halves(calibration_guides: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask over calibration rows: True = half A. Stratified by control guide (each guide split in two)."""
    calibration_guides = np.asarray(calibration_guides)
    mask = np.zeros(len(calibration_guides), dtype=bool)
    for guide in np.unique(calibration_guides):
        rows = np.flatnonzero(calibration_guides == guide)
        mask[rng.permutation(rows)[: len(rows) // 2]] = True
    return mask


def simulate_split_placed(d, model, assessment, weights, cfg, placement: str, cal_a=None, cal_b=None,
                          roots=None, split=None, seed_tag=9104):
    """`common_direction.simulate_split` with a choice of where the simulated vectors are placed.

    frozen: noise + means + cal - build / noise + means + cal - eval (identical to the frozen function);
    matched_reference: noise + means - eta_k / noise + means - eta_e, eta independent centred Gaussian pool-mean
    errors with covariances roots[0]^2 and roots[1]^2, drawn once per (split, simulation) (Amendment 1.11, primary);
    split_calibration: cal_a on the construction side, cal_b on the reference side (CBIO7215 D8's fix);
    no_offset: noise + means on both sides."""
    rows = []
    for simulation in range(cfg.simulations):
        if placement == "matched_reference":
            eta_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, seed_tag, d["target_index"], split, simulation]))
            eta_k = roots[0] @ eta_rng.standard_normal(roots[0].shape[0])
            eta_e = roots[1] @ eta_rng.standard_normal(roots[1].shape[0])
        noise_a, noise_b = [], []
        for i, residual in enumerate(model["residuals"]):
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 5003, d["target_index"], simulation, i]))
            artificial = residual[rng.integers(0, len(residual), size=len(assessment[i]))]
            wa, wb = weights[i][0]
            noise_a.append(wa @ artificial)
            noise_b.append(wb @ artificial)
        noise_a, noise_b = np.stack(noise_a, axis=1), np.stack(noise_b, axis=1)
        for scenario, means in model["means"].items():
            if placement == "frozen":
                a = noise_a + means[None] + d["cal"] - d["build"]
                b = noise_b + means[None] + d["cal"] - d["eval"]
            elif placement == "matched_reference":
                a = noise_a + means[None] - eta_k
                b = noise_b + means[None] - eta_e
            elif placement == "split_calibration":
                a = noise_a + means[None] + cal_a - d["build"]
                b = noise_b + means[None] + cal_b - d["eval"]
            elif placement == "no_offset":
                a = noise_a + means[None]
                b = noise_b + means[None]
            else:
                raise ValueError(placement)
            estimates = compare_responses(a, b)
            assert np.isfinite(estimates.to_numpy()).all(), "Undefined artificial statistic."
            rows.append({"scenario": scenario, "simulation": simulation, **estimates.mean().to_dict()})
    return pd.DataFrame(rows)


def available_arms(distance: np.ndarray, available) -> dict:
    """`same`, `other`, E over the available guides from a (repeats x 4 x 4) array of 1 - cos (build x reference).

    `same` is the mean over available guides, `other` over ordered pairs of distinct available guides (NaN below two)."""
    keep = np.flatnonzero(np.asarray(available, dtype=bool))
    if keep.size == 0:
        return dict(same=np.nan, other=np.nan, E=np.nan, guides=0)
    sub = distance[:, keep][:, :, keep]
    same = float(np.mean([np.diagonal(r).mean() for r in sub]))
    if keep.size < 2:
        return dict(same=same, other=np.nan, E=np.nan, guides=int(keep.size))
    off = ~np.eye(keep.size, dtype=bool)
    other = float(np.mean([r[off].mean() for r in sub]))
    return dict(same=same, other=other, E=other - same, guides=int(keep.size))
