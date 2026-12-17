"""Composition-matched controls for the Mixscape series (protocol amendment 2, decision 040): a post hoc sensitivity.

Each guide's contrast uses NT means re-weighted to its own stratum composition (lane x replicate): build and reference
contrasts are z̄_sample − Σ_s p_gs z̄_pool,s with weights fixed per guide over all its retained cells. The repeat draws
are those of `mx_measure.part1_measure_numbered` (seeds keyed to guide numbers), and the closed form replaces the pooled
control variances by V_g = Σ_s p_gs² tr(Σ̂_s) / n_s. With a single stratum both functions equal the frozen ones exactly
(tests). Also: largest-remainder allocation and the calibration-NT resampling benchmark of A2.2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .external import predicted_same
from .mx_measure import draw_order

SEED = 20260908


def strata(meta: pd.DataFrame) -> np.ndarray:
    """Per cell, its lane x replicate stratum label."""
    return (meta.lane.astype(str) + "|" + meta.replicate.astype(str)).to_numpy()


def weights(cell_strata: np.ndarray, levels) -> np.ndarray:
    """Shares p_s of the given cells over `levels` (sum 1)."""
    cell_strata = np.asarray(cell_strata)
    counts = np.array([(cell_strata == s).sum() for s in levels], dtype=np.float64)
    if counts.sum() == 0:
        raise ValueError("no cells")
    return counts / counts.sum()


def matched_control(z: np.ndarray, pool: np.ndarray, pool_strata: np.ndarray, p: np.ndarray, levels,
                    min_cells: int = 2) -> dict:
    """Σ_s p_s mean(z[pool ∩ s]), its variance V = Σ_s p_s² tr(Σ̂_s) / n_s (ddof 1, summed over features), the effective
    size n_eff = 1 / Σ_s p_s² / n_s, and whether every positively weighted stratum has >= `min_cells` pool cells."""
    pool_strata = np.asarray(pool_strata)
    mean = np.zeros(z.shape[1], dtype=np.float64)
    variance, inverse, supported = 0.0, 0.0, True
    for s, w in zip(levels, p):
        if w <= 0:
            continue
        rows = pool[pool_strata == s]
        if len(rows) < min_cells:
            supported = False
            continue
        block = np.asarray(z[rows], dtype=np.float64)
        mean += w * block.mean(axis=0)
        variance += w * w * block.var(axis=0, ddof=1).sum() / len(rows)
        inverse += w * w / len(rows)
    return dict(mean=mean, variance=float(variance), n_eff=float(1 / inverse) if inverse > 0 else np.nan, supported=supported)


def part1_measure_matched(groups, build_controls, eval_controls, gene_number: int, guide_numbers, n_main: int, n_ref: int,
                          repeats: int = 100, seed: int = SEED) -> dict:
    """`mx_measure.part1_measure_numbered` with one control vector per guide (rows of `build_controls` /
    `eval_controls`, in the order of `groups`); the same permutations, the same reference / build split."""
    G = len(groups)
    guide_numbers = list(guide_numbers)
    if G < 2 or len(guide_numbers) != G or len(set(guide_numbers)) != G:
        raise ValueError("need at least two guides, each with its own number")
    for g in groups:
        if len(g) < n_main + n_ref:
            raise ValueError("a guide has fewer cells than the budget")
    build_controls, eval_controls = np.asarray(build_controls, np.float64), np.asarray(eval_controls, np.float64)
    off = ~np.eye(G, dtype=bool)
    same_r, other_r, diag = [], [], []
    for repeat in range(repeats):
        builds, refs = [], []
        for i, (g, number) in enumerate(zip(groups, guide_numbers)):
            order = draw_order(len(g), gene_number, repeat, number, seed)
            refs.append(g[order[:n_ref]].mean(axis=0) - eval_controls[i])
            builds.append(g[order[n_ref:][:n_main]].mean(axis=0) - build_controls[i])
        a, b = np.vstack(builds), np.vstack(refs)
        norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
        distance = 1 - np.clip(np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0), -1, 1)
        same_r.append(np.diagonal(distance).mean())
        other_r.append(distance[off].mean())
        diag.append(np.diagonal(distance).copy())
    same, other = float(np.mean(same_r)), float(np.mean(other_r))
    return dict(same=same, other=other, E=other - same, same_guides=np.vstack(diag).mean(axis=0),
                same_repeats=np.array(same_r), other_repeats=np.array(other_r))


def closed_form_matched(groups, build_controls, var_construction, var_evaluation, calibration_trace: float | None = None,
                        n_main: int = 30, n_ref: int = 30) -> pd.DataFrame:
    """`external.closed_form` with a control vector and control variances per guide (V_C,g, V_E,g)."""
    rows = []
    for i, cells in enumerate(groups):
        cells = np.asarray(cells, dtype=np.float64)
        observed = cells.mean(axis=0) - np.asarray(build_controls[i], dtype=np.float64)
        trace = cells.var(axis=0, ddof=1).sum()
        noise_all = trace / len(cells) + var_construction[i]
        signal2 = max(float((observed ** 2).sum()) - noise_all, 0.0)
        noise_build = trace / n_main + var_construction[i]
        noise_ref = trace / n_ref + var_evaluation[i]
        rows.append(dict(guide_index=i, cells=len(cells), raw_norm=float(np.linalg.norm(observed)),
                         signal=float(np.sqrt(signal2)), noise_N120=float(np.sqrt(noise_build)),
                         noise_ref60=float(np.sqrt(noise_ref)), guide_trace=float(trace),
                         variance_inflation=float(trace / calibration_trace) if calibration_trace else np.nan,
                         same_predicted=float(predicted_same(signal2, noise_build, noise_ref))))
    return pd.DataFrame(rows)


def largest_remainder(total: int, shares, order=None) -> np.ndarray:
    """Integer counts summing to `total` in proportion to `shares`; remainders broken by `order` (default: index)."""
    shares = np.asarray(shares, dtype=np.float64)
    quota = total * shares / shares.sum()
    take = np.floor(quota + 1e-12).astype(int)
    rank = list(range(len(shares))) if order is None else list(order)
    left = total - int(take.sum())
    for i in sorted(range(len(shares)), key=lambda i: (-(quota[i] - take[i]), rank[i]))[:left]:
        take[i] += 1
    return take


def fake_unit(calibration: np.ndarray, cal_strata: np.ndarray, levels, shares_by_guide, guide_numbers, gene_number: int,
              allocation: int, size: int = 60, seed: int = SEED, tag: int = 9600) -> list[np.ndarray]:
    """A2.2: disjoint fake guides of `size` calibration cells each, allocated over strata by largest remainder of the
    real guides' shares, drawn in guide order without replacement by SeedSequence([seed, tag, gene_number, allocation,
    guide_number, stratum_index])."""
    used = np.zeros(len(calibration), dtype=bool)
    cal_strata = np.asarray(cal_strata)
    out = []
    for p, number in zip(shares_by_guide, guide_numbers):
        counts = largest_remainder(size, p)
        rows = []
        for k, (s, c) in enumerate(zip(levels, counts)):
            if c == 0:
                continue
            free = np.flatnonzero((cal_strata == s) & ~used)
            if len(free) < c:
                raise ValueError(f"stratum {s}: {len(free)} free calibration cells for {c}")
            rng = np.random.default_rng(np.random.SeedSequence([seed, tag, gene_number, allocation, number, k]))
            pick = np.sort(rng.choice(free, size=c, replace=False))
            used[pick] = True
            rows.append(calibration[pick])
        out.append(np.sort(np.concatenate(rows)))
    return out


def benchmark_measure(groups, controls_pooled, controls_matched, gene_number: int, guide_numbers, allocation: int,
                      n_main: int = 30, n_ref: int = 30, repeats: int = 100, seed: int = SEED, tag: int = 9601) -> dict:
    """E of one fake unit under pooled and matched controls, paired on identical cells and permutations
    SeedSequence([seed, tag, gene_number, allocation, repeat, guide_number])."""
    out = {}
    for name, (build_c, eval_c) in (("pooled", controls_pooled), ("matched", controls_matched)):
        G = len(groups)
        off = ~np.eye(G, dtype=bool)
        same_r, other_r = [], []
        for repeat in range(repeats):
            builds, refs = [], []
            for i, (g, number) in enumerate(zip(groups, guide_numbers)):
                order = np.random.default_rng(np.random.SeedSequence([seed, tag, gene_number, allocation, repeat,
                                                                      number])).permutation(len(g))
                refs.append(g[order[:n_ref]].mean(axis=0) - eval_c[i])
                builds.append(g[order[n_ref:][:n_main]].mean(axis=0) - build_c[i])
            a, b = np.vstack(builds), np.vstack(refs)
            norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
            distance = 1 - np.clip(np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0), -1, 1)
            same_r.append(np.diagonal(distance).mean())
            other_r.append(distance[off].mean())
        out[name] = dict(same=float(np.mean(same_r)), other=float(np.mean(other_r)),
                         E=float(np.mean(other_r) - np.mean(same_r)))
    return out


def fake_unit_bootstrap(calibration: np.ndarray, cal_strata: np.ndarray, levels, shares_by_guide, sizes, guide_numbers,
                        gene_number: int, allocation: int, seed: int = SEED, tag: int = 9602) -> list[np.ndarray]:
    """Diagnostic for A2.2 (consultation 025): fake guides of the given sizes drawn **with replacement** within strata
    (largest remainder of size · p_gs), by SeedSequence([seed, tag, gene_number, allocation, guide_number, stratum_index]).
    Without depletion, so it separates the finite-stratum effect from the small exhaustively split cohort."""
    cal_strata = np.asarray(cal_strata)
    out = []
    for p, size, number in zip(shares_by_guide, sizes, guide_numbers):
        counts = largest_remainder(int(size), p)
        rows = []
        for k, (s, c) in enumerate(zip(levels, counts)):
            if c == 0:
                continue
            pool = calibration[cal_strata == s]
            rng = np.random.default_rng(np.random.SeedSequence([seed, tag, gene_number, allocation, number, k]))
            rows.append(rng.choice(pool, size=c, replace=True))
        out.append(np.concatenate(rows))
    return out
