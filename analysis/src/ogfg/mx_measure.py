"""The frozen criterion at any budget with seeds keyed to the authors' guide numbers (protocol mixscape-series-v1 §3.4).

`external.part1_measure` seeds each guide by its position among the analysed guides; when a thin guide is gated out,
the positions of the others would shift and their cells would move. Here each guide carries its own number (k - 1 of
`<target>g<k>`), so the gate never changes another guide's draws. With guide numbers 0 .. G - 1 the result equals
`external.part1_measure` exactly (test).
"""
from __future__ import annotations

import numpy as np

SEED = 20260908


def draw_order(n: int, gene_number: int, repeat: int, guide_number: int, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([seed, gene_number, repeat, guide_number])).permutation(n)


def part1_measure_numbered(d: dict, gene_number: int, guide_numbers, n_main: int, n_ref: int, repeats: int = 100,
                           seed: int = SEED) -> dict:
    """`same`, `other`, E (1 - cosine) for G >= 2 guides at a budget of n_ref reference + n_main build cells.

    Per repeat and guide: a permutation by SeedSequence([seed, gene_number, repeat, guide_number]); the first n_ref
    cells give the reference mean minus the evaluation-control mean, the next n_main the build mean minus the
    construction-control mean. Returns also the per-guide `same`, the G x G mean distance matrix, the mean build and
    reference norms, and the per-repeat values."""
    groups = d["groups"]
    guide_numbers = list(guide_numbers)
    G = len(groups)
    if G < 2 or len(guide_numbers) != G or len(set(guide_numbers)) != G:
        raise ValueError("need at least two guides, each with its own number")
    for g in groups:
        if len(g) < n_main + n_ref:
            raise ValueError("a guide has fewer cells than the budget")
    off = ~np.eye(G, dtype=bool)
    same_r, other_r, diag, mats, bnorm, rnorm = [], [], [], [], [], []
    for repeat in range(repeats):
        builds, refs = [], []
        for g, number in zip(groups, guide_numbers):
            order = draw_order(len(g), gene_number, repeat, number, seed)
            refs.append(g[order[:n_ref]].mean(axis=0) - d["eval"])
            builds.append(g[order[n_ref:][:n_main]].mean(axis=0) - d["build"])
        a, b = np.vstack(builds), np.vstack(refs)
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        norm = na[:, None] * nb[None, :]
        distance = 1 - np.clip(np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0), -1, 1)
        same_r.append(np.diagonal(distance).mean())
        other_r.append(distance[off].mean())
        diag.append(np.diagonal(distance).copy())
        mats.append(distance)
        bnorm.append(na); rnorm.append(nb)
    same, other = float(np.mean(same_r)), float(np.mean(other_r))
    return dict(same=same, other=other, E=other - same, same_guides=np.vstack(diag).mean(axis=0),
                distance=np.mean(mats, axis=0), build_norm=np.vstack(bnorm).mean(axis=0),
                reference_norm=np.vstack(rnorm).mean(axis=0), same_repeats=np.array(same_r),
                other_repeats=np.array(other_r), pairs=int(off.sum()))


def guide_number_of(guide: str) -> int:
    """k - 1 of an authors' guide name `<target>g<k>`."""
    stem, _, k = guide.rpartition("g")
    if not stem or not k.isdigit():
        raise ValueError(f"not a <target>g<k> guide name: {guide}")
    return int(k) - 1


def curves_numbered(d: dict, gene_number: int, guide_numbers, grid, n_ref: int, repeats: int = 100,
                    seed: int = SEED) -> list[dict]:
    """Notebook 01's curves over the build size N for one unit: per repeat and guide the same permutation as
    `part1_measure_numbered` (reference = first n_ref cells, builds = nested prefixes of the rest), so the references
    are identical across N. Per N: `same` (build of i vs reference of i), `other` (build of i vs reference of j),
    `pool` (N / (G - 1) build cells from each of the other G - 1 guides vs reference of j; N divisible by G - 1), with
    1 - cosine distances and RMSE over programmes, averaged over guides / ordered pairs / held-out roles, then repeats."""
    groups = d["groups"]
    G = len(groups)
    out = []
    for N in grid:
        if N % (G - 1):
            raise ValueError("every N must be divisible by G - 1")
        acc = {k: [] for k in ("same", "other", "pool", "same_rmse", "other_rmse", "pool_rmse")}
        for repeat in range(repeats):
            refs, builds = [], []
            for g, number in zip(groups, guide_numbers):
                order = draw_order(len(g), gene_number, repeat, number, seed)
                refs.append(g[order[:n_ref]].mean(axis=0) - d["eval"])
                builds.append(g[order[n_ref:]])
            def dist(a, b):
                return 1 - float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
            def rmse(a, b):
                return float(np.sqrt(np.mean((a - b) ** 2)))
            single = [b[:N].mean(axis=0) - d["build"] for b in builds]
            s = [dist(single[i], refs[i]) for i in range(G)]
            o = [dist(single[i], refs[j]) for i in range(G) for j in range(G) if i != j]
            sr = [rmse(single[i], refs[i]) for i in range(G)]
            orr = [rmse(single[i], refs[j]) for i in range(G) for j in range(G) if i != j]
            pool = [np.vstack([builds[i][:N // (G - 1)] for i in range(G) if i != j]).mean(axis=0) - d["build"]
                    for j in range(G)]
            p = [dist(pool[j], refs[j]) for j in range(G)]
            pr = [rmse(pool[j], refs[j]) for j in range(G)]
            for k, v in zip(acc, (s, o, p, sr, orr, pr)):
                acc[k].append(np.mean(v))
        out.append(dict(N=int(N), **{k: float(np.mean(v)) for k, v in acc.items()}))
    return out
