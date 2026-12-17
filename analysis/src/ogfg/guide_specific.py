"""Building blocks of notebook 01.10: repeated depth-matched draws, single-control pseudo-guides, stability of calls.

Everything here reuses the 01.6b procedure (`ogfg.guide_response`): a group of cells against calibration control cells
drawn to the group's depth distribution, gene-wise Wilcoxon rank-sum on CP10k, BH within one comparison. What is new is
(i) repetition (R independent draws per guide) with a stability rule, (ii) pseudo-guides made of cells of ONE intergenic
control guide, which keep the clonal structure that the pooled fake guides of 01.6b average out, and (iii) the
bookkeeping that turns draws into "stably called" genes.

A cell is not an independent replicate; every count in this module is a property of a procedure applied to one capture.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import guide_response as gr

SEED = 20260908
MIN_DETECTION = 0.05
DEPTH_BINS = 10
Q_LOG10 = float(np.log10(0.05))
STABLE_SHARE = 0.5            # a gene is stably called when q < 0.05 in at least this share of the draws
SIGN_SHARE = 0.9              # ... and has the same sign in at least this share of the calling draws


def rng_for(*salt) -> np.random.Generator:
    """One independent stream per (module, guide, draw): SeedSequence([SEED, ...])."""
    return np.random.default_rng(np.random.SeedSequence([SEED, *[int(s) for s in salt]]))


def split_controls(meta: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """The three control parts of notebooks 01-01.9: per control guide a seeded permutation cut in three."""
    pool = pd.Series("perturbation", index=meta.index)
    for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([seed, k]))
        for name, indices in zip(["calibration", "construction", "evaluation"], np.array_split(rng.permutation(group.index), 3)):
            pool.loc[indices] = name
    return pool


@dataclass
class Capture:
    """One capture in memory: raw UMI (cells x genes), CP10k restricted to the tested genes, control parts, depth bins."""
    directory: Path
    meta: pd.DataFrame
    genes: pd.Series
    X: sparse.csr_matrix
    totals: np.ndarray
    pool: pd.Series
    cal: np.ndarray
    con: np.ndarray
    eva: np.ndarray
    detection: np.ndarray
    universe: np.ndarray
    names: np.ndarray
    CP: sparse.csr_matrix            # cells x universe, float32 CP10k
    depth_bin: np.ndarray
    log_depth: np.ndarray

    @classmethod
    def load(cls, directory: Path, targets=(), control_mask=None, keep_raw: bool = True) -> "Capture":
        directory = Path(directory)
        meta = pd.read_csv(directory / "cells.csv")
        if control_mask is not None:
            meta["is_control"] = control_mask(meta)
        genes = pd.read_csv(directory / "genes_all.csv")["gene"]
        indices = np.fromfile(directory / "counts_csc_i.int32.bin", dtype="<i4")
        values = np.fromfile(directory / "counts_csc_x.int32.bin", dtype="<i4")
        indptr = np.fromfile(directory / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)
        X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))   # CSC of genes x cells = CSR of cells x genes
        totals = meta.total_counts.to_numpy()
        assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals)
        pool = split_controls(meta)
        cal, con, eva = (np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation"))
        cp = gr.cp10k(X, totals)
        detection = cp[cal].getnnz(axis=0) / len(cal)
        gene_index = pd.Index(genes)
        universe = np.flatnonzero((detection >= MIN_DETECTION) | gene_index.isin(list(targets)))
        cpu = cp[:, universe].tocsr()
        del cp
        log_depth = np.log10(totals)
        return cls(directory, meta, genes, X if keep_raw else None, totals, pool, cal, con, eva, detection, universe,
                   genes.to_numpy()[universe], cpu, gr.depth_bins(log_depth, cal, DEPTH_BINS), log_depth)

    def cells_of(self, guide_id: str) -> np.ndarray:
        return np.flatnonzero(self.meta.Guide.to_numpy() == guide_id)


def compare(cap: Capture, group_rows: np.ndarray, reference_pool: np.ndarray, rng: np.random.Generator,
            values: sparse.csr_matrix | None = None) -> dict:
    """One draw: the group against a depth-matched sample of `reference_pool` (01.6b), rank-sum on every tested gene."""
    values = cap.CP if values is None else values
    reference = gr.matched_reference(group_rows, reference_pool, cap.depth_bin, rng)
    ref = gr.SortedReference(values, reference, np.arange(values.shape[1]))
    out = gr.rank_sum(values, group_rows, ref)
    out["n_group"], out["n_reference"] = len(group_rows), len(reference)
    return out


def pseudo_rows(cap: Capture, control_guide: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """n cells of ONE control guide, none of them from its calibration third (capped at what is available)."""
    own = np.flatnonzero((cap.meta.Guide.to_numpy() == control_guide) & (cap.pool.to_numpy() != "calibration"))
    return np.sort(rng.choice(own, min(n, len(own)), replace=False))


def reference_without(cap: Capture, control_guide: str) -> np.ndarray:
    """Calibration controls of the other control guides (a pseudo-guide shares no clone with its reference)."""
    return cap.cal[cap.meta.Guide.to_numpy()[cap.cal] != control_guide]


def stable_calls(log10q: np.ndarray, z: np.ndarray) -> dict:
    """From R draws x genes: stable genes (q < 0.05 in >= 50 % of draws, same sign in >= 90 % of those) and direction."""
    called = log10q < Q_LOG10
    n_called = called.sum(axis=0)
    up = ((z > 0) & called).sum(axis=0)
    down = ((z < 0) & called).sum(axis=0)
    share = n_called / log10q.shape[0]
    dominant = np.maximum(up, down)
    stable = (share >= STABLE_SHARE) & (dominant >= SIGN_SHARE * np.maximum(n_called, 1))
    direction = np.where(up >= down, 1, -1)
    return dict(stable=stable, direction=direction, share_called=share, n_up=up, n_down=down)
