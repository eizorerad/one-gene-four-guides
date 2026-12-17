"""An exact, faster form of `ms_private.rank_sum_dense` for one fixed reference compared with many groups.

Stage 2's NT-placebo null (decision 407 Amendment A §B.4) recomputes every panel's discoveries in each of many placebo
worlds, with the panel's **reference fixed** and only the group redrawn. The frozen implementation re-densifies and
re-sorts the reference on every call and loops over genes in Python; at ~0.25 s a comparison, 1,000 worlds of 2,477
panels in two readings cost ~344 CPU-hours (run `20261030T051546Z_of_s2_eligibility`). This module computes the
**same statistic** — not an approximation:

* U = sum over group cells of (#reference < x + 0.5 #reference == x), per gene;
* the zero tie only in the variance, continuity correction, two-sided normal p in log10 — the formulas of
  `ms_private.rank_sum_dense`, copied line for line.

How it is faster: CP10k is non-negative float32, and for non-negative IEEE floats the bit pattern read as an unsigned
integer orders exactly as the value does. So each stored entry gets the integer key (gene << 32) | bits(value); the
reference's keys are sorted **once per panel**; for each group, two vectorised `searchsorted` calls give, per entry,
the reference entries below and equal to it within its gene. Zeros are never stored: a zero in the group counts half
of the reference's zeros, a non-zero counts all of them. Every count is an integer or a half-integer, so U is exact in
float64, and z and p then follow from identical inputs by identical arithmetic.

The tests (`tests/test_offfree_ranksum.py`) require **bitwise equality** of U, z and log10 p with the frozen function
on synthetic data with ties, explicit stored zeros and all-zero genes; the Stage 2 run additionally gates every
observed panel on equality with `ms_private.compare` before any placebo world is computed.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats

SHIFT = np.uint64(32)


def _keys(block: sparse.csc_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Order-preserving (gene, value) integer keys of a cells x genes CSC block's stored non-zeros, and the gene ids."""
    data = np.asarray(block.data, dtype=np.float32)
    if data.size and (data < 0).any():
        raise ValueError("CP10k must be non-negative")
    gene = np.repeat(np.arange(block.shape[1], dtype=np.uint64), np.diff(block.indptr))
    return (gene << SHIFT) | data.view(np.uint32).astype(np.uint64), gene.astype(np.int64)


def _block(values: sparse.spmatrix, rows) -> sparse.csc_matrix:
    block = sparse.csr_matrix(values)[np.asarray(rows)].tocsc()
    block.eliminate_zeros()                       # an explicit stored zero is a zero, not a tiny positive value
    block.sort_indices()
    return block


def finish(u: np.ndarray, t0: np.ndarray, n1: int, n2: int) -> dict:
    """`ms_private.rank_sum_dense`'s variance, z and log10 p, line for line."""
    n = n1 + n2
    variance = n1 * n2 / 12.0 * ((n + 1) - (t0 ** 3 - t0) / (n * (n - 1)))
    centred = u - n1 * n2 / 2.0
    z = np.zeros_like(centred)
    ok = variance > 0
    z[ok] = (centred[ok] - 0.5 * np.sign(centred[ok])) / np.sqrt(variance[ok])
    log10p = np.minimum((np.log(2.0) + stats.norm.logsf(np.abs(z))) / np.log(10.0), 0.0)
    return dict(U=u, z=z, log10p=log10p)


class FixedReference:
    """One panel's reference cells on a cells x genes CP10k matrix, prepared once for many groups."""

    def __init__(self, values: sparse.spmatrix, reference_rows):
        block = _block(values, reference_rows)
        self.n2, self.genes = block.shape
        self.keys, _ = _keys(block)
        self.keys.sort()
        nnz = np.diff(block.indptr)
        self.zeros = (self.n2 - nnz).astype(np.int64)
        self.start = np.searchsorted(self.keys, np.arange(self.genes, dtype=np.uint64) << SHIFT, side="left")

    def test(self, values: sparse.spmatrix, group_rows) -> dict:
        """U, z and log10 p of the group against this reference, identical to `ms_private.rank_sum_dense`."""
        block = _block(values, group_rows)
        n1 = block.shape[0]
        if block.shape[1] != self.genes:
            raise ValueError("the group and the reference must cover the same genes")
        keys, gene = _keys(block)
        lo = np.searchsorted(self.keys, keys, side="left")
        hi = np.searchsorted(self.keys, keys, side="right")
        below = (lo - self.start[gene]) + self.zeros[gene]          # non-zero x: every reference zero is below it
        u = np.bincount(gene, weights=below + 0.5 * (hi - lo), minlength=self.genes)
        group_zeros = n1 - np.diff(block.indptr)
        u = u + group_zeros * 0.5 * self.zeros                       # a zero ties with every reference zero
        return finish(u, (group_zeros + self.zeros).astype(np.int64), n1, self.n2)
