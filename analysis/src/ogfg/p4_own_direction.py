"""Off-strength loadings of a gene's guides (part 4, test C2) — **the statistic built on this is WITHDRAWN**.

**Status, corrected 25 October 2026 (consultations 202 and 203).** An earlier version of this docstring
asserted that at three guides the Mixscale T2d object is "identically zero on any noiseless alternative".
**That claim is false** and was disproved by counterexample; it is corrected here because a false statement in
a module docstring outlives the document that retracted it. The statistic this module was written for
(`docs/protocol/p4-c2-own-direction-v1.md`) is **withdrawn** on four verified defects, so nothing here should
be used for a verdict without reading that protocol's head and
`docs/consultations/202-c1-c2-protocols.md` first.

What is actually true at three guides:

* the private response is ``p_g = m_g - (pooled, count-weighted mean of the sibling guides)``. Row *g* of that
  linear transform has entries summing to zero, so the transform annihilates the all-ones guide vector and
  the 3 x P private matrix has **rank <= 2 for every count vector** — this part stands, and is tested;
* ``span(u, q1)`` is also two-dimensional, but **two planes of dimension two need not coincide**: the
  NT-anchored ``u`` need not lie in the private row space at all. So the residual is **not** identically
  zero in general;
* the residual **does** vanish on the narrower class where the private plane contains ``u`` — rank-one
  private matrices and, generically, rank-two ones whose plane contains the gene-response direction, which
  includes the ideal strength-plus-one-guide-addition model. That narrower statement is the one the Mixscale
  protocol itself made, and it is the correct one.

So T2d is blind **by its statistic** (the projection), not by its null, and only to that narrower class; its
non-rejection does not exclude that class, and does not mean it could detect nothing.

`tests/test_p4_own_direction.py` pins all of this, including the counterexample and the three further defects
that withdrew the statistic (the strength-projected cosine equals the strength cosine exactly; the absolute
cosine makes the sign-flip null give p = 1; the knockdown projection saturates). `off_strength_loading` and
its helpers are kept because the rank fact and the loading object remain the starting point for any
successor design, not because the withdrawn statistic is usable.

Nothing here changes the behaviour of any `ms_*` function: those are imported and used through their public
interface only.
"""
from __future__ import annotations

import numpy as np

SPAN_TOLERANCE = 1e-10          # a direction shorter than this is treated as absent, as ms_recurrence does


def private_responses(means: np.ndarray, counts: np.ndarray | None = None) -> np.ndarray:
    """Private response of every guide: its mean minus the pooled mean of its siblings' cells.

    `means` is (G, P), one row per guide; `counts` are the guides' cell counts (equal weighting if omitted),
    so the sibling pool is count-weighted exactly as the series' definition has it. With equal counts the
    rows sum to zero, which is the rank statement of the module docstring.
    """
    means = np.asarray(means, dtype=float)
    g = len(means)
    if g < 2:
        raise ValueError("a private response needs at least two guides")
    counts = np.ones(g) if counts is None else np.asarray(counts, dtype=float)
    if counts.shape != (g,):
        raise ValueError("counts must have one entry per guide")
    out = np.empty_like(means)
    for i in range(g):
        others = [j for j in range(g) if j != i]
        weights = counts[others] / counts[others].sum()
        out[i] = means[i] - weights @ means[others]
    return out


def row_space_basis(private: np.ndarray, tolerance: float = SPAN_TOLERANCE) -> np.ndarray:
    """Orthonormal basis (k, P) of the row space of the private responses, k = numerical rank."""
    private = np.asarray(private, dtype=float)
    u, s, vh = np.linalg.svd(private, full_matrices=False)
    keep = s > max(tolerance, s[0] * tolerance if s.size else tolerance)
    return vh[keep]


def off_strength_direction(private: np.ndarray, strength_axis: np.ndarray,
                           tolerance: float = SPAN_TOLERANCE) -> np.ndarray | None:
    """The unit direction inside the private row space that is orthogonal to the strength axis.

    Returns `None` when the row space carries no such direction (a gene whose guides differ only in
    strength), in which case the stratum contributes nothing to C2 and is recorded as unavailable rather
    than as a zero.
    """
    basis = row_space_basis(private, tolerance)
    if not len(basis):
        return None
    axis = np.asarray(strength_axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm <= tolerance:
        return None
    axis = axis / norm
    # the strength axis as seen inside the row space, then the row space with it removed
    inside = basis @ axis
    residual = basis - np.outer(inside, axis)
    u, s, vh = np.linalg.svd(residual, full_matrices=False)
    if not s.size or s[0] <= tolerance:
        return None
    direction = vh[0]
    direction = direction - (direction @ axis) * axis
    length = np.linalg.norm(direction)
    if length <= tolerance:
        return None
    return direction / length


def off_strength_loading(private: np.ndarray, strength_axis: np.ndarray,
                         tolerance: float = SPAN_TOLERANCE) -> np.ndarray | None:
    """The centred triple of guide loadings on the off-strength direction, or `None` if undefined.

    The direction's sign is arbitrary, so only sign-invariant functions of this triple may be compared
    across strata (the protocol uses `|cos|`).
    """
    direction = off_strength_direction(private, strength_axis, tolerance)
    if direction is None:
        return None
    loading = np.asarray(private, dtype=float) @ direction
    return loading - loading.mean()


def strength_triple(private: np.ndarray, strength_axis: np.ndarray) -> np.ndarray:
    """The centred triple of guide strengths along the gene's response direction."""
    axis = np.asarray(strength_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    delta = np.asarray(private, dtype=float) @ axis
    return delta - delta.mean()


def project_out(triple: np.ndarray, nuisance: np.ndarray, tolerance: float = SPAN_TOLERANCE):
    """`triple` with its component along `nuisance` removed, or `None` if nothing survives.

    This is how C2c removes the strength pattern and C2d the knockdown pattern: the statistic is then a
    cosine of what is left, so a recurrence that is only a recurrent dose cannot produce it.
    """
    triple = np.asarray(triple, dtype=float)
    nuisance = np.asarray(nuisance, dtype=float)
    norm = np.linalg.norm(nuisance)
    if norm <= tolerance:
        return triple
    unit = nuisance / norm
    out = triple - (triple @ unit) * unit
    return None if np.linalg.norm(out) <= tolerance else out


def abs_cosine(a, b, tolerance: float = SPAN_TOLERANCE):
    """|cos| between two triples, or `None` if either is undefined or degenerate."""
    if a is None or b is None:
        return None
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= tolerance or nb <= tolerance:
        return None
    return float(abs((a @ b) / (na * nb)))
