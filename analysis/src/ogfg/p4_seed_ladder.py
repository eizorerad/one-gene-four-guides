"""Seed classes and the stratified trend of test C1 (`docs/protocol/p4-c1-seed-ladder-replication-v2.md`).

Notebook 01.7 found that whether a gene moves under a guide depends on **where** in the spacer the
mismatches sit, not only on how many there are. The Mixscale series' F6 test classified promoter sites by
their **total** mismatch count alone, so the seed/distal split has never been tested outside the K562 capture
that suggested it. This module holds the two pieces of C1 that can be written and tested without the genome:

* the **two per-gene reductions**, which differ and are both needed (protocol §4). A gene's promoter can hold
  several sites of one spacer, and `promoter_match.MatchIndex.search` does not choose among them:

  - `reduce_f6` takes the **minimum total** mismatch count, reproducing `scripts/ms/ms07_sites.py`'s
    `ngg_genes`, and so is what the bridge gate and the coarse class use;
  - `reduce_seed_first` sorts by (seed mismatches, total mismatches) and keeps the first, reproducing
    `scripts/nb01_7/code.py`'s `sort_values(["seed_mm", "total_mm"]).drop_duplicates(...)`, and so is what
    the seed class and the total stratum use — **both read off the same alignment**, because a stratified
    statistic whose two coordinates came from different sites of one gene would be incoherent.

  They select the same *set* of (spacer, gene) pairs but can select a different representative site, hence a
  different coarse class. That is why C1 is a pre-specified refinement of F6's classification rather than a
  re-use of it, and why the number of pairs on which they disagree is reported with the result.

* the **stratified score** (protocol §7): the sum over total-mismatch strata of the within-stratum covariance
  between seed class and recurrence. It is deliberately **unstandardised** — the randomisation supplies the
  whole reference distribution, so the score needs no variance estimate, is defined even when a replicate has
  no recurrent pair, and never has to be dropped from the tail.

Nothing here reads an expression value or an outcome; the functions are pure.
"""
from __future__ import annotations

import numpy as np

SEED_LENGTH = 12                 # as promoter_match.SEED_LENGTH; the PAM-proximal bases called the seed
MAX_MISMATCHES = 3               # the matcher's proven-complete range (blocks scheme, pigeonhole)
INFORMATIVE_TOTALS = (1, 2, 3)   # total 0 forces seed 0, so it carries no positional information


def coarse_class(total_mismatches: int) -> str:
    """F6's coarse class of one alignment: "0-2" or "3" (its `np.where(cls == 0, "0-2", "3")`)."""
    if not 0 <= total_mismatches <= MAX_MISMATCHES:
        raise ValueError(f"total mismatches outside the searched range: {total_mismatches}")
    return "0-2" if total_mismatches <= 2 else "3"


def seed_class(seed_mismatches: int) -> str:
    """The primary class of one alignment: S0-S3 by its seed mismatch count."""
    if not 0 <= seed_mismatches <= MAX_MISMATCHES:
        raise ValueError(f"seed mismatches outside the searched range: {seed_mismatches}")
    return f"S{seed_mismatches}"


def reduce_f6(alignments) -> dict:
    """gene -> minimum total mismatch count, as `ms07_sites.ngg_genes` does. For the bridge and coarse class.

    `alignments` is an iterable of (gene, seed_mismatches, total_mismatches).
    """
    out: dict = {}
    for gene, _seed, total in alignments:
        if gene not in out or total < out[gene]:
            out[gene] = total
    return out


def reduce_seed_first(alignments) -> dict:
    """gene -> (seed, total) of the alignment with fewest seed mismatches, then fewest total. 01.7's rule.

    Both coordinates come from one and the same alignment, which is what makes the stratified statistic of
    `stratified_score` coherent.
    """
    out: dict = {}
    for gene, seed, total in alignments:
        key = (seed, total)
        if gene not in out or key < out[gene]:
            out[gene] = key
    return out


def reduction_disagreement(alignments) -> dict:
    """How the two reductions differ on one spacer: the genes whose coarse class is not the same.

    Returned as `{gene: ("0-2"/"3" under F6, "0-2"/"3" under seed-first)}`. Reported as a result of the test,
    never as a failure: the two rules are allowed to disagree, and the protocol says by how much it expects to.
    """
    f6, seed_first = reduce_f6(alignments), reduce_seed_first(alignments)
    out = {}
    for gene, total in f6.items():
        theirs = coarse_class(total)
        mine = coarse_class(seed_first[gene][1])
        if theirs != mine:
            out[gene] = (theirs, mine)
    return out


def stratified_score(seed_scores, totals, recurrent) -> float:
    """Sum over total-mismatch strata of the within-stratum covariance of seed class with recurrence.

    Predicted **negative** under the protocol's §6 prediction: recurrence falls as seed mismatches rise. A
    stratum with no variation in either coordinate contributes exactly zero, so the score is always defined;
    only totals 1-3 can contribute, which is a property of the construction (total 0 forces seed 0).
    """
    seed_scores = np.asarray(seed_scores, dtype=float)
    totals = np.asarray(totals, dtype=int)
    recurrent = np.asarray(recurrent, dtype=float)
    if not (len(seed_scores) == len(totals) == len(recurrent)):
        raise ValueError("seed scores, totals and outcomes must have the same length")
    score = 0.0
    for stratum in INFORMATIVE_TOTALS:
        take = totals == stratum
        if take.sum() < 2:
            continue
        s, y = seed_scores[take], recurrent[take]
        score += float(((s - s.mean()) * (y - y.mean())).sum())
    return score


def marginal_rates(seed_scores, recurrent) -> dict:
    """Recurrence rate per seed class, reported beside the score as the pattern (protocol §6)."""
    seed_scores = np.asarray(seed_scores, dtype=int)
    recurrent = np.asarray(recurrent, dtype=float)
    out = {}
    for k in range(MAX_MISMATCHES + 1):
        take = seed_scores == k
        out[f"S{k}"] = dict(pairs=int(take.sum()),
                            recurrent=int(recurrent[take].sum()),
                            rate=float(recurrent[take].mean()) if take.any() else float("nan"))
    return out


def ungapped_seed_mismatches(spacer_codes_reversed: np.ndarray, site_pam_proximal: np.ndarray) -> int:
    """Seed mismatches of an ungapped alignment, the `promoter_match.seed_detail` bulge-free case.

    Kept here so the hot loop of the site recomputation need not build a dict per alignment; the equivalence
    with `seed_detail` is a test.
    """
    s = np.asarray(spacer_codes_reversed)
    g = np.asarray(site_pam_proximal)
    return int((s[:SEED_LENGTH] != g[:SEED_LENGTH]).sum())
