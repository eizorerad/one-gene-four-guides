"""Helpers for the timecourse and A549 captures (protocol timecourse-replication-v1).

Guide identity is decided by spacer, never by name or position, and every inconsistency raises. The guide-private z of
notebook 01.5 is reproduced exactly (cell-count weighted pooled siblings) with the siblings named explicitly, so the
capture analysis can leave out a guide whose cells cannot be attributed to the CRISPRi line.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ("g1", "g2", "g3", "g4")


def cohort_table(cohort: dict) -> pd.DataFrame:
    """One row per cohort guide: target, local label g1..g4 (alphabetical by spacer), spacer, guide_id."""
    rows = []
    for target in sorted(cohort):
        spacers = [g["spacer"] for g in cohort[target]["guides"]]
        if spacers != sorted(spacers) or len(spacers) != 4 or len(set(spacers)) != 4:
            raise ValueError(f"cohort guides of {target} are not four distinct spacers in alphabetical order")
        for label, guide in zip(LABELS, cohort[target]["guides"]):
            if guide["guide_id"] != f"{target}_{guide['spacer']}":
                raise ValueError(f"guide_id is not TARGET_SPACER: {guide['guide_id']}")
            rows.append(dict(target=target, guide=label, spacer=guide["spacer"], guide_id=guide["guide_id"]))
    table = pd.DataFrame(rows)
    if not table.spacer.is_unique:
        raise ValueError("a spacer occurs twice in the cohort")
    return table


def split_label(label: str) -> tuple[str, str]:
    """`GENE_SPACER` -> (GENE, SPACER); the spacer is the last underscore-separated field."""
    target, _, spacer = str(label).rpartition("_")
    if not target or not spacer or set(spacer) - set("ACGT"):
        raise ValueError(f"not a TARGET_SPACER label: {label!r}")
    return target, spacer


def match_cohort(labels, cohort: pd.DataFrame, control_marker: str = "CONTROL") -> pd.DataFrame:
    """Map the guide labels of a capture to the cohort by spacer; raise on any inconsistency.

    Every cohort spacer must occur under exactly one label, and that label must name the cohort target. Labels of a
    cohort target that carry a non-cohort spacer (the other library's guides) are reported, not matched."""
    labels = pd.Index(pd.unique(pd.Series(labels).astype(str)))
    rows = []
    for label in labels:
        if control_marker in label:
            continue
        target, spacer = split_label(label)
        rows.append(dict(label=label, target=target, spacer=spacer))
    found = pd.DataFrame(rows, columns=["label", "target", "spacer"])
    by_spacer = found.groupby("spacer").label.apply(list)
    matched = []
    for row in cohort.itertuples():
        hits = by_spacer.get(row.spacer, [])
        if len(hits) != 1:
            raise ValueError(f"cohort spacer {row.spacer} ({row.guide_id}) occurs under {len(hits)} labels: {hits}")
        if hits[0] != row.guide_id:
            raise ValueError(f"cohort spacer {row.spacer} is labelled {hits[0]}, expected {row.guide_id}")
        matched.append(dict(target=row.target, guide=row.guide, spacer=row.spacer, label=hits[0]))
    out = pd.DataFrame(matched)
    others = found.loc[found.target.isin(cohort.target) & ~found.spacer.isin(cohort.spacer)]
    out.attrs["other_labels_of_cohort_targets"] = sorted(others.label)
    return out


def sibling_z(mean: np.ndarray, square: np.ndarray, n: np.ndarray, guide: int, siblings) -> np.ndarray:
    """Notebook 01.5's `private_z`: per-gene z of group `guide` against the cell-count weighted pool of `siblings`.

    `mean` and `square` are groups x genes means of y and y**2; `n` the group sizes. A gene with zero SE gives NaN."""
    siblings = np.asarray(list(siblings))
    if guide in set(siblings.tolist()) or len(siblings) == 0:
        raise ValueError("siblings must be other groups")
    n_s = n[siblings].sum()
    mean_s = (mean[siblings] * n[siblings, None]).sum(axis=0) / n_s
    var_s = (square[siblings] * n[siblings, None]).sum(axis=0) / n_s - mean_s ** 2
    var_k = square[guide] - mean[guide] ** 2
    se = np.sqrt(var_k / n[guide] + var_s / n_s)
    return (mean[guide] - mean_s) / np.where(se > 0, se, np.nan)
