"""Original-result bridges for Stage D; no split designation or prediction.

The only reconstructed outcome is the already published full-data k=1
population-mean mismatch and its dominant-guide summary.
"""
import numpy as np
import pandas as pd

from .depth_adjust import residualise
from .own_diagnostics import ROLES

PREFIXES = tuple(f"g{i}" for i in range(4)) + ROLES
LABELS = tuple(f"g{i + 1}" for i in range(4))


def cached_scores(payload, adjusted=False):
    """Preserve source order within every group and the frozen calibration fit."""
    groups = {p: payload[p + "_z"] for p in PREFIXES}
    if not adjusted:
        return groups, None, None
    sizes = [len(groups[p]) for p in PREFIXES]
    edges = np.r_[0, np.cumsum(sizes)]
    z = np.vstack([groups[p] for p in PREFIXES])
    u = np.log2(np.concatenate([payload[p + "_umi"] for p in PREFIXES]).astype(float))
    cal_index = PREFIXES.index("calibration")
    cal = np.arange(edges[cal_index], edges[cal_index + 1])
    adjusted_z, slope, centre = residualise(z, u, cal)
    return {p: adjusted_z[edges[i]:edges[i + 1]] for i, p in enumerate(PREFIXES)}, slope, centre


def mismatch_table(scores, target_index, seed=20260908, splits=20, fit_fraction=0.4):
    """Twelve ordered k=1 pairs per original assessment split, no sampling arms."""
    build = scores["construction"].mean(axis=0)
    evaluation = scores["evaluation"].mean(axis=0)
    rows = []
    for split in range(splits):
        means = []
        for i in range(4):
            group = scores[f"g{i}"]
            entropy = ([seed, 5001, target_index, i] if split == 0 else
                       [seed, 6001, target_index, split, i])
            order = np.random.default_rng(np.random.SeedSequence(entropy)).permutation(len(group))
            cut = int(np.floor(fit_fraction * len(group)))
            if len(group) - cut < 2:
                raise ValueError("Fewer than two original assessment rows")
            means.append(group[order[cut:]].mean(axis=0))
        for heldout in range(4):
            for source in range(4):
                if source != heldout:
                    delta = means[source] - means[heldout] - build + evaluation
                    rows.append(dict(split=split, heldout=LABELS[heldout], k=1,
                                     sources=LABELS[source], mean_mismatch=float(np.mean(delta ** 2))))
    return pd.DataFrame(rows)


def dominant_summary(table):
    """Original ratio of split medians, with explicit unavailable/tie accounting."""
    ratios = []
    for label in LABELS:
        involved = table.heldout.eq(label) | table.sources.eq(label)
        numerator = table.loc[involved].groupby("split").mean_mismatch.mean().median()
        denominator = table.loc[~involved].groupby("split").mean_mismatch.mean().median()
        ratios.append(numerator / denominator if denominator > 0 else np.nan)
    ratios = np.asarray(ratios)
    finite = bool(np.isfinite(ratios).all())
    tied = bool(finite and np.count_nonzero(ratios == ratios.max()) > 1)
    winner = int(ratios.argmax()) if finite and not tied else None
    return ratios, (LABELS[winner] if winner is not None else "unavailable"), tied


def absolute_error(observed, expected):
    """Absolute-only equality: missing/nonfinite or shape mismatch always fails."""
    observed, expected = np.asarray(observed, float), np.asarray(expected, float)
    if observed.shape != expected.shape or not np.isfinite(observed).all() or not np.isfinite(expected).all():
        raise ValueError("Bridge requires matching shapes and finite values")
    return float(np.max(np.abs(observed - expected)))


def formula_checks(payload, adjusted, slope, centre):
    """Independent centred covariance arithmetic, without residualise/lstsq."""
    u = np.log2(payload["calibration_umi"].astype(float))
    expected_centre = float(u.mean())
    c = u - expected_centre
    z = payload["calibration_z"]
    cc = c - c.mean()
    expected_slope = np.sum(cc[:, None] * (z - z.mean(axis=0)), axis=0) / np.sum(cc ** 2)
    errors = dict(centre=abs(centre - expected_centre), slope=absolute_error(slope, expected_slope))
    for prefix in PREFIXES:
        centred = np.log2(payload[prefix + "_umi"].astype(float)) - expected_centre
        expected = payload[prefix + "_z"] - centred[:, None] * expected_slope
        errors[prefix] = absolute_error(adjusted[prefix], expected)
    return errors
