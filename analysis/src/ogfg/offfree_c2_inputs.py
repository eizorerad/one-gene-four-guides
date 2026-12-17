"""Masked C2 inputs rebuilt from gene-level quantities (decision 400 §4), for O1.

The Class-W summaries the frozen adapter reads (`p4_c2_data.real_vectors`) keep per-guide **sums of programme z**: a
gene cannot be removed from them. The sibling cache of run `*_ms_classw_membership` keeps, per stratum, the Hallmark
member genes, their calibration-NT detection, the calibration-NT cells' `y` per gene, the construction-NT mean per gene
and, per unit, the guide mean `y` per gene. Because a programme score is a **mean over its member genes** and
`depth_adjust.residualise` is **linear per cell**, every input the frozen statistic needs can be rebuilt from that cache
for an arbitrary gene mask:

* score of a cell / of a guide mean = mean of `y` over the retained members (the target and the mask removed);
* `scale` = SD of that score over calibration NT, as in `alt_representation.set_scores`;
* the depth-adjusted variant: one calibration-only OLS slope per programme, and the guide mean of the residual needs
  only the guide's **mean** log2 UMI (not its cells) — `mean(z) - (mean(log2 umi) - centre) * slope`;
* `cov_nt` = the OAS covariance of the calibration-NT z of the retained programmes.

`scripts/ms/recurrence.py:common_pair` is the project's validated precedent for such a rebuild (the frozen
common-membership sensitivity of the recurrence protocol); it does the primary representation for a pair of strata. This
module does both representations for the whole C2 panel, under a mask, and hands the result to the **frozen**
`p4_c2_world.vectors`, so the only new arithmetic is the gene-level part.

**The rebuild is admissible only if the empty mask reproduces the frozen adapter** (`gate_differences`): the same X,
the same σ², and the same statistic value. Both caches store float32, so agreement is at float32 rounding, never exact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ms_recurrence as rec
from .p4_c2_world import vectors

DETECTION = 0.01        # a Hallmark member is scored if detected in >= 1 % of calibration NT (mx_capture.representation)
MIN_GENES = 10          # a programme is retained while it keeps this many measurable members (alt_representation)


def measurable_members(prepared: dict, hallmark: dict[str, set[str]], names, target: str, mask=(),
                       min_genes: int = MIN_GENES):
    """(kept_names, column_indices): the programmes a stratum retains for one unit under `mask`, and the cache columns
    of their member genes. The target is always removed, as it is in every programme score of the project."""
    drop = {str(target), *map(str, mask)}
    position = prepared["position"]
    available = prepared["available"] - drop
    kept, columns = [], []
    for name in names:
        members = sorted(hallmark[name] & available)
        if len(members) >= min_genes:
            kept.append(name)
            columns.append(np.array([position[g] for g in members], dtype=np.int64))
    return kept, columns


def prepared_cache(cache, detection: float = DETECTION) -> dict:
    """The stratum's gene-level arrays in float64 once (the per-unit work then only slices them)."""
    genes = np.asarray(cache["genes"], dtype=str)
    usable = np.asarray(cache["detection_cal"], float) >= detection
    return dict(genes=genes, usable=usable, position={g: i for i, g in enumerate(genes)},
                available={g for g, keep in zip(genes, usable) if keep},
                y_cal=np.asarray(cache["y_cal"], dtype=np.float64),
                con=np.asarray(cache["mean_con"], dtype=np.float64))


def unit_inputs(cache, prepared: dict, unit: int, counts_expected, columns, cal_log2_umi: np.ndarray,
                con_log2_umi_mean: float, guide_log2_umi_mean: np.ndarray, variant: str):
    """One unit's rebuilt inputs for the given programme columns: dict(sums, counts, c) and its `cov_nt`.

    `cal_log2_umi` is the log2 UMI of the calibration-NT cells **in the cache's `y_cal` row order**;
    `guide_log2_umi_mean` the mean log2 UMI of each guide's cells, in the cache's guide order. For `variant="primary"`
    no depth term is used and the two UMI arguments are ignored.
    """
    if variant not in ("primary", "depth"):
        raise ValueError(variant)
    y_cal, con = prepared["y_cal"], prepared["con"]
    means = np.asarray(cache[f"u{unit}_means"], dtype=np.float64)
    counts = np.asarray(cache[f"u{unit}_counts"], dtype=np.float64)
    if counts_expected is not None and not np.array_equal(counts, np.asarray(counts_expected, float)):
        raise ValueError(f"unit {unit}: guide counts {counts} differ from the layout's {counts_expected}")

    cal_scores = np.stack([y_cal[:, c].mean(axis=1) for c in columns], axis=1)        # cells x programmes
    guide_scores = np.stack([means[:, c].mean(axis=1) for c in columns], axis=1)      # guides x programmes
    con_scores = np.array([con[c].mean() for c in columns])

    scale = cal_scores.std(axis=0, ddof=1)
    if not (np.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError(f"unit {unit}: a programme has a non-positive calibration SD")
    cal_z, guide_z, con_z = cal_scores / scale, guide_scores / scale, con_scores / scale

    if variant == "depth":
        centre = float(np.mean(cal_log2_umi))
        centred = np.asarray(cal_log2_umi, float) - centre
        design = np.c_[np.ones(len(centred)), centred]
        slope = np.linalg.lstsq(design, cal_z, rcond=None)[0][1]
        cal_z = cal_z - np.outer(centred, slope)
        guide_z = guide_z - np.outer(np.asarray(guide_log2_umi_mean, float) - centre, slope)
        con_z = con_z - (float(con_log2_umi_mean) - centre) * slope

    return dict(sums=guide_z * counts[:, None], counts=counts, c=con_z), rec.oas_covariance(cal_z)


def panel_inputs(caches, layout, hallmark, names, depth, masks=None, variant="depth",
                 detection: float = DETECTION, min_genes: int = MIN_GENES, metric: str = "panel"):
    """The statistic's input for the whole C2 panel under a per-gene mask: (X, sigma2, cells, report).

    `caches` maps a stratum name ("LINE_PATHWAY") to (npz, unit_of_target); `depth` maps a stratum name to
    dict(cal: array in y_cal row order, con_mean: float, guide_mean: {target: array over the unit's guides});
    `masks` maps a gene (target) to the set of genes removed for **all** its guides — the union mask of decision 400
    §4; a missing gene means no mask. Programmes are aligned by name to `names`, and a unit that loses one of them
    stops the rebuild, exactly as the frozen adapter does.
    """
    masks = masks or {}
    units, per_stratum, cells, report = [], [[] for _ in layout.strata], [], []
    prepared_of: dict[str, dict] = {}
    for g, gene in enumerate(layout.genes):
        rows = []
        for j, s in enumerate(layout.stratum_idx[g]):
            stratum = layout.strata[s]
            cache, unit_of = caches[stratum]
            if stratum not in prepared_of:
                prepared_of[stratum] = prepared_cache(cache, detection)
            prepared = prepared_of[stratum]
            mask = masks.get(gene, frozenset())
            kept, columns = measurable_members(prepared, hallmark, names, gene, mask, min_genes)
            missing = [n for n in names if n not in kept]
            if missing:
                raise ValueError(f"{gene} in {stratum}: programmes below the floor under the mask: {missing}")
            order = [kept.index(n) for n in names]
            columns = [columns[i] for i in order]
            d = depth[stratum]
            unit, cov = unit_inputs(cache, prepared, unit_of[gene], layout.cells[g][j], columns, d["cal"],
                                    d["con_mean"], d["guide_mean"][gene], variant)
            unit["stratum"] = int(s)
            rows.append(unit)
            per_stratum[s].append(cov)
            report.append(dict(gene=gene, stratum=stratum, masked=len(mask),
                               masked_measurable=len({str(x) for x in mask} & prepared["available"]),
                               members=int(sum(len(c) for c in columns)),
                               smallest_programme=int(min(len(c) for c in columns))))
        units.append(rows)
        cells.append(np.asarray(layout.cells[g], float))
    if any(len(c) == 0 for c in per_stratum):
        raise ValueError("a stratum has no C2 unit")
    cov = np.stack([np.mean(c, axis=0) for c in per_stratum])
    X, sig2 = vectors(units, cov, metric)
    return X, sig2, cells, pd.DataFrame(report)


def gate_differences(X_new, sig2_new, X_ref, sig2_ref) -> dict:
    """The empty-mask reproduction gate: the largest absolute and relative difference of X and of sigma2."""
    if len(X_new) != len(X_ref):
        raise ValueError("different numbers of genes")
    worst_abs = worst_rel = 0.0
    for a, b in zip(X_new, X_ref):
        if a.shape != b.shape:
            raise ValueError(f"different shapes {a.shape} vs {b.shape}")
        gap = np.abs(a - b)
        worst_abs = max(worst_abs, float(gap.max()))
        worst_rel = max(worst_rel, float((gap / np.maximum(np.abs(b), 1e-12)).max()))
    s_gap = np.abs(np.asarray(sig2_new) - np.asarray(sig2_ref))
    return dict(x_max_abs=worst_abs, x_max_rel=worst_rel,
                sigma2_max_abs=float(s_gap.max()),
                sigma2_max_rel=float((s_gap / np.abs(sig2_ref)).max()),
                x_scale=float(max(np.abs(b).max() for b in X_ref)))
