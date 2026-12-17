"""Depth residual of a cell representation (protocol depth-adjusted-transfer-v1).

The adjustment is the one notebook 01.5 defined (`scripts/nb01_5/code.py`, `response_data(..., depth_adjust=True)`):
log2 UMI centred at its calibration-control mean, one least-squares slope per feature fitted on the calibration
controls only (with an intercept), and every cell's feature value minus slope x its centred log2 UMI. The intercept is
not subtracted and the feature scale is not re-estimated. No guide cell and no construction or evaluation control
enters the slope.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def residualise(z: np.ndarray, log2_umi: np.ndarray, calibration: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (z - c b^T, b, centre) with c = log2_umi - centre and b the calibration-only OLS slope per column."""
    z = np.asarray(z)
    log2_umi = np.asarray(log2_umi, dtype=np.float64)
    if z.ndim != 2 or len(z) != len(log2_umi):
        raise ValueError("z must be cells x features with one log2 UMI per cell.")
    if len(calibration) < 3:
        raise ValueError("At least three calibration cells are required.")
    centre = log2_umi[calibration].mean()
    centred = log2_umi - centre
    design = np.c_[np.ones(len(calibration)), centred[calibration]]
    slope = np.linalg.lstsq(design, z[calibration], rcond=None)[0][1]
    return z - np.outer(centred, slope), slope, float(centre)


def adjusted_pair_data(d: dict, log2_umi: np.ndarray, roles: np.ndarray, adjust: bool = True) -> tuple[dict, np.ndarray]:
    """A `modality_transfer.prepare_pair` per-target dict rebuilt from its saved relevant rows, optionally residualised.

    `log2_umi` and `roles` are indexed by the source row of that modality's object (roles: calibration, construction,
    evaluation or perturbation). Without adjustment the result equals the input dict's groups and control means
    exactly; with it, each modality uses its own calibration controls and centring. Returns the dict and the slope."""
    rows = np.asarray(d["score_rows"])
    z = d["raw_scores"] / d["scale"]
    role = np.asarray(roles)[rows]
    cal = np.flatnonzero(role == "calibration")
    slope = np.zeros(z.shape[1])
    if adjust:
        z, slope, _ = residualise(z, np.asarray(log2_umi)[rows], cal)
    position = pd.Index(rows)
    if not position.is_unique:
        raise ValueError("Relevant rows must be unique.")
    groups = []
    for source_rows in d["source_rows"]:
        where = position.get_indexer(source_rows)
        if (where < 0).any():
            raise ValueError("A guide cell is missing from the relevant rows.")
        groups.append(z[where])
    out = dict(d, groups=groups, cal=z[cal].mean(axis=0), build=z[role == "construction"].mean(axis=0),
               eval=z[role == "evaluation"].mean(axis=0))
    return out, slope
