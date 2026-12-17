"""Adjustment-only preflight of depth-adjusted-transfer-v1 (Amendment 1, consultation 008), before the runner is re-run.

For CTBP1 and PDHA1 the runner's own scores (`scripts/29_run_depth_adjusted.py`, `prepare_crispri`: the frozen float32
Hallmark path) are converted to float64. Independently of the runner, the calibration membership (the frozen
per-control-guide split, seed 20260908) is rebuilt from `cells.csv`, and the depth covariate (log2 of the all-gene UMI
total, centred on the calibration mean) from the binary CSC. The closed-form calibration-only slope b_p =
sum c_i (z_ip - mean z_p) / sum c_i^2 gives z - c b^T, which must equal the runner's adjusted features at absolute 1e-10
(rtol 0); the slopes are compared the same way. This isolates the correctness of the adjustment from the precision of the
scoring. It also records how far three named implementation errors would move the adjusted features — slope fitted on the
construction pool, centring on all selected cells, the intercept subtracted as well — to judge the 1e-4 allowance of the
raw-count check against them. No transfer, model or modality quantity is computed.

    micromamba run -n ogfg python scripts/29b_depth_adjustment_preflight.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.io import load_yaml
from ogfg.run_record import RunRecord

TOLERANCE = 1e-10
CONFIG = "config/depth_adjusted_transfer_v1.yml"


def runner_module():
    spec = importlib.util.spec_from_file_location("runner29", ROOT / "scripts/29_run_depth_adjusted.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibration_cells(cells, seed):
    """The frozen per-control-guide split, rebuilt here: the first third of a seeded permutation of each control guide."""
    control = cells.Guide.str.contains("CONTROL").to_numpy()
    chosen, construction = [], []
    for k, guide in enumerate(sorted(cells.Guide[control].unique())):
        members = np.flatnonzero(cells.Guide.to_numpy() == guide)
        order = np.random.default_rng(np.random.SeedSequence([seed, k])).permutation(members)
        thirds = np.array_split(order, 3)
        chosen.extend(thirds[0])
        construction.extend(thirds[1])
    ids = cells.cell.to_numpy()
    return set(ids[np.array(chosen)]), set(ids[np.array(construction)])


def all_gene_totals(source):
    """All-gene UMI total per cell from the binary CSC (cells in source order)."""
    p = np.fromfile(source / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    x = np.fromfile(source / "counts_csc_x.int32.bin", dtype=np.int32)
    cumulative = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    return cumulative[p[1:]] - cumulative[p[:-1]]


def adjust(z, covariate, fit_rows, centre_rows, subtract_intercept=False):
    centred = covariate - covariate[centre_rows].mean()
    zc = z[fit_rows] - z[fit_rows].mean(axis=0)
    cc = centred[fit_rows] - centred[fit_rows].mean()
    slope = (cc[:, None] * zc).sum(axis=0) / (cc ** 2).sum()
    adjusted = z - np.outer(centred, slope)
    if subtract_intercept:
        adjusted = adjusted - (z[fit_rows] - np.outer(centred[fit_rows], slope)).mean(axis=0)
    return adjusted, slope


def main():
    spec = load_yaml(ROOT / CONFIG)
    source = ROOT / spec["crispri"]["interim"]
    targets = list(spec["independent_check_targets"])
    inputs = [CONFIG, "config/cohort.yml", spec["crispri"]["gmt"],
              *(f"{spec['crispri']['interim']}/{name}" for name in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin",
                                                                   "counts_csc_x.int32.bin", "counts_csc_p.float64.bin"))]
    sources = ["scripts/29b_depth_adjustment_preflight.py", "scripts/29_run_depth_adjusted.py", "src/ogfg/alt_representation.py",
               "src/ogfg/depth_adjust.py", "src/ogfg/io.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py",
               "docs/protocol/depth-adjusted-transfer-v1.md", "docs/decisions/019-depth-adjusted-transfer.md"]
    with RunRecord("depth_adjustment_preflight_v1", inputs, sources, dict(targets=targets, tolerance=TOLERANCE)) as run:
        runner = runner_module()
        _, slopes = runner.prepare_crispri(spec)
        cells = pd.read_csv(source / "cells.csv")
        calibration, construction = calibration_cells(cells, spec["seed"])
        runner_calibration = set(runner.G["pools"]["calibration"])
        totals = pd.Series(all_gene_totals(source), index=cells.cell.to_numpy())
        selected = runner.G["meta_cells"]
        covariate = np.log2(totals.loc[selected].to_numpy().astype(np.float64))
        cal_rows = np.flatnonzero(pd.Index(selected).isin(sorted(calibration)))
        con_rows = np.flatnonzero(pd.Index(selected).isin(sorted(construction)))
        rows, perturbations = [], []
        rows.append(dict(target="all", check="calibration membership (cell ids)", max_abs_difference=float(len(calibration ^ runner_calibration)),
                         tolerance=0.0, passed=calibration == runner_calibration))
        for target in targets:
            saved = runner.G["features"][target]
            z = np.asarray(saved["z"], dtype=np.float64)
            runner_adjusted = np.asarray(saved["z_adj"])
            mine, slope = adjust(z, covariate, cal_rows, cal_rows)
            theirs = slopes.loc[slopes.target == target].set_index("programme").slope.loc[list(saved["names"])].to_numpy()
            for check, a, b in [("adjusted features", mine, runner_adjusted), ("slopes", slope, theirs)]:
                difference = float(np.abs(a - b).max())
                rows.append(dict(target=target, check=check, max_abs_difference=difference, tolerance=TOLERANCE,
                                 passed=difference <= TOLERANCE))
            for error, (fit, centre, intercept) in {"slope fitted on the construction pool": (con_rows, cal_rows, False),
                                                    "centred on all selected cells": (cal_rows, np.arange(len(selected)), False),
                                                    "intercept subtracted as well": (cal_rows, cal_rows, True)}.items():
                wrong, _ = adjust(z, covariate, fit, centre, intercept)
                change = np.abs(wrong - runner_adjusted)
                perturbations.append(dict(target=target, error=error, max_abs_change=float(change.max()),
                                          median_abs_change=float(np.median(change)),
                                          share_above_1e4=float((change > 1e-4).mean())))
        checks, moved = pd.DataFrame(rows), pd.DataFrame(perturbations)
        print(checks.to_string(), flush=True)
        print(moved.to_string(), flush=True)
        checks.to_csv(run.dir / "preflight.csv", index=False)
        moved.to_csv(run.dir / "perturbations.csv", index=False)
        passed = bool(checks.passed.all())
        if not passed:
            raise RuntimeError("adjustment-only preflight failed; stage 2 stays stopped")
        run.finish(dict(passed=passed))


if __name__ == "__main__":
    main()
