"""Loading a capture and building the frozen representation for the Mixscape series (protocol mixscape-series-v1 §4).

The same steps as notebook 13's runner (`scripts/39_external_check.py`: `load_stratum`, `representation`, `unit_data`),
moved into the package so the series' scripts share one definition; bridge B0 checks that the K562 numbers of
notebooks 01 and 01.5 are reproduced through it. Adds the H48 sensitivity (two IFN programmes dropped) and explicit
guide numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import alt_representation as ar
from .depth_adjust import residualise
from .io import load_counts_csc

SEED = 20260908
H48_DROP = ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE")


def load_capture(folder: Path, hallmark: dict, extra_genes=()) -> tuple[pd.DataFrame, pd.Index, object, pd.Series]:
    """Cells (source order), symbols of the selected genes (Hallmark members + extras), cells x selected counts, and all
    gene symbols. Asserts the all-gene totals of the CSC equal `total_counts` of `cells.csv`."""
    folder = Path(folder)
    meta = pd.read_csv(folder / "cells.csv", low_memory=False)
    meta["target"] = meta["target"].astype(str)
    genes = pd.read_csv(folder / "genes_all.csv")["gene"].astype(str)
    p = np.fromfile(folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    x = np.memmap(folder / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    totals = np.add.reduceat(np.asarray(x, dtype=np.int64), p[:-1])
    totals[np.diff(p) == 0] = 0
    if not np.array_equal(totals, meta.total_counts.to_numpy()):
        raise ValueError("all-gene totals differ from the export")
    wanted = set.union(*map(set, hallmark.values())) | set(extra_genes)
    selected = np.flatnonzero(genes.isin(wanted).to_numpy())
    X = load_counts_csc(folder, genes_subset=selected).T.tocsr()
    return meta, pd.Index(genes.iloc[selected]), X, genes


def representation(meta: pd.DataFrame, symbols: pd.Index, X, hallmark: dict, detection: float = 0.01) -> dict:
    pool = ar.control_pools(meta, SEED)
    cal, con, eva = [np.flatnonzero(pool.to_numpy() == p) for p in ("calibration", "construction", "evaluation")]
    if len(cal) + len(con) + len(eva) != int(meta.is_control.sum()):
        raise ValueError("control pools do not cover the controls")
    usable = ar.measurable(X, cal, detection)
    Y = ar.log_normalise(X, meta.total_counts.to_numpy())
    M, names = ar.membership_matrix({k: set(v) for k, v in hallmark.items()}, symbols, usable)
    return dict(pool=pool, cal=cal, con=con, eva=eva, usable=usable, Y=Y, M=M, names=np.asarray(names))


def scores(rep: dict, symbols: pd.Index, target: str | None, meta: pd.DataFrame, depth_adjust: bool = False,
           drop=()) -> tuple[np.ndarray, np.ndarray]:
    """Target-excluded programme z of every cell (float32 path), optionally depth-adjusted, optionally without the
    programmes in `drop`. Returns z and the names of its columns."""
    column = symbols.get_loc(target) if target is not None and target in symbols else None
    z, mask = ar.set_scores(rep["Y"], rep["M"], column, rep["cal"], 10)
    names = rep["names"][mask]
    if drop:
        keep = ~np.isin(names, list(drop))
        z, names = z[:, keep], names[keep]
    if depth_adjust:
        z, _, _ = residualise(z.astype(np.float64), np.log2(meta.total_counts.to_numpy()), rep["cal"])
    return z, names


def unit(meta: pd.DataFrame, z: np.ndarray, names: np.ndarray, rep: dict, target: str, guides: list[str]) -> dict:
    """The per-target dictionary for the given guides (in the order given) and the three control means."""
    rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in guides]
    return {"target": target, "ids": list(guides), "cells": [meta.cell.iloc[r].to_numpy() for r in rows],
            "rows": rows, "groups": [z[r].astype(np.float64) for r in rows], "names": np.asarray(names),
            "cal": z[rep["cal"]].mean(axis=0, dtype=np.float64), "build": z[rep["con"]].mean(axis=0, dtype=np.float64),
            "eval": z[rep["eva"]].mean(axis=0, dtype=np.float64)}
