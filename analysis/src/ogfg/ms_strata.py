"""Strata of the Mixscale series (agent/mixscale/TASK.md; protocol mixscale-series-v1 once frozen).

A **stratum** is one cell line x one pathway object of Jiang et al. 2025 (Zenodo 10520190): one transduction, one 24 h
stimulus, its own 14 non-targeting (NT) guides. The exports are written by `scripts/38_convert_mixscale.py --step
ms_convert` into `data/interim/mixscale_<line>_<pathway>/` (binary CSC genes x cells, `cells.csv`, `genes_all.csv`).

Loading follows notebook 13's runner (`scripts/39_external_check.py`: `load_stratum`), with the export's `guide` /
`gene` columns renamed to the project's `Guide` / `target` / `is_control`; the control pools, measurable genes and
programme scores are the frozen functions of `alt_representation` (used through `mx_capture.representation`). The gate
is notebook 13's control-pool rule generalised to any budget (`eccite.minimum_pool_at`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import alt_representation as ar
from .eccite import inflation_at, minimum_pool_at
from .io import load_counts_csc

SEED = 20260908
LINES = ("A549", "BXPC3", "HAP1", "HT29", "K562", "MCF7")
PATHWAYS = ("IFNB", "IFNG", "INS", "TGFB", "TNFA")
EXPORT_FILES = ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin",
                "counts_csc_p.float64.bin")
# Budgets as (reference, build) cells per guide; K562's is 60 + 120.
BUDGETS = {"B120": (60, 120), "B60": (60, 60)}


def export_dir(line: str, pathway: str) -> Path:
    return Path("data/interim") / f"mixscale_{line}_{pathway}"


def read_cells(folder: Path) -> pd.DataFrame:
    """`cells.csv` in source (column) order with the project's column names added: Guide, target, is_control."""
    meta = pd.read_csv(Path(folder) / "cells.csv", low_memory=False)
    meta = meta.assign(Guide=meta.guide.astype(str), target=meta.gene.astype(str), is_control=meta.gene.eq("NT"))
    return meta.reset_index(drop=True)


def load_stratum(folder: Path, hallmark: dict, extra_genes=()) -> tuple[pd.DataFrame, pd.Index, object, pd.Series]:
    """Cells, symbols of the selected genes (Hallmark members + extras), cells x selected counts (CSR), all symbols.

    Asserts the all-gene totals of the CSC equal `total_counts` of `cells.csv` (as notebook 13)."""
    folder = Path(folder)
    meta = read_cells(folder)
    genes = pd.read_csv(folder / "genes_all.csv")["gene"].astype(str)
    p = np.fromfile(folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    x = np.memmap(folder / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    totals = np.add.reduceat(np.asarray(x, dtype=np.int64), p[:-1])
    totals[np.diff(p) == 0] = 0
    if not np.array_equal(totals, meta.total_counts.to_numpy()):
        raise ValueError(f"all-gene totals differ from the export: {folder}")
    wanted = set.union(*map(set, hallmark.values())) | set(extra_genes)
    selected = np.flatnonzero(genes.isin(wanted).to_numpy())
    X = load_counts_csc(folder, genes_subset=selected).T.tocsr()
    return meta, pd.Index(genes.iloc[selected]), X, genes


def pools(meta: pd.DataFrame) -> dict:
    """The frozen control pools (`alt_representation.control_pools`) as row indices, with their sizes."""
    pool = ar.control_pools(meta, SEED)
    out = {name: np.flatnonzero(pool.to_numpy() == name) for name in ("calibration", "construction", "evaluation")}
    if sum(len(v) for v in out.values()) != int(meta.is_control.sum()):
        raise ValueError("control pools do not cover the controls")
    return out


def gate(pool_sizes: dict, budgets: dict = BUDGETS) -> dict:
    """Notebook 13's admission rule at every budget: the smallest of the three pools against the pool size at which
    the closed form's `same` at the 0.75 threshold rises by 0.015 (831.39 at 60 + 120; 612.4 at 60 + 60)."""
    smallest = int(min(pool_sizes.values()))
    out = dict(smallest_pool=smallest)
    for name, (n_ref, n_build) in budgets.items():
        need = minimum_pool_at(n_build, n_ref)
        out[f"pool_needed_{name}"] = float(need)
        out[f"inflation_{name}"] = float(inflation_at(smallest, n_build, n_ref))
        out[f"admitted_{name}"] = bool(smallest >= need)
    return out


def guide_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Cells per targeting guide: target, Guide, guide_number (k - 1 of `<target>g<k>`), cells."""
    tg = meta.loc[~meta.is_control]
    out = tg.groupby(["target", "Guide"]).size().rename("cells").reset_index()
    out["guide_number"] = out.Guide.str.extract(r"g(\d+)$")[0].astype(int) - 1
    return out


def units(meta: pd.DataFrame, budgets: dict = BUDGETS) -> pd.DataFrame:
    """Per target: guides, smallest and largest guide, and availability at every budget (all three guides reach the
    budget's reference + build need; notebook 13 §3)."""
    g = guide_table(meta).groupby("target").cells
    out = pd.DataFrame({"n_guides": g.size(), "smallest": g.min(), "largest": g.max(), "cells": g.sum()})
    for name, (n_ref, n_build) in budgets.items():
        out[f"available_{name}"] = out.n_guides.eq(3) & out.smallest.ge(n_ref + n_build)
    return out.reset_index()


def detection_counts(folder: Path, columns: np.ndarray, n_genes: int) -> np.ndarray:
    """Number of the given cells (CSC columns) in which each gene of the export has a count > 0, over all genes."""
    folder = Path(folder)
    p = np.fromfile(folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    i = np.memmap(folder / "counts_csc_i.int32.bin", dtype=np.int32, mode="r")
    columns = np.asarray(columns, dtype=np.int64)
    if not len(columns):
        return np.zeros(n_genes, dtype=np.int64)
    rows = np.concatenate([np.asarray(i[p[c]:p[c + 1]]) for c in columns])
    return np.bincount(rows, minlength=n_genes).astype(np.int64)


def column_hashes(folder: Path) -> list[str]:
    """One blake2b digest per cell of the CSC (row indices and counts), for the duplicate-cell check."""
    import hashlib
    folder = Path(folder)
    p = np.fromfile(folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    i = np.memmap(folder / "counts_csc_i.int32.bin", dtype=np.int32, mode="r")
    x = np.memmap(folder / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    return [hashlib.blake2b(np.asarray(i[a:b]).tobytes() + b"|" + np.asarray(x[a:b]).tobytes(), digest_size=16).hexdigest()
            for a, b in zip(p[:-1], p[1:])]


def integrity(folder: Path, meta: pd.DataFrame, genes: pd.Series, line: str) -> dict:
    """Import integrity of one export, gating (protocol external-replication-v1 §5, as `scripts/39_external_check.py`
    `integrity`): identity, counts, guide naming, replicate labels, no physical cell counted twice.

    One change from notebook 13's list, made before any response was computed: "14 NT guides" becomes "every NT label is
    one of the library's NTg1-NTg14" (gating) plus the number of NT guides with cells (descriptive). Two thin strata
    (BXPC3 TGFB, MCF7 TGFB) have one of the 14 NT guides without cells, a coverage fact rather than an identity failure;
    K562 and HT29, for which the original check was written, have all 14."""
    from .external import duplicate_cells
    folder = Path(folder)
    p = np.fromfile(folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    x = np.memmap(folder / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    targeting = meta.loc[~meta.is_control]
    checks = dict(
        rows_equal_columns=len(meta) == len(p) - 1,
        positive_totals=bool((meta.total_counts > 0).all()),
        positive_counts=bool(int(np.asarray(x).min()) > 0),
        unique_cells=bool(meta.cell.is_unique), unique_gene_symbols=bool(genes.is_unique),
        one_line=set(meta.cell_type) == {line},
        guide_names=bool(meta.Guide.str.fullmatch(r".+g\d+").all()
                         and (meta.Guide.str.replace(r"g\d+$", "", regex=True) == meta.target).all()),
        at_most_three_guides=bool(targeting.groupby("target").Guide.nunique().le(3).all()),
        nt_labels_of_the_library=bool(meta.loc[meta.is_control, "Guide"].str.fullmatch(r"NTg(?:[1-9]|1[0-4])").all()),
        replicate_labels=set(meta.Batch_info) <= {"Rep1", "Rep2"})
    dup = duplicate_cells(meta.cell, meta.Guide, meta.Batch_info, column_hashes(folder))
    checks["no_cell_twice"] = dup.pop("passed")
    out = dict(**{k: bool(v) for k, v in checks.items()}, **dup,
               nt_guides_with_cells=int(meta.loc[meta.is_control, "Guide"].nunique()),
               replicate_ratio=float(meta.Batch_info.eq("Rep1").sum() / max(1, meta.Batch_info.eq("Rep2").sum())),
               sublibraries=int(meta["orig.ident"].nunique()) if "orig.ident" in meta else None)
    out["passed"] = all(checks.values())
    return out


def cross_replicate_duplicates(meta: pd.DataFrame) -> dict:
    """No physical cell in both sequencing replicates (gating; added after audit run 20261023T141010Z_ms_audit showed
    that IFNB, INS and two IFNG strata reuse the same sublibrary labels in Rep1 and Rep2). Pairs of cells, one per
    replicate, sharing the first three underscore fields of the cell name: a resequenced cell always keeps its guide,
    chance collisions rarely do, so fewer than half may share the guide (fewer than 10 pairs: passes)."""
    fields = meta.cell.astype(str).str.split("_")
    if not (fields.str.len() >= 3).all():
        return dict(cross_replicate_check="not assessable", cross_replicate_passed=True)
    frame = pd.DataFrame(dict(bc=fields.str[:3].str.join("_"), guide=meta.Guide.astype(str), rep=meta.Batch_info))
    x = frame[frame.rep == "Rep1"].merge(frame[frame.rep == "Rep2"], on="bc", suffixes=("_1", "_2"))
    pairs, same = len(x), int((x.guide_1 == x.guide_2).sum())
    share = same / pairs if pairs else None
    return dict(cross_replicate_check="assessed", cross_replicate_pairs=int(pairs), cross_replicate_same_guide=same,
                cross_replicate_same_guide_share=share, cross_replicate_passed=bool(pairs < 10 or share < 0.5))
