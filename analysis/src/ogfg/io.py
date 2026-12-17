"""Readers for the converted object (binary CSC from scripts/01_convert_rds.R), the Hallmark GMT, configs."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

REPO = Path(__file__).resolve().parents[2]
LUSTRE = Path(os.environ.get("LUSTRE_PROJECT", REPO))
INTERIM = LUSTRE / "data" / "interim" / "K562_Day14_CRISPRi"
PROCESSED = LUSTRE / "data" / "processed"
RAW = LUSTRE / "data" / "raw"
GMT_PATH = RAW / "msigdb" / "h.all.v2025.1.Hs.symbols.gmt"


def load_yaml(p: str | Path) -> dict:
    with open(p) as f:
        return yaml.safe_load(f)


def read_gmt(path: str | Path = GMT_PATH) -> dict[str, list[str]]:
    sets = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sets[parts[0]] = parts[2:]
    return sets


def load_cells(interim: Path = INTERIM) -> pd.DataFrame:
    """Cell metadata written by the conversion (one row per cell, in matrix column order)."""
    m = pd.read_csv(interim / "cells.csv")
    m["target"] = m["target"].astype(str)
    return m


def load_genes(interim: Path = INTERIM) -> pd.DataFrame:
    return pd.read_csv(interim / "genes_all.csv")


def load_counts_csc(interim: Path = INTERIM, genes_subset: np.ndarray | None = None) -> sp.csc_matrix:
    """genes x cells CSC counts, exactly the R dgCMatrix slots (i int32, p float64->int64, x int32).
    If genes_subset (row indices) is given, returns a CSR matrix restricted to those rows (memory-lean)."""
    i = np.fromfile(interim / "counts_csc_i.int32.bin", dtype=np.int32)
    p = np.fromfile(interim / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    x = np.fromfile(interim / "counts_csc_x.int32.bin", dtype=np.int32)
    n_genes = len(load_genes(interim))
    n_cells = len(p) - 1
    m = sp.csc_matrix((x, i, p), shape=(n_genes, n_cells))
    if genes_subset is not None:
        m = m.tocsr()[np.asarray(genes_subset)]
    return m


def cells_x_genes(m: sp.spmatrix) -> sp.csr_matrix:
    """Transpose to cells x genes CSR (the orientation used for scoring)."""
    return sp.csr_matrix(m.T)
