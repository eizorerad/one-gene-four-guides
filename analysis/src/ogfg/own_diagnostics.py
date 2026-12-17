"""Compact, lossless inputs for own-designation-depth-v1; no new response estimate.

Only frozen Hallmark scoring and row bookkeeping live here. Cached data contain
primary scores; the frozen depth residual can be reconstructed from calibration
rows and all-gene UMI totals without a second copy of the score matrices.
"""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import alt_representation as ar
from . import timecourse as tc
from .external_archives import copy_verified
from .io import load_cells, load_counts_csc, load_genes, read_gmt
from .manifest import sha256_file

EXPORT_FILES = ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin",
                "counts_csc_p.float64.bin", "counts_csc_x.int32.bin")
ROLES = ("calibration", "construction", "evaluation")


def verify_export(source, capture, expected):
    """Verify only the deterministic surviving/reconstructed export, no old mutation."""
    rows = []
    for name in EXPORT_FILES:
        key = f"data/interim/{capture}/{name}"
        observed = sha256_file(Path(source) / name)
        if observed != expected[key]:
            raise ValueError(f"Deterministic export differs: {capture}/{name}")
        rows.append(dict(capture=capture, filename=name, sha256=observed,
                         historical_sha256=expected[key], equal=True))
    return rows


def validate_payload(payload):
    """Reject anonymous, misaligned, overlapping, nonfinite or pickled inputs."""
    for key, value in payload.items():
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError(f"Array must be plain and pickle-free: {key}")
    names, ids = payload["names"], payload["guide_ids"]
    if names.ndim != 1 or len(np.unique(names)) != len(names) or len(names) < 1:
        raise ValueError("Programme names must be unique and nonempty")
    if ids.shape != (4,) or len(np.unique(ids)) != 4 or list(ids) != sorted(ids):
        raise ValueError("Four sorted unique guide IDs required")
    p, all_cells, all_rows = len(names), [], []
    for prefix in [f"g{i}" for i in range(4)] + list(ROLES):
        z, cells, rows = [payload[prefix + "_" + key] for key in ("z", "cells", "source_rows")]
        umi, cp = [payload[prefix + "_" + key] for key in ("umi", "target_cp10k")]
        if z.shape != (len(cells), p) or rows.shape != cells.shape or len(cells) < 1:
            raise ValueError(f"Score/identity alignment failed: {prefix}")
        if umi.shape != cells.shape or cp.shape != cells.shape:
            raise ValueError(f"Predictor alignment failed: {prefix}")
        if not np.isfinite(z).all() or not np.isfinite(cp).all() or (cp < 0).any():
            raise ValueError(f"Nonfinite/negative input: {prefix}")
        if not np.isfinite(umi).all() or (umi <= 0).any() or not np.issubdtype(umi.dtype, np.integer):
            raise ValueError(f"Positive integer all-gene UMI required: {prefix}")
        if not np.issubdtype(rows.dtype, np.integer) or (rows < 0).any() or not np.all(np.diff(rows) > 0):
            raise ValueError(f"Original source order lost: {prefix}")
        if prefix in ROLES:
            control = payload[prefix + "_control_guides"]
            if control.shape != cells.shape or not all("CONTROL" in x for x in control):
                raise ValueError(f"Control guide identity lost: {prefix}")
        all_cells.extend(cells.tolist())
        all_rows.extend(rows.tolist())
    if len(all_cells) != len(set(all_cells)) or len(all_rows) != len(set(all_rows)):
        raise ValueError("Cell or source-row overlap between guide/control groups")
    if any("CONTROL" in x for x in ids):
        raise ValueError("A guide group is labelled as a control")
    return True


def write_cache(destination, payload):
    """Build on local disk, round-trip every array, then bounded verified publication."""
    validate_payload(payload)
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix="ogfg_own_cache_", dir="/tmp") as temporary:
        local = Path(temporary) / destination.name
        np.savez_compressed(local, **payload)
        with np.load(local, allow_pickle=False) as saved:
            if set(saved.files) != set(payload):
                raise ValueError("Cache array inventory changed")
            for key, original in payload.items():
                if not np.array_equal(saved[key], original):
                    raise ValueError(f"Cache round-trip differs: {key}")
        record = copy_verified(local, destination)
    destination.with_name(destination.name + ".sha256").write_text(
        record["sha256"] + "  " + destination.name + "\n")
    with np.load(destination, allow_pickle=False) as saved:
        validate_payload({key: saved[key] for key in saved.files})
    return record


def load_cache(path, expected_hash=None):
    path = Path(path)
    digest = sha256_file(path)
    if digest != path.with_name(path.name + ".sha256").read_text().split()[0]:
        raise ValueError(f"Cache checksum mismatch: {path}")
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Cache index mismatch: {path}")
    with np.load(path, allow_pickle=False) as saved:
        payload = {key: saved[key] for key in saved.files}
    validate_payload(payload)
    return payload


def prepare_export(source, capture, cohort, gmt, destination, minimum=200):
    """Exactly the primary `33_run_timecourse.prepare` score path, with row caches.

    Yielding one target at a time bounds memory and the number of persistent
    files. Targets below the old decomposition budget retain an index row.
    """
    meta_all, genes = load_cells(Path(source)), pd.Index(load_genes(Path(source)).gene)
    panel = sorted(cohort)
    cohort_table = tc.cohort_table(cohort)
    matched = tc.match_cohort(meta_all.Guide, cohort_table)
    targets = panel if capture == "K562_Day14_CRISPRi" else [t for t in panel if t != "COTL1"]
    keep = (meta_all.is_control | meta_all.Guide.isin(matched.loc[matched.target.isin(targets), "label"])).to_numpy()
    source_rows = np.flatnonzero(keep)
    meta = meta_all.loc[keep].reset_index(drop=True)
    if not meta.cell.is_unique or genes.has_duplicates:
        raise ValueError("Nonunique cell/gene identifiers")
    all_counts = load_counts_csc(Path(source))
    X = all_counts[:, source_rows].T.tocsr()
    del all_counts
    totals = meta.total_counts.to_numpy()
    if not np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals):
        raise ValueError("All-gene UMI totals do not match the original count matrix")
    roles = ar.control_pools(meta)
    rows_of_role = {name: np.flatnonzero(roles == name) for name in ROLES}
    cal = rows_of_role["calibration"]
    hallmark = {p: set(members) for p, members in read_gmt(gmt).items()}
    gene_indices = np.flatnonzero(genes.isin(set.union(*hallmark.values()) | set(panel)))
    symbols = pd.Index(genes[gene_indices])
    X = X[:, gene_indices]
    target_columns = {target: symbols.get_loc(target) if target in symbols else None for target in targets}
    target_counts = {target: np.asarray(X[:, col].toarray()).ravel() if col is not None else np.zeros(len(meta))
                     for target, col in target_columns.items()}
    usable = ar.measurable(X, cal, 0.01)
    Y = ar.log_normalise(X, totals)
    del X
    members, programme_names = ar.membership_matrix(hallmark, symbols, usable)
    destination = Path(destination)
    for target in panel:
        row = dict(capture=capture, target=target, target_index=panel.index(target),
                   available=False, reason="", cache_path="", cache_sha256="", cache_bytes=0,
                   programmes=0, smallest_guide=0)
        if target not in targets:
            row["reason"] = "COTL1 line-ambiguous guide: original capture exclusion"
            yield row
            continue
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
        guide_rows = [np.flatnonzero(meta.Guide.to_numpy() == gid) for gid in ids]
        if len(ids) != 4 or ids != cohort_table.loc[cohort_table.target == target, "guide_id"].tolist():
            raise ValueError(f"Guide identity changed: {capture}/{target}")
        row["smallest_guide"] = min(map(len, guide_rows))
        if row["smallest_guide"] < minimum:
            row["reason"] = "below original 200-cell decomposition coverage"
            yield row
            continue
        z, mask = ar.set_scores(Y, members, target_columns[target], cal, 10)
        payload = dict(target=np.asarray(target), capture=np.asarray(capture),
                       target_in_genes=np.asarray(target_columns[target] is not None),
                       target_index=np.asarray(panel.index(target)), names=np.asarray(programme_names, dtype=str)[mask],
                       guide_ids=np.asarray(ids, dtype=str))
        cp10k = 1e4 * target_counts[target] / totals
        for prefix, rows in [*[(f"g{i}", rows) for i, rows in enumerate(guide_rows)], *rows_of_role.items()]:
            payload.update({prefix + "_z": np.asarray(z[rows], dtype=np.float64),
                            prefix + "_cells": meta.cell.to_numpy(dtype=str)[rows],
                            prefix + "_source_rows": source_rows[rows].astype(np.int64),
                            prefix + "_umi": totals[rows].astype(np.int64),
                            prefix + "_target_cp10k": np.asarray(cp10k[rows], dtype=np.float64)})
            if prefix in ROLES:
                payload[prefix + "_control_guides"] = meta.Guide.to_numpy(dtype=str)[rows]
        path = destination / f"{capture}_{panel.index(target):02d}_{target}.npz"
        saved = write_cache(path, payload)
        row.update(available=True, cache_path=str(path), cache_sha256=saved["sha256"],
                   cache_bytes=saved["bytes"], programmes=int(mask.sum()))
        yield row
