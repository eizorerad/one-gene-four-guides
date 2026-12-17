"""K562 common-direction envelope calibration (C2's second half; decision 203; consultation 209).

`prepare_with_controls` returns, beside everything `common_direction.prepare_data` returns, each target's NT cells in
the three control pools with their control-Guide labels. `verdicts` turns `compare_models`' outputs into the claim's two
forms - V2, observed E above the highest upper bound of the 20 split ranges in all 20 splits with all 20 available, and
V2*, V2 with |median same-gap| < 0.015 - exactly as `scripts/nb11/code.py` defines them for the `original_norms`
scenario. Nothing here generates outer data yet; that waits for the frozen design.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .common_direction import LABELS, Settings
from .io import load_cells, load_counts_csc, load_genes, load_yaml, read_gmt

ENVELOPE_SPLITS, SAME_GAP_ABS = 20, 0.015


def prepare_with_controls(root: Path, targets, cfg: Settings):
    """`common_direction.prepare_data`, line for line, plus each target's NT cells: their target-excluded z in the three
    pools and their control-Guide labels (`d["nt"]`) - what the outer model of the envelope calibration resamples.
    `prepare_data` itself is unchanged; the reproduction run checks that every shared field is identical."""
    source = root / "data/interim/K562_Day14_CRISPRi"
    metadata = load_cells(source)
    genes = load_genes(source)["gene"]
    cohort = load_yaml(root / "config/cohort.yml")["genes"]
    panel = sorted(cohort)
    if not set(targets) <= set(panel):
        raise ValueError("Requested targets outside the fixed four-guide cohort.")
    for target in targets:
        observed = metadata.loc[metadata.target == target].groupby("Guide").size().to_dict()
        expected = {g["guide_id"]: g["cells_published"] for g in cohort[target]["guides"]}
        if observed != expected:
            raise ValueError(f"Guide identities/coverage changed for {target}.")
    pool_all = pd.Series("perturbation", index=metadata.index)
    for k, (_, group) in enumerate(metadata.loc[metadata.is_control].groupby("Guide", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, k]))
        for name, ix in zip(["calibration", "construction", "evaluation"],
                            np.array_split(rng.permutation(group.index), 3)):
            pool_all.loc[ix] = name
    selected = (metadata.is_control | metadata.target.isin(targets)).to_numpy()
    meta = metadata.loc[selected].reset_index(drop=True)
    pool = pool_all.loc[selected].reset_index(drop=True)
    cal, con, eva = [np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation")]
    assert len(set(cal) | set(con) | set(eva)) == meta.is_control.sum()
    all_counts = load_counts_csc(source)
    X = all_counts[:, selected].T.tocsr()
    del all_counts
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts.to_numpy())
    hallmark = {p: set(gs) for p, gs in read_gmt(root / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt").items()}
    wanted = set.union(*hallmark.values()) | set(targets)
    gene_indices = np.flatnonzero(genes.isin(wanted))
    symbols = pd.Index(genes.iloc[gene_indices])
    X = X[:, gene_indices]
    detection = np.asarray(X[cal].getnnz(axis=0)).ravel() / len(cal)
    measurable = detection >= cfg.detection_fraction
    Y = sparse.diags(10_000 / meta.total_counts.to_numpy()) @ X.astype(np.float32)
    Y.data = np.log1p(Y.data)
    Y = Y.astype(np.float32).tocsr()
    del X
    names = sorted(hallmark)
    membership = np.array([[g in hallmark[p] and measurable[i] for p in names]
                           for i, g in enumerate(symbols)], dtype=np.float32)
    data, coverage, programme_rows, scales = {}, [], [], []
    for target in targets:
        members = membership.copy()
        members[symbols.get_loc(target)] = 0
        n = members.sum(axis=0)
        keep = n >= cfg.programme_min_genes
        scores = (Y @ sparse.csr_matrix(members[:, keep])).toarray() / n[keep]
        scale = scores[cal].std(axis=0, ddof=1)
        valid = np.isfinite(scale) & (scale > 0)
        if not valid.any():
            raise ValueError(f"No measurable programmes for {target}.")
        z = scores[:, valid] / scale[valid]
        retained = np.array(names)[keep][valid]
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
        rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
        d = {"target": target, "target_index": panel.index(target), "ids": ids,
             "cells": [meta.cell.iloc[r].to_numpy() for r in rows],
             "groups": [z[r].astype(np.float64) for r in rows], "names": retained,
             "cal": z[cal].mean(axis=0, dtype=np.float64),
             "build": z[con].mean(axis=0, dtype=np.float64),
             "eval": z[eva].mean(axis=0, dtype=np.float64), "scale": scale[valid],
             "nt": {name: dict(z=z[ix].astype(np.float64), guide=meta.Guide.to_numpy()[ix])
                    for name, ix in (("cal", cal), ("con", con), ("eva", eva))}}
        data[target] = d
        for i, g in enumerate(d["groups"]):
            fitting = int(np.floor(cfg.fit_fraction * len(g)))
            if fitting < 2 or len(g) - fitting < cfg.construction + cfg.reference:
                raise ValueError(f"Insufficient fitting/assessment cells: {target}/{LABELS[i]}.")
            coverage.append(dict(target=target, guide=LABELS[i], Guide=ids[i], total=len(g),
                                 fitting=fitting, assessment=len(g) - fitting))
        for name, count in zip(names, n):
            programme_rows.append(dict(target=target, programme=name, genes=int(count), retained=name in retained))
        scales.extend(dict(target=target, programme=p, scale=d["scale"][i], calibration=d["cal"][i],
                           construction=d["build"][i], evaluation=d["eval"][i]) for i, p in enumerate(retained))
    tables = {"coverage": pd.DataFrame(coverage), "programme_coverage": pd.DataFrame(programme_rows),
              "control_scales": pd.DataFrame(scales),
              "gene_detection": pd.DataFrame({"gene": symbols, "calibration_detection": detection, "measurable": measurable}),
              "control_pools": meta.loc[meta.is_control, ["cell", "Guide"]].assign(pool=pool.loc[meta.is_control].to_numpy())}
    audit = dict(source_cells=len(metadata), source_genes=len(genes), selected_cells=len(meta),
                 selected_genes=len(symbols), control_cells=int(meta.is_control.sum()),
                 control_pools={p: int((pool == p).sum()) for p in ("calibration", "construction", "evaluation")})
    return data, tables, audit



def verdicts(comparison, summary, splits=ENVELOPE_SPLITS, same_gap_abs=SAME_GAP_ABS):
    """Per target: the envelope count, availability, median same-gap (`original_norms`), V2 and V2*."""
    norms = comparison.loc[comparison.scenario == "original_norms"]
    env = norms.groupby("target").apply(lambda g: pd.Series({
        "envelope": int((g.observed_E > g.E_q95.max()).sum()), "available": int(g.status.eq("available").sum())}),
        include_groups=False)
    gap = summary.loc[summary.scenario == "original_norms"].set_index("target").same_gap_median.rename("same_gap")
    v = env.join(gap)
    complete = v.available == splits
    v["V2"] = complete & (v.envelope >= splits)
    v["V2_star"] = v.V2 & (v.same_gap.abs() < same_gap_abs)
    return v.reset_index()


# ---------------------------------------------------------------------------------------------------------------
# The outer generating model of design v2 §2 (docs/protocol/p4-c2-k562-envelope-calibration-v2.md). Not run on the
# K562 panel before that design is frozen; tested on toy data.

POOLS = (("cal", "cal"), ("con", "build"), ("eva", "eval"))       # (NT pool key, the prepared dictionary's mean key)


def generating_model(d):
    """One target's outer model, fitted on all its cells against ONE NT baseline: `mu` (mean z of all NT cells of the
    three pools), `fit_common`'s axis and signed amplitudes on `R_i = mean_i - mu`, the original norms, identification,
    and each guide's residual cells (centred on the guide's own mean, scaled by sqrt(n / (n - 1)))."""
    nt = np.vstack([d["nt"][k]["z"] for k, _ in POOLS])
    mu = nt.mean(axis=0)
    R = np.vstack([g.mean(axis=0) - mu for g in d["groups"]])
    _, s, vh = np.linalg.svd(R, full_matrices=False)
    axis = vh[0] * (1 if vh[0] @ R.mean(axis=0) >= 0 else -1)
    identified = bool(s[0] > 1e-12 and s[0] > s[1] * (1 + 1e-8))
    residuals = [(g - g.mean(axis=0)) * np.sqrt(len(g) / (len(g) - 1)) for g in d["groups"]]
    return dict(mu=mu, axis=axis, amplitudes=R @ axis, norms=np.linalg.norm(R, axis=1), identified=identified,
                residuals=residuals, nt=nt)


def control_indices(rng, d):
    """For every pool k and control Guide h, n_kh indices drawn with replacement from ALL NT cells of Guide h (the
    three pools together), into the stacked NT cells of `generating_model`; the NT cells and their labels are the same
    for every target, so one draw serves the whole panel."""
    labels = np.concatenate([d["nt"][k]["guide"] for k, _ in POOLS])
    pool_of = np.concatenate([np.full(len(d["nt"][k]["guide"]), k) for k, _ in POOLS])
    out = {}
    for k, _ in POOLS:
        idx = []
        for h in sorted(set(labels)):
            n_kh = int(((pool_of == k) & (labels == h)).sum())
            idx.append(rng.choice(np.flatnonzero(labels == h), size=n_kh, replace=True))
        out[k] = np.concatenate(idx)
    return out


def outer_dataset(d, model, indices, rng, strengths="fitted"):
    """One target's outer dataset: guide cells = mu + strength_i * axis + resampled residual cells (real counts); the
    three control means from the shared control indices. `strengths`: "fitted" (signed amplitudes; primary) or "norms"
    (original norms along the oriented axis; sensitivity S1). An unidentified axis generates every guide at mu."""
    a = model["amplitudes"] if strengths == "fitted" else model["norms"]
    if strengths not in ("fitted", "norms"):
        raise ValueError(strengths)
    groups = []
    for i, res in enumerate(model["residuals"]):
        mean = model["mu"] + (a[i] * model["axis"] if model["identified"] else 0.0)
        groups.append(mean + res[rng.integers(0, len(res), size=len(res))])
    out = dict(d, groups=groups)
    for k, key in POOLS:
        out[key] = model["nt"][indices[k]].mean(axis=0)
    return out
