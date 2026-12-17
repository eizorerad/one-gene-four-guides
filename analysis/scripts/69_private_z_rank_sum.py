"""Notebook 01.5's private decreases under a calibrated test (post hoc, decision 032).

Notebook 01.5 (run 20260927T202534Z_notebook01_5, cells 4 and 18) compares each guide's cells with the pooled cells of
its three sibling guides, gene by gene over all genes detected in >= 5 % of control cells, with a Welch z on log1p
CP10k, and calls z < -5 a private decrease. Notebook 01.6b (decision 031) found that this statistic invents decreases
of rare genes on control cells when a group has few cells. This script

1. reproduces 01.5's Welch z exactly (asserted against the saved counts, z values and site-enrichment table);
2. repeats the same comparisons with the two-sided Wilcoxon rank-sum test of `ogfg.guide_response`
   (`SortedReference` of the sibling cells, `rank_sum`); a private decrease is rank-sum z < -5, i.e. two-sided
   p < 5.7e-7 in the decreasing direction (the p of 01.5's threshold), or BH q < 0.05 within the guide;
3. runs both statistics on random control-cell groups of each guide's size against pooled control cells of the size
   of its siblings (R draws per guide): the false-decrease rate per guide size;
4. recomputes 01.5's site enrichment (share of private decreases by the best promoter site of the guide: 0-2 /
   3 mismatches / no site <= 3) and the two numbers that reports/report.md quotes. 01.5's site table names genes as
   GENCODE v32 does (only HSPB11 was renamed to IFT25), so a few genes the matrix names differently fell into "no
   site"; the enrichment is given with 01.5's names (asserted reproduction) and with names matched to the matrix
   (renamed genes, and lncRNAs the matrix names by their Ensembl ID).

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
        python scripts/69_private_z_rank_sum.py
"""
from datetime import datetime, timezone
import argparse
import gc
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse, stats

from ogfg.guide_response import SortedReference, bh_log10, cp10k, rank_sum, two_sided_log10p

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
NB015 = ROOT / "results/runs/20260927T202534Z_notebook01_5"
GTF = ROOT / "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
DECISION = "docs/decisions/032-private-decreases-rank-sum.md"
RENAMED = {"HSPB11": "IFT25", "ARNTL": "BMAL1", "FAM49B": "CYRIB", "SMIM11A": "SMIM11"}   # GENCODE v32 -> matrix
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
SEED = 20260908          # notebook 01 / 01.5 seed
NULL_TAG = 1505          # null draw seeds: [SEED, gene number, guide number, NULL_TAG, draw]
Z_CUT = 5.0              # 01.5 threshold z < -5
P_CUT = 2 * stats.norm.sf(Z_CUT)   # the same threshold as a two-sided p: 5.73e-7
LOG10_Q_CUT = np.log10(0.05)
SMALL = 350              # decision 031: guides below about 350 cells
SITE_BINS, SITE_LABELS = [-1, 2, 3, 99], ["0–2 mismatches", "3 mismatches", "no site ≤ 3"]
COTL1_G2 = "COTL1_CGGCGGGGATGGGAGCGCGG"
STATE = {}               # read-only arrays shared with forked workers


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked(paths):
    """sha256 of every input; must equal an existing .sha256 sibling."""
    out = {}
    for path in paths:
        digest = sha256(path)
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        out[str(path.relative_to(ROOT))] = digest
    return out


def normalise(counts, totals):
    """Notebook 01.5 (= 01): log1p(10^4 * x / total over all genes), float32."""
    out = (sparse.diags(10_000 / np.asarray(totals, dtype=float)) @ counts.astype(np.float32)).tocsr()
    out.data = np.log1p(out.data)
    return out.astype(np.float32)


def welch_log10q(z):
    """BH q (log10) of a Welch z; an undefined z (zero SE) counts as p = 1."""
    return bh_log10(two_sided_log10p(np.where(np.isfinite(z), z, 0.0)))


def welch_population(values, rows, reference_rows, cols):
    """01.5's statistic in float64: Welch z on log1p CP10k with population (ddof = 0) variances."""
    def moments(r):
        block = values[r][:, cols].astype(np.float64)
        mean = np.asarray(block.mean(axis=0)).ravel()
        square = np.asarray(block.multiply(block).mean(axis=0)).ravel()
        return mean, square - mean ** 2, len(r)

    m1, v1, n1 = moments(rows)
    m2, v2, n2 = moments(reference_rows)
    se = np.sqrt(np.maximum(v1, 0) / n1 + np.maximum(v2, 0) / n2)
    z = np.full_like(m1, np.nan)
    ok = se > 0
    z[ok] = (m1[ok] - m2[ok]) / se[ok]
    return z


def counts(z, log10q, prefix):
    q = log10q < LOG10_Q_CUT
    return {f"{prefix}_z_below_-4": int(np.sum(z < -4)), f"{prefix}_z_below_-5": int(np.sum(z < -Z_CUT)),
            f"{prefix}_z_below_-8": int(np.sum(z < -8)), f"{prefix}_z_above_5": int(np.sum(z > Z_CUT)),
            f"{prefix}_bh_down": int(np.sum(q & (z < 0))), f"{prefix}_bh_up": int(np.sum(q & (z > 0))),
            f"{prefix}_min_z": float(np.nanmin(z))}


def compare(task):
    """One comparison in a worker: a real guide against its siblings, or a null draw of control cells."""
    kind, guide, draw = task
    s = STATE
    cols = s["cols"][guide]
    if kind == "real":
        rows, reference_rows = s["rows"][guide], s["sibling_rows"][guide]
    else:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, s["gene_no"][guide], s["guide_no"][guide],
                                                            NULL_TAG, draw]))
        order = rng.permutation(s["control_rows"])
        n_k, n_s = len(s["rows"][guide]), len(s["sibling_rows"][guide])
        rows, reference_rows = np.sort(order[:n_k]), np.sort(order[n_k:n_k + n_s])
    reference = SortedReference(s["V"], reference_rows, cols)
    rs = rank_sum(s["V"], rows, reference)
    del reference
    wz = welch_population(s["L"], rows, reference_rows, cols)
    if kind == "real":
        keep = ["z", "log10p", "log10q", "detected", "detected_reference"]
        return kind, guide, draw, {**{k: rs[k] for k in keep}, "welch_float64": wz}
    row = {"n_genes": len(cols), "group_cells": len(rows), "reference_cells": len(reference_rows)}
    row.update(counts(wz, welch_log10q(wz), "welch"))
    row.update(counts(rs["z"], rs["log10q"], "ranksum"))
    return kind, guide, draw, row


def load():
    meta = pd.read_csv(DATA / "cells.csv")
    genes = pd.read_csv(DATA / "genes_all.csv")["gene"]
    indices = np.memmap(DATA / "counts_csc_i.int32.bin", dtype="<i4", mode="r")
    values = np.memmap(DATA / "counts_csc_x.int32.bin", dtype="<i4", mode="r")
    indptr = np.fromfile(DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int32)
    X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))
    assert np.allclose(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts)
    return meta, genes, X


def reproduce_015(meta, genes, X):
    """Cells 3, 4 and 18 of notebook 01.5, restricted to the genes the private z uses (bit-identical per gene)."""
    coverage = (meta.loc[~meta.is_control].groupby(["target", "Guide"]).size().rename("cells").reset_index())
    panel = coverage.groupby("target").agg(guides=("Guide", "size"))
    panel_genes = panel.index[panel.guides == 4].tolist()
    assert len(panel_genes) == 16
    groups = pd.Series(np.where(meta.is_control, "CONTROL", meta.Guide), index=meta.index)
    group_names = pd.Index(sorted(groups.unique()))
    indicator = sparse.csr_matrix((np.ones(len(meta), np.float32), (group_names.get_indexer(groups),
                                                                      np.arange(len(meta)))),
                                  shape=(len(group_names), len(meta)))
    group_n = np.asarray(indicator.sum(axis=1)).ravel()
    control_rows = np.flatnonzero(meta.is_control.to_numpy())
    Xc = X[control_rows]
    assert (Xc.data != 0).all(), "explicit zeros among control cells"
    stored = np.bincount(Xc.indices, minlength=X.shape[1]).astype(np.float32)
    control_detect = stored / group_n[group_names.get_loc("CONTROL")]
    del Xc
    expressed = np.flatnonzero(control_detect >= 0.05)
    symbols = genes.iloc[expressed].reset_index(drop=True)
    Xe = X[:, expressed]
    L = normalise(Xe, meta.total_counts.to_numpy())
    gene_mean = (indicator @ L).toarray() / group_n[:, None]
    square = L.copy()
    square.data **= 2
    gene_sq = (indicator @ square).toarray() / group_n[:, None]
    del square
    V = cp10k(Xe, meta.total_counts.to_numpy())
    del Xe
    gc.collect()

    def private_z(guide):
        target = guide.split("_")[0]
        siblings = [g for g in coverage.Guide[coverage.target == target] if g != guide]
        k = group_names.get_loc(guide)
        s = group_names.get_indexer(siblings)
        n_s = group_n[s].sum()
        mean_s = (gene_mean[s] * group_n[s, None]).sum(axis=0) / n_s
        var_s = (gene_sq[s] * group_n[s, None]).sum(axis=0) / n_s - mean_s ** 2
        var_k = gene_sq[k] - gene_mean[k] ** 2
        se = np.sqrt(var_k / group_n[k] + var_s / n_s)
        z = pd.Series((gene_mean[k] - mean_s) / np.where(se > 0, se, np.nan), index=symbols.to_numpy())
        return z.drop(target, errors="ignore"), siblings

    with np.errstate(invalid="ignore"):
        private = {g: private_z(g) for g in coverage.Guide[coverage.target.isin(panel_genes)]}
    return dict(coverage=coverage, panel_genes=panel_genes, symbols=symbols, expressed=expressed, L=L, V=V,
                private=private, control_rows=control_rows, group_n=group_n, group_names=group_names)


def v32_gene_ids(path):
    """GENCODE v32 gene name -> Ensembl gene id without version (first gene of a name)."""
    ids = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 9)
            if fields[2] == "gene":
                ids.setdefault(re.search(r'gene_name "([^"]+)"', fields[8]).group(1),
                               re.search(r'gene_id "([^".]+)', fields[8]).group(1))
    return ids


def matrix_site_names(best, matrix_genes, ids):
    """01.5's site table with gene names as the matrix uses them: renamed genes, then Ensembl ids of unnamed genes."""
    present = set(matrix_genes)

    def name(gene):
        if gene in present:
            return gene
        if RENAMED.get(gene) in present:
            return RENAMED[gene]
        return ids.get(gene) if ids.get(gene) in present else gene

    fixed = best.assign(gene=best.gene.map(name))
    missing = sorted(set(best.gene) - present)
    summary = {"site_genes": int(best.gene.nunique()), "absent_from_matrix": len(missing),
               "renamed": sorted(g for g in missing if RENAMED.get(g) in present),
               "by_ensembl_id": int(sum(g not in RENAMED and ids.get(g) in present for g in missing)),
               "still_absent": int(sum(name(g) not in present for g in missing))}
    return fixed, summary


def site_class(best, guide, gene_index):
    mm = best.loc[best.Guide == guide].groupby("gene").mismatches.min()
    return pd.cut(mm.reindex(gene_index).fillna(9), SITE_BINS, labels=SITE_LABELS)


def enrichment(long, column="site"):
    def shares(f):
        q = (f.rs_log10q < LOG10_Q_CUT) & (f.rs_z < 0)
        qw = (f.welch_log10q < LOG10_Q_CUT) & (f.welch_z < 0)
        out = {"gene_guide_pairs": len(f)}
        for name, mask in [("welch_z_below_-4", f.welch_z < -4), ("welch_z_below_-5", f.welch_z < -5),
                           ("welch_z_below_-8", f.welch_z < -8), ("welch_bh_down", qw),
                           ("ranksum_z_below_-4", f.rs_z < -4), ("ranksum_z_below_-5", f.rs_z < -5),
                           ("ranksum_z_below_-8", f.rs_z < -8), ("ranksum_bh_down", q)]:
            out[name] = int(mask.sum())
            out[f"share_{name}"] = float(mask.mean())
        out["median_welch_z"] = float(f.welch_z.median())
        out["median_ranksum_z"] = float(f.rs_z.median())
        return pd.Series(out)
    return long.groupby(column, observed=True)[["welch_z", "welch_log10q", "rs_z", "rs_log10q"]].apply(shares)


def scipy_check(V, rows, reference_rows, col, log10p):
    x = V[rows][:, [col]].toarray().ravel()
    y = V[reference_rows][:, [col]].toarray().ravel()
    p = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic", use_continuity=True).pvalue
    return abs(np.log10(p) - log10p) if p > 0 else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=5, help="null draws per guide")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside an active Slurm allocation.")
    if any(os.environ.get(k) != "1" for k in THREADS):
        raise RuntimeError("Set all four numerical-library thread limits to 1.")
    t0, started = time.monotonic(), datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_private_z_rank_sum"
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "scripts", "src",
                                          "config", "tests", "envs"], cwd=ROOT, text=True).strip())
    inputs = [DATA / n for n in ["cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
                                 "counts_csc_x.int32.bin"]]
    inputs += [NB015 / f"{n}.csv" for n in ["per_guide_private", "strong_private_decreases", "private_site_enrichment",
                                            "promoter_sites_le3mm"]]
    inputs += [GTF, ROOT / "src/ogfg/guide_response.py", Path(__file__).resolve(), ROOT / "envs/lock-2026-09-08.txt"]
    checksums = checked(inputs)
    print(f"RUN {run_id}; {len(checksums)} inputs checked; commit {commit[:7]}", flush=True)

    meta, genes, X = load()
    r = reproduce_015(meta, genes, X)
    del X
    gc.collect()
    coverage, private, symbols = r["coverage"], r["private"], r["symbols"]
    saved = pd.read_csv(NB015 / "per_guide_private.csv", index_col=0)
    strong_saved = pd.read_csv(NB015 / "strong_private_decreases.csv", index_col=0)
    enrich_saved = pd.read_csv(NB015 / "private_site_enrichment.csv", index_col=0)
    best = pd.read_csv(NB015 / "promoter_sites_le3mm.csv", index_col=0)
    best_fixed, name_fix = matrix_site_names(best, genes, v32_gene_ids(GTF))

    # 1. 01.5's Welch z reproduced exactly
    welch_counts = pd.Series({g: int((z < -5).sum()) for g, (z, _) in private.items()})
    assert set(welch_counts.index) == set(saved.index) and len(saved) == 64
    assert (welch_counts.reindex(saved.index) == saved["private_decreases_z_below_-5"]).all()
    strong_now = np.array([private[g][0][gene] for g, gene in zip(strong_saved.Guide, strong_saved.gene)], dtype=float)
    strong_max_diff = float(np.max(np.abs(strong_now - strong_saved.z.to_numpy())))
    assert strong_max_diff < 1e-4, strong_max_diff
    assert sum(int((z < -8).sum()) for z, _ in private.values()) == len(strong_saved)

    labels, gene_no, guide_no, rows, sibling_rows, cols = {}, {}, {}, {}, {}, {}
    guide_arr = meta.Guide.to_numpy()
    for t, target in enumerate(r["panel_genes"], start=1):
        for i, g in enumerate(sorted(coverage.Guide[coverage.target == target]), start=1):
            labels[g], gene_no[g], guide_no[g] = f"g{i}", t, i
            rows[g] = np.flatnonzero(guide_arr == g)
            sibling_rows[g] = np.flatnonzero(np.isin(guide_arr, private[g][1]))
            cols[g] = np.flatnonzero(symbols.to_numpy() != target)
            assert len(rows[g]) == r["group_n"][r["group_names"].get_loc(g)]
            assert (symbols.iloc[cols[g]].to_numpy() == private[g][0].index.to_numpy()).all()
            assert len(rows[g]) + len(sibling_rows[g]) <= len(r["control_rows"])
    assert all(saved.loc[g, "guide"] == labels[g] for g in saved.index)

    # 2-3. rank-sum on the real comparisons and both statistics on null draws, in forked workers
    STATE.update(V=r["V"], L=r["L"], cols=cols, rows=rows, sibling_rows=sibling_rows, gene_no=gene_no,
                 guide_no=guide_no, control_rows=r["control_rows"])
    by_size = sorted(rows, key=lambda g: -len(sibling_rows[g]))
    tasks = [("real", g, -1) for g in by_size] + [("null", g, d) for d in range(args.draws) for g in by_size]
    real, null_rows = {}, []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for n, (kind, guide, draw, result) in enumerate(pool.imap_unordered(compare, tasks), start=1):
            if kind == "real":
                real[guide] = result
            else:
                null_rows.append({"Guide": guide, "target": guide.split("_")[0], "guide": labels[guide],
                                  "draw": draw, **result})
            if n % 32 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} comparisons, {time.monotonic() - t0:.0f} s", flush=True)

    # long table: every guide x gene pair of 01.5's private z
    parts = []
    for g, (z, _) in private.items():
        res = real[g]
        parts.append(pd.DataFrame({
            "Guide": g, "target": g.split("_")[0], "guide": labels[g], "gene": z.index, "welch_z": z.to_numpy(dtype=float),
            "welch_log10q": welch_log10q(z.to_numpy(dtype=float)), "welch_z_float64": res["welch_float64"],
            "rs_z": res["z"], "rs_log10p": res["log10p"], "rs_log10q": res["log10q"],
            "detected_guide": res["detected"], "detected_siblings": res["detected_reference"],
            "site": site_class(best_fixed, g, z.index).to_numpy(),
            "site_nb015": site_class(best, g, z.index).to_numpy()}))
    long = pd.concat(parts, ignore_index=True)
    for column in ["site", "site_nb015"]:
        long[column] = pd.Categorical(long[column], categories=SITE_LABELS)
    moved = long.loc[long.site != long.site_nb015, ["Guide", "gene", "site_nb015", "site", "welch_z", "rs_z"]]
    name_fix["tested_pairs_moved"] = [{k: (str(v) if k.startswith("site") else v) for k, v in row.items()}
                                      for row in moved.to_dict("records")]
    finite = np.isfinite(long.welch_z)
    welch64_max_diff = float(np.max(np.abs(long.welch_z[finite] - long.welch_z_float64[finite])))
    welch64_count_diff = int(((long.welch_z_float64 < -5) != (long.welch_z < -5)).sum())

    # site enrichment: with 01.5's names the Welch columns must equal the saved 01.5 table
    enrich_nb015 = enrichment(long, "site_nb015")
    assert (enrich_nb015.gene_guide_pairs.to_numpy() == enrich_saved.gene_guide_pairs.to_numpy()).all()
    assert np.allclose(enrich_nb015["share_welch_z_below_-4"], enrich_saved.share_z_below_4, atol=1e-12)
    assert np.allclose(enrich_nb015["share_welch_z_below_-8"], enrich_saved.share_z_below_8, atol=1e-12)
    enrich = enrichment(long, "site")

    # rank-sum against scipy for a few pairs
    rng = np.random.default_rng(np.random.SeedSequence([SEED, NULL_TAG, 99]))
    checks = []
    for g in [COTL1_G2, *rng.choice(sorted(rows), 4, replace=False)]:
        genes_g = list(dict.fromkeys(["TTLL12", "NR6A1"] if g == COTL1_G2 else [])) + \
            list(rng.choice(private[g][0].index.to_numpy(), 3, replace=False))
        for gene in genes_g:
            j = int(np.flatnonzero(private[g][0].index.to_numpy() == gene)[0])
            checks.append(scipy_check(r["V"], rows[g], sibling_rows[g], cols[g][j], real[g]["log10p"][j]))
    scipy_max_diff = float(np.nanmax(checks))
    assert scipy_max_diff < 1e-3, scipy_max_diff

    # per-guide comparison table
    null = pd.DataFrame(null_rows).sort_values(["target", "guide", "draw"]).reset_index(drop=True)
    table = []
    for g in sorted(rows, key=lambda g: (g.split("_")[0], labels[g])):
        f = long.loc[long.Guide == g]
        w, rs = f.welch_z < -5, f.rs_z < -5
        rs_bh = (f.rs_log10q < LOG10_Q_CUT) & (f.rs_z < 0)
        w_bh = (f.welch_log10q < LOG10_Q_CUT) & (f.welch_z < 0)
        nf = null.loc[null.Guide == g]
        only = f.loc[w & ~rs].sort_values("welch_z")
        table.append({
            "target": g.split("_")[0], "guide": labels[g], "Guide": g, "cells": len(rows[g]),
            "sibling_cells": len(sibling_rows[g]), "below_350_cells": len(rows[g]) < SMALL, "genes_tested": len(f),
            "welch_z_below_-5_nb015": int(saved.loc[g, "private_decreases_z_below_-5"]),
            "ranksum_z_below_-5": int(rs.sum()), "ranksum_bh_down": int(rs_bh.sum()),
            "change_z_below_-5": int(rs.sum()) - int(w.sum()),
            "welch_and_ranksum": int((w & rs).sum()), "welch_only": int((w & ~rs).sum()),
            "ranksum_only": int((rs & ~w).sum()), "welch_bh_down": int(w_bh.sum()),
            "welch_z_above_5": int((f.welch_z > 5).sum()), "ranksum_z_above_5": int((f.rs_z > 5).sum()),
            "null_draws": len(nf),
            "null_welch_z_below_-5_mean": nf["welch_z_below_-5"].mean(), "null_welch_z_below_-5_max": nf["welch_z_below_-5"].max(),
            "null_ranksum_z_below_-5_mean": nf["ranksum_z_below_-5"].mean(), "null_ranksum_z_below_-5_max": nf["ranksum_z_below_-5"].max(),
            "null_welch_bh_down_mean": nf.welch_bh_down.mean(), "null_ranksum_bh_down_mean": nf.ranksum_bh_down.mean(),
            "null_welch_min_z": nf.welch_min_z.min(), "null_ranksum_min_z": nf.ranksum_min_z.min(),
            "welch_only_genes": ", ".join(f"{x.gene} ({x.welch_z:.1f} / {x.rs_z:.1f}; det {x.detected_guide:.3f} vs "
                                          f"{x.detected_siblings:.3f})" for x in only.head(12).itertuples())})
    table = pd.DataFrame(table)

    bins = pd.cut(null.group_cells, [0, SMALL, 700, 1000, np.inf], right=False,
                  labels=["< 350", "350–699", "700–999", "≥ 1000"])
    null_by_size = null.groupby(bins, observed=True).agg(**{
        "guides": ("Guide", "nunique"), "draws": ("Guide", "size"), "cells_min": ("group_cells", "min"),
        "cells_max": ("group_cells", "max"),
        "welch_z_below_-5_mean": ("welch_z_below_-5", "mean"), "welch_z_below_-5_max": ("welch_z_below_-5", "max"),
        "ranksum_z_below_-5_mean": ("ranksum_z_below_-5", "mean"), "ranksum_z_below_-5_max": ("ranksum_z_below_-5", "max"),
        "welch_bh_down_mean": ("welch_bh_down", "mean"), "ranksum_bh_down_mean": ("ranksum_bh_down", "mean"),
        "welch_z_below_-4_sum": ("welch_z_below_-4", "sum"), "ranksum_z_below_-4_sum": ("ranksum_z_below_-4", "sum"),
        "welch_z_above_5_sum": ("welch_z_above_5", "sum"), "ranksum_z_above_5_sum": ("ranksum_z_above_5", "sum"),
        "genes_tested_sum": ("n_genes", "sum"), "welch_min_z": ("welch_min_z", "min"),
        "ranksum_min_z": ("ranksum_min_z", "min")})
    null_by_size["welch_pair_share_z_below_-4"] = null_by_size["welch_z_below_-4_sum"] / null_by_size.genes_tested_sum
    null_by_size["ranksum_pair_share_z_below_-4"] = null_by_size["ranksum_z_below_-4_sum"] / null_by_size.genes_tested_sum

    # the two numbers quoted by reports/report.md, Welch (01.5) against rank-sum
    cotl = long.loc[long.Guide == COTL1_G2].set_index("gene")
    down = lambda f, z, q: int(((f[q] < LOG10_Q_CUT) & (f[z] < 0)).sum())
    both = lambda a, b: (a, a, b, b)        # values that do not depend on site names
    report = [("COTL1 g2 private decreases", "count z < -5 (two-sided p < 5.7e-7, down)",
               *both(int((cotl.welch_z < -5).sum()), int((cotl.rs_z < -5).sum()))),
              ("COTL1 g2 private decreases", "count BH q < 0.05, down",
               *both(down(cotl, "welch_z", "welch_log10q"), down(cotl, "rs_z", "rs_log10q"))),
              ("COTL1 g2 private decreases", "count z < -5 in both tests",
               *both(int(((cotl.welch_z < -5) & (cotl.rs_z < -5)).sum()), int(((cotl.welch_z < -5) & (cotl.rs_z < -5)).sum())))]
    for gene in ["TTLL12", "NR6A1"]:
        x = cotl.loc[gene]
        report += [(f"COTL1 g2 {gene}", "z", *both(float(x.welch_z), float(x.rs_z))),
                   (f"COTL1 g2 {gene}", "log10 two-sided p",
                    *both(float(two_sided_log10p(np.array([x.welch_z]))[0]), float(x.rs_log10p)))]
    tables = [(enrich_nb015, "welch"), (enrich, "welch"), (enrich, "ranksum"), (enrich_nb015, "ranksum")]
    for site in SITE_LABELS:
        for test in ["z_below_-4", "z_below_-5", "z_below_-8", "bh_down"]:
            pairs = f"{int(enrich_nb015.loc[site, 'gene_guide_pairs'])} / {int(enrich.loc[site, 'gene_guide_pairs'])} pairs"
            report.append((f"site enrichment, {site}", f"share {test} ({pairs})",
                           *[float(t.loc[site, f"share_{k}_{test}"]) for t, k in tables]))
    for test in ["z_below_-4", "z_below_-5", "bh_down"]:
        report.append(("site enrichment, ratio 0–2 mismatches / no site", f"share {test}",
                       *[float(t.loc[SITE_LABELS[0], f"share_{k}_{test}"] / t.loc[SITE_LABELS[2], f"share_{k}_{test}"])
                         for t, k in tables]))
    report = pd.DataFrame(report, columns=["quote", "measure", "welch_nb015_names", "welch_matrix_names",
                                           "rank_sum_matrix_names", "rank_sum_nb015_names"])

    keep = (long.welch_z < -4) | (long.rs_z < -4) | ((long.rs_log10q < LOG10_Q_CUT) & (long.rs_z < 0))
    decreases = long.loc[keep].drop(columns="welch_z_float64").sort_values(["target", "guide", "rs_z"])
    cotl_detail = long.loc[(long.Guide == COTL1_G2) & ((long.welch_z < -5) | (long.rs_z < -5))].sort_values("rs_z")

    welch_all, rs_all = long.welch_z < -5, long.rs_z < -5
    small = long.Guide.map(lambda g: len(rows[g]) < SMALL)
    summary = {
        "welch_private_decreases_total": int(welch_all.sum()), "ranksum_private_decreases_total": int(rs_all.sum()),
        "welch_also_ranksum": int((welch_all & rs_all).sum()),
        "welch_also_ranksum_bh": int((welch_all & (long.rs_log10q < LOG10_Q_CUT) & (long.rs_z < 0)).sum()),
        "welch_below_350_cells": int((welch_all & small).sum()), "welch_below_350_also_ranksum": int((welch_all & rs_all & small).sum()),
        "strong_welch_z_below_-8": int((long.welch_z < -8).sum()),
        "strong_also_ranksum_z_below_-5": int(((long.welch_z < -8) & rs_all).sum()),
        "strong_also_ranksum_z_below_-8": int(((long.welch_z < -8) & (long.rs_z < -8)).sum()),
        "reproduction_strong_z_max_abs_diff": strong_max_diff, "welch_float64_vs_float32_max_abs_diff": welch64_max_diff,
        "welch_float64_vs_float32_threshold_disagreements": welch64_count_diff,
        "scipy_mannwhitneyu_max_abs_log10p_diff": scipy_max_diff, "scipy_pairs_checked": len(checks),
        "genes_universe": len(symbols), "p_threshold": P_CUT}
    print(json.dumps(summary, indent=1), flush=True)

    files = {"private_comparison_per_guide.csv": table, "private_site_enrichment_rank_sum.csv": enrich,
             "private_site_enrichment_nb015_names.csv": enrich_nb015,
             "report_numbers_check.csv": report, "null_per_draw.csv": null, "null_by_size.csv": null_by_size,
             "private_decreases_long.csv": decreases, "COTL1_g2_private.csv": cotl_detail}
    for name, frame in files.items():
        frame.to_csv(out / name, index=name.startswith("private_site_enrichment") or name == "null_by_size.csv")
    parameters = {"null_draws_per_guide": args.draws, "workers": args.workers, "seed": SEED, "null_seed_tag": NULL_TAG,
                  "null_seed_sequence": "[20260908, gene number (1-16, sorted panel), guide number (1-4, g1-g4), 1505, draw]",
                  "z_threshold": Z_CUT, "p_threshold": P_CUT, "bh_q": 0.05, "small_guide_cells": SMALL,
                  "control_cells": int(len(r["control_rows"])), "summary": summary, "site_names": name_fix}
    (out / "parameters.json").write_text(json.dumps(parameters, indent=2, ensure_ascii=False) + "\n")
    outputs = {}
    for path in sorted(out.iterdir()):
        if path.name.endswith(".sha256") or path.name == "manifest.json":
            continue
        assert path.stat().st_size < 5_000_000, path
        outputs[str(path.relative_to(ROOT))] = sha256(path)
        path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
    manifest = {
        "run_id": run_id, "analysis": "notebook 01.5 private decreases recomputed with the rank-sum test, control null",
        "decision": DECISION, "git_commit": commit,
        "git_tracked_changes_at_start": dirty,
        "untracked_inputs_at_start": sorted(p for p in checksums if p not in tracked),
        "inputs": checksums, "outputs": outputs, "parameters": parameters,
        "method": {"comparison": "each guide's cells vs the pooled cells of its three sibling guides (01.5 cell 18)",
                   "genes": "detected in >= 5% of all 15,188 control cells, target gene dropped (01.5 cell 4)",
                   "welch": "01.5 private z reproduced exactly (float32, population variances, log1p CP10k)",
                   "rank_sum": "ogfg.guide_response.SortedReference (sibling cells) + rank_sum on CP10k: two-sided, "
                               "normal approximation, continuity and zero-tie correction",
                   "private_decrease": "z < -5 (= two-sided p < 5.73e-7, decreasing) or BH q < 0.05 within guide, z < 0",
                   "null": "per guide and draw: random control cells of the guide's size vs disjoint random control "
                           "cells of the siblings' pooled size; Welch in float64 with the 01.5 formula, rank-sum as above",
                   "sites": "01.5 promoter_sites_le3mm.csv, best (minimum) mismatches per guide x gene; gene "
                            "names as in 01.5 (reproduction) and matched to the matrix (v32 renames ARNTL, FAM49B, "
                            "SMIM11A; v32 Ensembl id where the matrix names a gene by id)"},
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "python": sys.executable, "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__, "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(time.monotonic() - t0, 1),
        "peak_self_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out / "manifest.json.sha256").write_text(sha256(out / "manifest.json") + "  manifest.json\n")
    with (ROOT / "results/RUNS.md").open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 01.5 private decreases recomputed with the "
                     f"rank-sum test, with a control-cell null (decision 032); commit `{commit[:7]}` + untracked "
                     f"script, sha256 in the manifest.\n")
    print(f"COMPLETED {run_id}; {time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
