"""Protocol timecourse-replication-v1: the unchanged criterion, the knockdown measures and the claim quantities of one capture.

    python scripts/33_run_timecourse.py --capture K562_Day14_CRISPRi --workers 4    # the Day-14 bridge, 16 targets
    python scripts/33_run_timecourse.py --capture K562_Day14_mock_mixed --workers 4 # diagnostic: both lines' controls
    python scripts/33_run_timecourse.py --capture K562_Day7 --workers 4             # a combined capture, 15 targets

Every capture is analysed against its own controls with the frozen code: Hallmark-50 scores (`alt_representation`),
part 1, the common-direction model, the equal-budget transfer and its decomposition, notebook 01.6's knockdown
estimator, notebook 01.5's depth offsets and `private_z`. The Day-14 run must reproduce the saved notebook-01, 01.5,
01.6, panel_v1, guide_transfer_v1 and part-2 tables before any combined capture is analysed.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar
from ogfg import guide_context as gc
from ogfg import timecourse as tc
from ogfg import verdict_matrix as vm
from ogfg.common_direction import LABELS, Settings, compare_models, run_target as model_target
from ogfg.guide_transfer import run_target as transfer_target, summaries as transfer_summaries
from ogfg.io import load_counts_csc, load_yaml, read_gmt
from ogfg.run_record import RunRecord, verify_manifest, write_json

SEED, N_BOOT, MIN_DETECTION, EXPRESSED = 20260908, 2000, 0.10, 0.05
Q_THRESHOLD = 0.05 / 16
DAY14, KO14, MOCK = "K562_Day14_CRISPRi", "K562_Day14_CRISPRko", "K562_Day14_mock_mixed"
COMBINED = ("K562_Day4", "K562_Day7", "K562_Day10", "A549_Day7")
GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
SAME_SITE = "results/runs/20260929T215332Z_notebook01_6/same_site_pairs.csv"
PRIVATE_GENES = ("TTLL12", "NR6A1")
REFERENCES = {"part1": "results/runs/20260909T062126Z_notebook01/panel_overview.csv",
              "model": "results/runs/20260909T125657Z_panel_v1/comparison.csv",
              "transfer": "results/runs/20260909T151137Z_guide_transfer_v1/summary.csv",
              "decomposition": "results/runs/20260909T151137Z_guide_transfer_v1/decomposition.csv",
              "dominant": "results/runs/20260930T172351Z_two_for_all_part2/dominant_guide.csv",
              "knockdown": "results/runs/20260929T215332Z_notebook01_6/guide_features.csv",
              "heterogeneity": "results/runs/20260929T215332Z_notebook01_6/heterogeneity.csv",
              "same_site": SAME_SITE,
              "depth": "results/runs/20260927T202534Z_notebook01_5/depth_guide_shift.csv",
              "private": "results/runs/20260927T202534Z_notebook01_5/strong_private_decreases.csv"}
G = {}


# ---------------------------------------------------------------- loading
def read_export(name):
    source = ROOT / "data/interim" / name
    meta = pd.read_csv(source / "cells.csv")
    meta["target"] = meta["target"].astype(str)
    genes = pd.read_csv(source / "genes_all.csv")["gene"]
    return meta, genes, source


def selected_matrix(source, mask, totals):
    counts = load_counts_csc(source)
    X = counts[:, np.flatnonzero(mask)].T.tocsr()
    del counts
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), np.asarray(totals)), "all-gene totals differ"
    return X


def load(capture, cohort, panel):
    """Selected cells (all control cells + the cohort CRISPRi cells of the analysed targets), in source order."""
    if capture == MOCK:
        meta_i, genes_i, source_i = read_export(DAY14)
        meta_k, genes_k, source_k = read_export(KO14)
        matched = tc.match_cohort(meta_i.Guide, cohort)
        keep_i = (meta_i.is_control | meta_i.Guide.isin(matched.label)).to_numpy()
        keep_k = meta_k.is_control.to_numpy()
        assert set(meta_k.Guide[keep_k]) == set(meta_i.Guide[meta_i.is_control]), "the ten control guides differ"
        X_i = selected_matrix(source_i, keep_i, meta_i.total_counts[keep_i])
        X_k = selected_matrix(source_k, keep_k, meta_k.total_counts[keep_k])
        ko_symbols = set(genes_k)
        genes = pd.Index([g for g in genes_i if g in ko_symbols])
        X = sparse.vstack([X_i[:, pd.Index(genes_i).get_indexer(genes)], X_k[:, pd.Index(genes_k).get_indexer(genes)]]).tocsr()
        meta = pd.concat([meta_i.loc[keep_i].assign(line="CRISPRi"),
                          meta_k.loc[keep_k].assign(line="CRISPRko", cell="CRISPRko:" + meta_k.cell[keep_k].astype(str))],
                         ignore_index=True)
        targets = panel
        provenance = dict(crispri_cells=int(keep_i.sum()), crisprko_control_cells=int(keep_k.sum()), common_genes=len(genes))
    else:
        meta_all, genes, source = read_export(capture)
        matched = tc.match_cohort(meta_all.Guide, cohort)
        targets = panel if capture == DAY14 else [t for t in panel if t != "COTL1"]
        keep = (meta_all.is_control | meta_all.Guide.isin(matched.loc[matched.target.isin(targets), "label"])).to_numpy()
        X = selected_matrix(source, keep, meta_all.total_counts[keep])
        meta = meta_all.loc[keep].reset_index(drop=True).assign(line="mixed" if capture in COMBINED else "CRISPRi")
        genes = pd.Index(genes)
        provenance = dict(source_cells=len(meta_all), other_labels_of_cohort_targets=matched.attrs["other_labels_of_cohort_targets"])
    assert meta.cell.is_unique
    cohort_cells = meta.loc[~meta.is_control]
    assert set(cohort_cells.target) == set(targets) and cohort_cells.groupby("target").Guide.nunique().eq(4).all()
    return meta, genes, X, targets, provenance


# ---------------------------------------------------------------- features and per-target computation
def prepare(capture, spec):
    cohort = tc.cohort_table(load_yaml(ROOT / "config/cohort.yml")["genes"])
    panel = sorted(cohort.target.unique())
    meta, genes, X, targets, provenance = load(capture, cohort, panel)
    pool = ar.control_pools(meta, SEED)
    cal, con, eva = [np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation")]
    assert len(cal) + len(con) + len(eva) == int(meta.is_control.sum()) and not set(cal) & set(con) | set(cal) & set(eva) | set(con) & set(eva)
    totals = meta.total_counts.to_numpy()
    hallmark = {p: set(m) for p, m in read_gmt(ROOT / GMT).items()}
    gene_indices = np.flatnonzero(genes.isin(set.union(*hallmark.values()) | set(panel)))
    symbols = pd.Index(genes[gene_indices])
    Xh = X[:, gene_indices]
    usable = ar.measurable(Xh, cal, spec["detection_fraction"])
    Y = ar.log_normalise(Xh, totals)
    del Xh
    M, names = ar.membership_matrix(hallmark, symbols, usable)
    data, features = {}, []
    for target in targets:
        column = symbols.get_loc(target) if target in symbols else None
        z, mask = ar.set_scores(Y, M, column, cal, spec["programme_min_genes"])
        data[target] = ar.target_dict(target, panel, meta, z, np.asarray(names)[mask], cal, con, eva)
        features.append(dict(target=target, programmes=int(mask.sum()), target_in_genes=column is not None))
    del Y
    G.update(meta=meta, genes=genes, X=X, data=data, panel=panel, targets=targets, cal=cal, con=con, eva=eva,
             cohort=cohort, spec=spec)
    audit = dict(capture=capture, selected_cells=len(meta), control_cells=int(meta.is_control.sum()), calibration=len(cal),
                 construction=len(con), evaluation=len(eva), genes=len(genes), hallmark_target_genes=len(symbols),
                 measurable=int(usable.sum()), targets=len(targets), **provenance)
    return audit, pd.DataFrame(features)


def run_target(target):
    t0 = time.monotonic()
    d, cfg, spec = G["data"][target], G["cfg"], G["spec"]
    smallest = min(len(g) for g in d["groups"])
    if smallest >= spec["part1_cells"]:
        p1 = ar.part1_measure(d, d["target_index"], n_main=120, n_ref=60, repeats=100)
    else:                                          # coverage below the frozen budget: unavailable, never computed short
        p1 = dict(same=np.nan, other=np.nan, E=np.nan)
    out = {"part1": pd.DataFrame([dict(target=target, features=len(d["names"]), smallest_guide=smallest,
                                       same=p1["same"], other=p1["other"], E=p1["E"])])}
    if min(len(g) for g in d["groups"]) >= spec["model_cells"]:
        tables, orders = model_target(d, cfg)
        comparison, summary = compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])
        with tempfile.TemporaryDirectory(prefix=f"timecourse_{target}_") as tmp:
            folder = Path(tmp)
            tables["cell_index"].to_csv(folder / "cell_index.csv", index=False)
            tables["observed_partitions"].to_csv(folder / "observed_partitions.csv", index=False)
            np.savez(folder / "split_orders.npz", **orders)
            transfer = transfer_target(d, cfg, folder)
        heldout, target_split, tsummary = transfer_summaries(transfer["partitions"].assign(target=target))
        out.update(comparison=comparison, model_summary=summary, transfer_summary=tsummary, transfer_target_split=target_split,
                   transfer_heldout_split=heldout, decomposition=transfer["decomposition"].assign(target=target),
                   control_offset=pd.DataFrame([dict(target=target, C=float(((d["eval"] - d["build"]) ** 2).mean()))]))
    shift = [dict(target=target, guide=LABELS[i], Guide=d["ids"][i],
                  mean_programme_shift=float((g.mean(axis=0) - d["build"]).mean())) for i, g in enumerate(d["groups"])]
    out["programme_shift"] = pd.DataFrame(shift)
    return out, dict(target=target, seconds=time.monotonic() - t0)


def knockdown():
    """Notebook 01.6's knockdown table and Cochran Q, against this capture's calibration controls."""
    meta, genes, X, cal = G["meta"], G["genes"], G["X"], G["cal"]
    totals = meta.total_counts.to_numpy()
    rows, het = [], []
    for gene_number, target in enumerate(G["panel"]):
        if target not in G["targets"]:
            continue
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
        if target not in genes:
            het.append(dict(gene=target, informative=False, note="target transcript absent from the capture"))
            continue
        counts = np.asarray(X[:, genes.get_loc(target)].toarray()).ravel()
        cp10k = 1e4 * counts / totals
        baseline = cp10k[cal]
        detected_ctrl = float((counts[cal] > 0).mean())
        for i, guide_id in enumerate(ids):
            mask = meta.Guide.to_numpy() == guide_id
            seed = np.random.SeedSequence([SEED, gene_number, i + 1, 1601])
            boot = gc.knockdown_bootstrap(cp10k[mask], baseline, N_BOOT, np.random.default_rng(seed))
            rows.append(dict(gene=target, guide=LABELS[i], guide_id=guide_id, cells=int(mask.sum()),
                             detected=float((counts[mask] > 0).mean()), detected_ctrl=detected_ctrl, kd=boot["log2"],
                             kd_low=boot["ci_low"], kd_high=boot["ci_high"], se_guide=boot["se_guide"]))
        sub = pd.DataFrame(rows[-4:])
        q, p = gc.cochran_q(sub.kd.to_numpy(), sub.se_guide.to_numpy())
        het.append(dict(gene=target, detected_ctrl=detected_ctrl, spread=float(sub.kd.max() - sub.kd.min()), Q=q, p=p,
                        pairs_separated=gc.pairs_separated(sub.kd.to_numpy(), sub.se_guide.to_numpy()),
                        informative=detected_ctrl >= MIN_DETECTION, heterogeneous=bool(p < Q_THRESHOLD)))
    table = pd.DataFrame(rows)
    table["depth"] = -table.kd
    pairs = pd.read_csv(ROOT / SAME_SITE)[["gene", "guide_a", "guide_b"]]
    k = table.set_index(["gene", "guide"])
    out = []
    for row in pairs.itertuples():
        if row.gene not in G["targets"] or (row.gene, row.guide_a) not in k.index:
            out.append(dict(gene=row.gene, guide_a=row.guide_a, guide_b=row.guide_b, available=False))
            continue
        a, b = k.loc[(row.gene, row.guide_a)], k.loc[(row.gene, row.guide_b)]
        se = float(np.hypot(a.se_guide, b.se_guide))
        out.append(dict(gene=row.gene, guide_a=row.guide_a, guide_b=row.guide_b, available=True,
                        d_depth=float(a.depth - b.depth), se_diff=se, z=float((a.depth - b.depth) / se),
                        separated=bool(abs(a.depth - b.depth) > 2 * se)))
    return table, pd.DataFrame(het), pd.DataFrame(out)


def depth_offsets(shift):
    meta = G["meta"]
    log2_umi = np.log2(meta.total_counts.to_numpy())
    control = np.median(log2_umi[meta.is_control.to_numpy()])
    offsets = {g: float(np.median(log2_umi[meta.Guide.to_numpy() == g]) - control) for g in shift.Guide}
    return shift.assign(log2_UMI_vs_control=shift.Guide.map(offsets))


def private_z():
    """Notebook 01.5's `private_z` for COTL1 g2 (float32 path), against g1 + g3 + g4 and against g1 + g3 only."""
    meta, genes, X, panel = G["meta"], G["genes"], G["X"], G["panel"]
    ids = sorted(meta.loc[meta.target == "COTL1", "Guide"].unique()) if "COTL1" in G["targets"] else []
    cotl1_all = sorted(G["cohort"].query("target == 'COTL1'").guide_id)
    if not ids:                       # combined capture: COTL1 cells were not selected; take g1, g2, g3 from the export
        return None
    rows = np.flatnonzero(meta.is_control.to_numpy() | meta.Guide.isin(ids).to_numpy())
    groups = pd.Series(np.where(meta.is_control, "CONTROL", meta.Guide)).iloc[rows].reset_index(drop=True)
    names = pd.Index(sorted(groups.unique()))
    indicator = sparse.csr_matrix((np.ones(len(rows), np.float32), (names.get_indexer(groups), np.arange(len(rows)))),
                                  shape=(len(names), len(rows)))
    n = np.asarray(indicator.sum(axis=1)).ravel()
    L = (sparse.diags(10_000 / np.asarray(meta.total_counts.to_numpy()[rows], dtype=float)) @ X[rows].astype(np.float32)).tocsr()
    L.data = np.log1p(L.data)
    L = L.astype(np.float32)
    mean = (indicator @ L).toarray() / n[:, None]
    L.data **= 2
    square = (indicator @ L).toarray() / n[:, None]
    L.data[:] = 1
    detect = (indicator @ L).toarray() / n[:, None]
    expressed = detect[names.get_loc("CONTROL")] >= EXPRESSED
    g = [names.get_loc(x) for x in cotl1_all if x in names]
    out = {}
    for label, siblings in (("g1+g3+g4", [g[0], g[2], g[3]] if len(g) == 4 else None), ("g1+g3", [g[0], g[2]])):
        if siblings is None:
            continue
        z = pd.Series(tc.sibling_z(mean, square, n, g[1], siblings), index=genes)[expressed].drop("COTL1", errors="ignore")
        out[label] = z
    return out, expressed, genes


def private_z_from_export(capture):
    """Combined captures: COTL1 g2 against g1 + g3 (g4 is not attributable), from the export, float32 path."""
    meta_all, genes, source = read_export(capture)
    cohort = G["cohort"].query("target == 'COTL1'").sort_values("guide")
    ids = cohort.guide_id.tolist()
    keep = (meta_all.is_control | meta_all.Guide.isin([ids[0], ids[1], ids[2]])).to_numpy()
    X = selected_matrix(source, keep, meta_all.total_counts[keep])
    meta = meta_all.loc[keep].reset_index(drop=True)
    groups = pd.Series(np.where(meta.is_control, "CONTROL", meta.Guide))
    names = pd.Index(sorted(groups.unique()))
    indicator = sparse.csr_matrix((np.ones(len(meta), np.float32), (names.get_indexer(groups), np.arange(len(meta)))),
                                  shape=(len(names), len(meta)))
    n = np.asarray(indicator.sum(axis=1)).ravel()
    L = (sparse.diags(10_000 / np.asarray(meta.total_counts.to_numpy(), dtype=float)) @ X.astype(np.float32)).tocsr()
    L.data = np.log1p(L.data)
    L = L.astype(np.float32)
    mean = (indicator @ L).toarray() / n[:, None]
    L.data **= 2
    square = (indicator @ L).toarray() / n[:, None]
    L.data[:] = 1
    detect = (indicator @ L).toarray() / n[:, None]
    expressed = detect[names.get_loc("CONTROL")] >= EXPRESSED
    z = pd.Series(tc.sibling_z(mean, square, n, names.get_loc(ids[1]), [names.get_loc(ids[0]), names.get_loc(ids[2])]),
                  index=pd.Index(genes))[expressed].drop("COTL1", errors="ignore")
    return {"g1+g3": z}, expressed, pd.Index(genes)


def independent_private(capture, gene_names):
    """g2 against g1 + g3 for the two named genes, from the raw CSC with dense float64 code (no project helper)."""
    source = ROOT / "data/interim" / ("K562_Day14_CRISPRi" if capture in (DAY14, MOCK) else capture)
    cells = pd.read_csv(source / "cells.csv")
    genes = pd.read_csv(source / "genes_all.csv")["gene"].to_numpy()
    p = np.fromfile(source / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    i = np.memmap(source / "counts_csc_i.int32.bin", dtype=np.int32, mode="r")
    x = np.memmap(source / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    ids = sorted(G["cohort"].query("target == 'COTL1'").guide_id)
    rows_of = {gid: np.flatnonzero(cells.Guide.to_numpy() == gid) for gid in ids[:3]}
    wanted = [int(np.flatnonzero(genes == g)[0]) for g in gene_names]
    values = {}
    for gid, cols in rows_of.items():
        y = np.zeros((len(cols), len(wanted)))
        for r, c in enumerate(cols):
            rr, xx = i[p[c]:p[c + 1]], x[p[c]:p[c + 1]]
            total = xx.sum()
            for j, w in enumerate(wanted):
                hit = np.flatnonzero(rr == w)
                y[r, j] = np.log1p(1e4 * xx[hit[0]] / total) if len(hit) else 0.0
        values[gid] = y
    pooled = np.vstack([values[ids[0]], values[ids[2]]])
    g2 = values[ids[1]]
    se = np.sqrt(g2.var(axis=0) / len(g2) + pooled.var(axis=0) / len(pooled))
    return pd.Series((g2.mean(axis=0) - pooled.mean(axis=0)) / se, index=list(gene_names))


# ---------------------------------------------------------------- verdicts and the capture column
def dominant_guides(dec):
    rows = []
    for target, t in dec.query("k == 1").groupby("target"):
        ratios = {}
        for guide in LABELS:
            involved = (t.heldout == guide) | (t.sources == guide)
            numerator = t.loc[involved].groupby("split").mean_mismatch.mean().median()
            denominator = t.loc[~involved].groupby("split").mean_mismatch.mean().median()
            ratios[guide] = numerator / denominator if denominator > 0 else np.nan
        best = max(ratios, key=ratios.get) if np.isfinite(list(ratios.values())).all() else None
        rows.append(dict(target=target, dominant_guide=best or "unavailable", ratio=ratios[best] if best else np.nan))
    return pd.DataFrame(rows)


def per_target_verdicts(results, dominant):
    part1 = results["part1"].set_index("target")
    rows = []
    comp = results.get("comparison")
    for target in part1.index:
        same = part1.loc[target, "same"]
        row = dict(target=target, same=same, E=part1.loc[target, "E"],
                   V1=bool(same > 0.75) if np.isfinite(same) else "unavailable")
        if comp is not None and target in set(comp.target):
            norms = comp.query("target == @target and scenario == 'original_norms'")
            complete = int(norms.status.eq("available").sum()) == 20
            envelope = int((norms.observed_E > norms.E_q95.max()).sum())
            gap = float((norms.observed_same - norms.model_same).median())
            ts = results["transfer_summary"].query("target == @target and level == 'target'").set_index("k")
            row.update(envelope=envelope, same_gap=gap, available_splits=int(norms.status.eq("available").sum()),
                       above_own=int((norms.observed_E > norms.E_q95).sum()),
                       within_own=int(norms.observed_E.between(norms.E_q05, norms.E_q95).sum()),
                       below_own=int((norms.observed_E < norms.E_q05).sum()),
                       dcos_k3=ts.loc[3, "delta_cosine_median"], dcos_k3_better=int(ts.loc[3, "delta_cosine_negative_splits"]),
                       dcos_k2_better=int(ts.loc[2, "delta_cosine_negative_splits"]))
            row["V2"] = (envelope >= 20) if complete else "unavailable"
            row["V2*"] = (envelope >= 20 and abs(gap) < 0.015) if complete else "unavailable"
            row["V3"] = row["dcos_k3_better"] >= 20
            row["V3_k2"] = row["dcos_k2_better"] >= 20
            row["no_upper"] = (row["above_own"] == 0) if complete else "unavailable"
            dom = dominant.set_index("target")
            row["dominant_ratio"] = dom.loc[target, "ratio"]
            row["dominant_guide"] = dom.loc[target, "dominant_guide"]
            row["dominant"] = bool(row["dominant_ratio"] > 4) if np.isfinite(row["dominant_ratio"]) else "unavailable"
        else:
            row.update({k: "unavailable" for k in ("V2", "V2*", "V3", "V3_k2", "no_upper", "dominant")})
        rows.append(row)
    return pd.DataFrame(rows)


def capture_cells(verdicts, het, pairs, private, shift, identity_ok, reference_heterogeneous):
    """The capture-column cells of the verdict matrix (protocol timecourse-replication-v1, table of rules)."""
    v = verdicts.set_index("target")
    cells = {}
    ref = [g for g in reference_heterogeneous if g in set(het.gene)]
    h = het.set_index("gene")
    assessable = [g for g in ref if bool(h.loc[g, "informative"])]
    held = sum(bool(h.loc[g, "heterogeneous"]) for g in assessable)
    if len(assessable) < 3:
        cells[1] = ("unavailable", f"{len(assessable)} of {len(ref)} reference genes informative")
    else:
        cells[1] = ("retained" if held > len(assessable) / 2 else "lost",
                    f"{held} of {len(assessable)} informative reference genes heterogeneous (reference set {len(ref)})")
    informative = set(het.loc[het.informative.astype(bool), "gene"])
    usable = pairs.loc[pairs.available.astype(bool) & pairs.gene.isin(informative)]
    missing = len(pairs) - len(usable)
    separated = int(usable.separated.astype(bool).sum())
    cells[2] = (("retained" if separated >= 3 else "unavailable" if separated + missing >= 3 else "lost"),
                f"{separated} of {len(usable)} assessable same-site pairs separated beyond 2 SE ({missing} unavailable)")
    cells[3] = ("not tested", "low-power within-gene association not repeated")
    cells[4] = ("not tested", "no frozen quantity")
    if private is None:
        cells[5] = ("unavailable", "COTL1 g2 private z not computed")
    else:
        values = {g: private.get(g, np.nan) for g in PRIVATE_GENES}
        if any(not np.isfinite(x) for x in values.values()):
            cells[5] = ("unavailable", "; ".join(f"{g} z {x:.1f}" for g, x in values.items()))
        else:
            cells[5] = ("retained" if all(x < -5 for x in values.values()) else "lost",
                        "; ".join(f"{g} z {x:.1f}" for g, x in values.items()) + " (g2 vs g1 + g3)")
    cells[6] = vm.at_least(v.V1, len(v) // 2 + 1)         # "more than half"; a target below 180 cells is unavailable
    rho = stats.spearmanr(shift.log2_UMI_vs_control, shift.mean_programme_shift).statistic
    cells[7] = (("unavailable", "undefined") if not np.isfinite(rho) else
                ("retained" if rho >= 0.5 else "lost", f"Spearman {rho:.2f} over {len(shift)} guides"))
    cells[8] = vm.named_targets({"PDHA1": v.loc["PDHA1", "V2*"], "CTBP1": v.loc["CTBP1", "V2*"]})
    r = v.loc["RPL29"]
    cell9 = vm.named_targets({"RPL29": r["no_upper"]})
    cells[9] = (cell9[0], cell9[1] + (f"; above {r.get('above_own')}, within {r.get('within_own')}, below {r.get('below_own')} of 20; "
                                      f"same {r['same']:.3f}, gap {r.get('same_gap', np.nan):+.3f}" if cell9[0] != "unavailable" else ""))
    cells[10] = vm.named_targets({"CTBP1": v.loc["CTBP1", "V3"], "PDHA1": v.loc["PDHA1", "V3"]})
    cells[11] = ("retained" if identity_ok else "unavailable", "the 2/3 averaging identity on every target-split")
    cells[12] = vm.at_least(v.dominant, 4)
    cells[13] = ("not tested", "within-capture CRISPRko/CRISPRi comparison is a further direction")
    return cells


# ---------------------------------------------------------------- bridges (Day 14 only)
def close(new, old, keys, columns, tolerance, label):
    merged = old.merge(new, on=keys, suffixes=("_old", ""), how="left", validate="one_to_one")
    assert len(merged) == len(old)
    diff = max(float(np.nanmax(np.abs(merged[c].to_numpy(float) - merged[c + "_old"].to_numpy(float)))) for c in columns)
    nan_equal = all((merged[c].isna() == merged[c + "_old"].isna()).all() for c in columns)
    return dict(check=label, max_abs_difference=diff, tolerance=tolerance, passed=bool(diff <= tolerance and nan_equal))


def day14_bridges(results, kd, het, pairs, shift, private, dominant, independent):
    ref = {k: pd.read_csv(ROOT / v) for k, v in REFERENCES.items()}
    checks = [close(results["part1"], ref["part1"][["target", m]], ["target"], [m], 1e-5, f"part 1 {m} = notebook 01")
              for m in ("same", "other", "E")]
    old = ref["model"]
    numeric = [c for c in old.columns if c not in ("target", "split", "scenario", "status") and pd.api.types.is_numeric_dtype(old[c])]
    checks.append(close(results["comparison"], old, ["target", "split", "scenario"], numeric, 1e-10, "model comparison = panel_v1"))
    old, new = ref["transfer"].copy(), results["transfer_summary"].copy()
    old["heldout"], new["heldout"] = old.heldout.fillna("-"), new.heldout.fillna("-")
    numeric = [c for c in old.columns if c.endswith(("_median", "_min", "_max", "_splits"))]
    checks.append(close(new, old, ["target", "k", "level", "heldout"], numeric, 1e-10, "transfer summary = guide_transfer_v1"))
    checks.append(close(results["decomposition"], ref["decomposition"], ["target", "split", "heldout", "k", "sources"],
                        ["mean_mismatch", "source_sampling", "reference_sampling", "expected_mse"], 1e-10,
                        "decomposition = guide_transfer_v1"))
    old = ref["dominant"].rename(columns={ref["dominant"].columns[0]: "target"})
    checks.append(close(dominant, old[["target", "ratio"]], ["target"], ["ratio"], 1e-10, "dominant-guide ratio = part 2"))
    assert (dominant.set_index("target").dominant_guide == old.set_index("target").dominant_guide).all()
    old = ref["knockdown"].loc[:, ~ref["knockdown"].columns.duplicated()][["gene", "guide", "kd", "se_guide", "detected_ctrl", "detected"]]
    checks.append(close(kd, old, ["gene", "guide"], ["kd", "se_guide", "detected_ctrl", "detected"], 1e-4, "knockdown = notebook 01.6"))
    checks.append(close(het, ref["heterogeneity"][["gene", "Q", "p", "spread", "pairs_separated"]], ["gene"],
                        ["Q", "p", "spread", "pairs_separated"], 1e-4, "Cochran Q and p = notebook 01.6"))
    checks.append(close(pairs, ref["same_site"][["gene", "guide_a", "guide_b", "d_depth", "se_diff", "z"]],
                        ["gene", "guide_a", "guide_b"], ["d_depth", "se_diff", "z"], 1e-4, "same-site pairs = notebook 01.6"))
    checks.append(close(shift, ref["depth"][["target", "guide", "log2_UMI_vs_control", "mean_programme_shift"]], ["target", "guide"],
                        ["log2_UMI_vs_control", "mean_programme_shift"], 1e-5, "depth offset and programme shift = notebook 01.5"))
    old = ref["private"].drop_duplicates(["Guide", "gene"])
    g2 = sorted(G["cohort"].query("target == 'COTL1'").guide_id)[1]
    old = old.loc[(old.Guide == g2) & old.gene.isin(PRIVATE_GENES), ["gene", "z"]]
    assert len(old) == 2, old
    new = private["g1+g3+g4"].reindex(list(PRIVATE_GENES)).rename("z").rename_axis("gene").reset_index()
    checks.append(close(new, old, ["gene"], ["z"], 1e-6, "private z of COTL1 g2 (three siblings) = notebook 01.5"))
    new = private["g1+g3"].reindex(list(PRIVATE_GENES))
    checks.append(dict(check="private z of COTL1 g2 (g1 + g3) = independent dense computation",
                       max_abs_difference=float((new - independent).abs().max()), tolerance=1e-4,
                       passed=bool((new - independent).abs().max() <= 1e-4)))
    return pd.DataFrame(checks)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, choices=[DAY14, MOCK, *COMBINED])
    parser.add_argument("--workers", type=int, default=4, help="process count; not a protocol parameter")
    args = parser.parse_args()
    capture = args.capture
    spec = dict(detection_fraction=0.01, programme_min_genes=10, model_cells=200, part1_cells=180, seed=SEED)
    sources = ["scripts/33_run_timecourse.py", "src/ogfg/timecourse.py", "src/ogfg/verdict_matrix.py",
               "src/ogfg/alt_representation.py", "src/ogfg/common_direction.py", "src/ogfg/guide_transfer.py",
               "src/ogfg/guide_context.py", "src/ogfg/io.py", "src/ogfg/run_record.py",
               "docs/protocol/timecourse-replication-v1.md", "docs/decisions/020-timecourse-replication.md"]
    exports = [DAY14, KO14] if capture == MOCK else [capture]
    inputs = [GMT, "config/cohort.yml", SAME_SITE, *REFERENCES.values()]
    for name in exports:
        inputs += [f"data/interim/{name}/{f}" for f in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin",
                                                         "counts_csc_x.int32.bin", "counts_csc_p.float64.bin")]
    if capture in COMBINED:
        audits = sorted((ROOT / "results/runs").glob("*_timecourse_audit_v1"))
        passed = [a for a in audits if json.loads((a / "manifest.json").read_text()).get("passed")
                  and capture in json.loads((a / "manifest.json").read_text())["parameters"]["captures"]]
        if not passed:
            raise RuntimeError(f"no passed audit run covers {capture}")
        verify_manifest(passed[-1] / "manifest.json")
        inputs.append(str((passed[-1] / "manifest.json").relative_to(ROOT)))
        if not any(json.loads((b / "manifest.json").read_text()).get("bridge_passed")
                   for b in (ROOT / "results/runs").glob(f"*_timecourse_{DAY14}")):
            raise RuntimeError("the Day-14 bridge has not passed")
    with RunRecord(f"timecourse_{capture}", sorted(set(inputs)), sources, dict(capture=capture, **spec), seconds=5400) as run:
        G["cfg"] = Settings(seed=SEED)
        audit, features = prepare(capture, spec)
        print(json.dumps(audit, default=str), flush=True)
        collected = {}
        with mp.get_context("fork").Pool(args.workers) as pool:
            for tables, timing in pool.imap_unordered(run_target, G["targets"]):
                for name, frame in tables.items():
                    collected.setdefault(name, []).append(frame)
                print(f"done {timing['target']}: {timing['seconds']:.0f} s", flush=True)
        results = {name: pd.concat(frames, ignore_index=True).sort_values(
            [c for c in ("target", "split", "scenario", "k", "level", "heldout", "sources") if c in frames[0].columns]).reset_index(drop=True)
            for name, frames in collected.items()}
        kd, het, pairs = knockdown()
        shift = depth_offsets(results.pop("programme_shift"))
        dec = results.get("decomposition")
        dominant = dominant_guides(dec) if dec is not None else pd.DataFrame(columns=["target", "dominant_guide", "ratio"])
        identity_ok = False
        if dec is not None:
            per = dec.groupby(["target", "split", "k"]).mean_mismatch.mean().unstack("k")
            C = results["control_offset"].set_index("target").C
            Ct = per.index.get_level_values("target").map(C).to_numpy()
            error = float(np.abs(per[3] - (2 / 3 * (per[1] - Ct) + Ct)).max())
            identity_ok = error < 1e-12
            if not identity_ok:
                raise RuntimeError(f"averaging identity failed: {error}")
        if capture in COMBINED:
            private, _, _ = private_z_from_export(capture)
        else:
            private, _, _ = private_z()
        independent = independent_private(capture, PRIVATE_GENES)
        private_values = private["g1+g3"].reindex(list(PRIVATE_GENES))
        difference = (private_values - independent).abs()
        assert not (difference > 1e-4).any(), f"independent private z differs: {difference.to_dict()}"
        verdicts = per_target_verdicts(results, dominant)
        reference = pd.read_csv(ROOT / REFERENCES["heterogeneity"])
        reference_set = sorted(reference.loc[reference.heterogeneous & (reference.gene != "COTL1"), "gene"])
        analysed_shift = shift.loc[shift.target.isin(G["targets"])]
        cells = capture_cells(verdicts, het, pairs, private_values, analysed_shift, identity_ok, reference_set)
        column = pd.DataFrame([dict(row=i, cell=c[0], rule=c[1]) for i, c in sorted(cells.items())])
        others = verdicts.loc[~verdicts.target.isin(["PDHA1", "CTBP1"])]
        extra = dict(V2_star_other=sorted(others.target[others["V2*"].astype(str) == "True"]),
                     V3_other=sorted(others.target[others.V3.astype(str) == "True"]))
        if capture == DAY14:
            bridge = day14_bridges(results, kd, het, pairs, shift, private, dominant, independent)
            bridge.to_csv(run.dir / "bridge.csv", index=False)
            print(bridge.to_string(), flush=True)
            if not bridge.passed.all():
                raise RuntimeError("Day-14 bridge failed; no capture may be read")
        for name, frame in results.items():
            path = run.dir / (f"{name}.csv.gz" if name in ("comparison", "decomposition", "transfer_heldout_split") else f"{name}.csv")
            frame.to_csv(path, index=False, **({"compression": {"method": "gzip", "mtime": 0}} if path.suffix == ".gz" else {}))
        for name, frame in dict(features=features, knockdown=kd, heterogeneity=het, same_site_pairs=pairs, depth_shift=shift,
                                dominant_guide=dominant, verdicts=verdicts, capture_column=column).items():
            frame.to_csv(run.dir / f"{name}.csv", index=False)
        pd.DataFrame({k: v for k, v in private.items()}).rename_axis("gene").reset_index().query("gene in @PRIVATE_GENES").to_csv(
            run.dir / "private_z.csv", index=False)
        write_json(run.dir / "capture_audit.json", dict(audit, others_reaching=extra, reference_heterogeneous=reference_set))
        print(column.to_string(), flush=True)
        run.finish(dict(bridge_passed=bool(capture == DAY14), capture=capture, others_reaching=extra))


if __name__ == "__main__":
    main()
