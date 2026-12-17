"""Protocol external-replication-v1: bridges (stage 1) and the measurement with its three tests (stages 2-3).

    python scripts/39_external_check.py --stage bridge0     # B0: the runner on our Day-14 data, and our references
    python scripts/39_external_check.py --stage bridges     # B1-B4 on the admitted external strata; no `same` computed
    python scripts/39_external_check.py --stage measure     # `same`, `other`, E, the closed form, Tests 1-3

The representation and the criterion are the frozen ones (`alt_representation`, notebook 01.5's closed form); only the
capture changes. `measure` refuses to run unless a completed `bridge0` run passed and a completed `bridges` run passed
its gating bridges for the arm; an arm whose gating bridge failed is not measured.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar
from ogfg import external as ex
from ogfg import guide_context as gc
from ogfg.depth_adjust import residualise
from ogfg.io import load_counts_csc, load_yaml, read_gmt
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

SEED, N_BOOT, MIN_DETECTION = 20260908, 2000, 0.10
GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
DAY14 = "data/interim/K562_Day14_CRISPRi"
ARMS = {"K562": ("INS", "TNFA"), "HT29": ("IFNB", "IFNG", "INS", "TGFB", "TNFA")}
DROPPED = {"K562": ("IFNB", "IFNG", "TGFB")}
PAPER_TARGETS = {"IFNB": 61, "IFNG": 59, "INS": 44, "TGFB": 52, "TNFA": 55}
STIMULUS = {"IFNB": ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"),
            "IFNG": ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"),
            "TNFA": ("HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_INFLAMMATORY_RESPONSE"),
            "TGFB": ("HALLMARK_TGF_BETA_SIGNALING",),
            "INS": ("HALLMARK_PI3K_AKT_MTOR_SIGNALING", "HALLMARK_MTORC1_SIGNALING")}
POSITIVE = [("HT29", "IFNG", t, "HALLMARK_INTERFERON_GAMMA_RESPONSE", -1) for t in ("IFNGR1", "JAK1", "JAK2", "STAT1")] + \
           [("HT29", "IFNB", t, "HALLMARK_INTERFERON_ALPHA_RESPONSE", -1) for t in ("IFNAR1", "JAK1", "TYK2", "STAT1", "STAT2")] + \
           [("K562", "TNFA", "NFKBIA", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", +1)]
REFERENCES = {"part1": "results/runs/20260909T062126Z_notebook01/panel_overview.csv",
              "signal_noise": "results/runs/20260927T202534Z_notebook01_5/guide_signal_noise.csv",
              "depth_panel": "results/runs/20260927T202534Z_notebook01_5/depth_adjusted_panel.csv"}
SOURCES = ["scripts/39_external_check.py", "src/ogfg/external.py", "src/ogfg/alt_representation.py",
           "src/ogfg/depth_adjust.py", "src/ogfg/guide_context.py", "src/ogfg/io.py", "src/ogfg/run_record.py",
           "src/ogfg/manifest.py", "docs/protocol/external-replication-v1.md", "docs/decisions/025-external-replication.md"]
EXPORT_FILES = ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin", "counts_csc_p.float64.bin")


# ---------------------------------------------------------------------------------------------- loading
def export_dir(line, pathway):
    return f"data/interim/mixscale_{line}_{pathway}"


def load_stratum(folder, extra_genes, hallmark):
    """Cells (source order), symbols of the selected genes, cells x selected-genes counts and the all-gene totals."""
    meta = pd.read_csv(ROOT / folder / "cells.csv", low_memory=False)
    genes = pd.read_csv(ROOT / folder / "genes_all.csv")["gene"]
    if "Guide" not in meta:                                    # an external export
        meta = meta.assign(Guide=meta.guide.astype(str), target=meta.gene.astype(str), is_control=meta.gene.eq("NT"))
    meta["target"] = meta["target"].astype(str)
    p = np.fromfile(ROOT / folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    x = np.memmap(ROOT / folder / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    totals = np.add.reduceat(np.asarray(x, dtype=np.int64), p[:-1]) if len(x) else np.zeros(len(meta))
    totals[np.diff(p) == 0] = 0
    assert np.array_equal(totals, meta.total_counts.to_numpy()), "all-gene totals differ from the export"
    wanted = set.union(*hallmark.values()) | set(extra_genes)
    selected = np.flatnonzero(genes.isin(wanted).to_numpy())
    X = load_counts_csc(ROOT / folder, genes_subset=selected).T.tocsr()
    return meta, pd.Index(genes.iloc[selected]), X, genes


def representation(meta, symbols, X, hallmark, detection=0.01):
    pool = ar.control_pools(meta, SEED)
    cal, con, eva = [np.flatnonzero(pool.to_numpy() == p) for p in ("calibration", "construction", "evaluation")]
    assert len(cal) + len(con) + len(eva) == int(meta.is_control.sum())
    usable = ar.measurable(X, cal, detection)
    Y = ar.log_normalise(X, meta.total_counts.to_numpy())
    M, names = ar.membership_matrix(hallmark, symbols, usable)
    return dict(pool=pool, cal=cal, con=con, eva=eva, usable=usable, Y=Y, M=M, names=np.asarray(names))


def unit_data(rep, meta, symbols, target, panel, depth_adjust):
    """The per-target dictionary (target-excluded Hallmark z) and the control z of the pools."""
    column = symbols.get_loc(target) if target in symbols else None
    z, mask = ar.set_scores(rep["Y"], rep["M"], column, rep["cal"], 10)
    if depth_adjust:
        z, _, _ = residualise(z.astype(np.float64), np.log2(meta.total_counts.to_numpy()), rep["cal"])
    d = ar.target_dict(target, panel, meta, z, rep["names"][mask], rep["cal"], rep["con"], rep["eva"])
    return d, z


def measure_unit(d, z, rep, number):
    p1 = ex.part1_measure(d, number)
    cal_trace = np.asarray(z[rep["cal"]], dtype=np.float64).var(axis=0, ddof=1).sum()
    cf = ex.closed_form(d["groups"], d["build"], z[rep["con"]], z[rep["eva"]], calibration_trace=cal_trace)
    cf = cf.assign(Guide=d["ids"], same_observed=p1["same_guides"])
    return p1, cf


def integrity(folder, meta, genes, line):
    """Protocol §5, import integrity (gating per stratum): identity, counts, replicates, no cell counted twice."""
    p = np.fromfile(ROOT / folder / "counts_csc_p.float64.bin", dtype=np.float64).astype(np.int64)
    i = np.memmap(ROOT / folder / "counts_csc_i.int32.bin", dtype=np.int32, mode="r")
    x = np.memmap(ROOT / folder / "counts_csc_x.int32.bin", dtype=np.int32, mode="r")
    hashes = [hashlib.blake2b(np.asarray(i[a:b]).tobytes() + b"|" + np.asarray(x[a:b]).tobytes(), digest_size=16).hexdigest()
              for a, b in zip(p[:-1], p[1:])]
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
        nt_guides_14=int(meta.loc[meta.is_control, "Guide"].nunique()) == 14,
        replicate_labels=set(meta.Batch_info) <= {"Rep1", "Rep2"})
    dup = ex.duplicate_cells(meta.cell, meta.Guide, meta.Batch_info, hashes)
    checks["no_cell_twice"] = dup.pop("passed")
    out = dict(**{k: bool(v) for k, v in checks.items()}, **dup,
               replicate_ratio=float(meta.Batch_info.eq("Rep1").sum() / max(1, meta.Batch_info.eq("Rep2").sum())),
               sublibraries=int(meta["orig.ident"].nunique()) if "orig.ident" in meta else None)
    out["passed"] = all(checks.values())
    return out


def replicate_contrast(rep, meta):
    """Norm of Rep2 NT mean - Rep1 NT mean of the primary z without exclusion (descriptive, §8)."""
    z, _ = ar.set_scores(rep["Y"], rep["M"], None, rep["cal"], 10)
    nt = meta.is_control.to_numpy()
    r2 = meta.Batch_info.eq("Rep2").to_numpy()
    if not (nt & r2).any() or not (nt & ~r2).any():
        return np.nan
    return float(np.linalg.norm(np.asarray(z[nt & r2], np.float64).mean(axis=0) - np.asarray(z[nt & ~r2], np.float64).mean(axis=0)))


def control_offset(rep):
    """Squared distance between the construction and evaluation control means against var_con + var_eva (no exclusion)."""
    z, _ = ar.set_scores(rep["Y"], rep["M"], None, rep["cal"], 10)
    zc, ze = np.asarray(z[rep["con"]], np.float64), np.asarray(z[rep["eva"]], np.float64)
    observed = float(((zc.mean(axis=0) - ze.mean(axis=0)) ** 2).sum())
    expected = float(zc.var(axis=0, ddof=1).sum() / len(zc) + ze.var(axis=0, ddof=1).sum() / len(ze))
    return dict(control_offset=observed, control_offset_expected=expected, control_offset_ratio=observed / expected)


# ---------------------------------------------------------------------------------------------- B0: our data
def stage_bridge0(run):
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    cohort = load_yaml(ROOT / "config/cohort.yml")["genes"]
    panel = sorted(cohort)
    meta, symbols, X, _ = load_stratum(DAY14, panel, hallmark)
    rep = representation(meta, symbols, X, hallmark)
    part1, guides, adjusted = [], [], []
    exact = True
    for number, target in enumerate(panel):
        for depth_adjust in (False, True):
            d, z = unit_data(rep, meta, symbols, target, panel, depth_adjust)
            p1, cf = measure_unit(d, z, rep, number)
            if not depth_adjust:
                frozen = ar.part1_measure(d, number)
                exact &= frozen["same"] == p1["same"] and frozen["other"] == p1["other"]
            row = dict(target=target, variant="depth-adjusted" if depth_adjust else "primary",
                       same=p1["same"], other=p1["other"], E=p1["E"], smallest_guide=min(len(g) for g in d["groups"]))
            part1.append(row)
            guides.append(cf.assign(target=target, variant=row["variant"],
                                    guide=[f"g{i + 1}" for i in range(len(cf))]))
    part1, guides = pd.DataFrame(part1), pd.concat(guides, ignore_index=True)
    ref1 = pd.read_csv(ROOT / REFERENCES["part1"]).set_index("target")
    refg = pd.read_csv(ROOT / REFERENCES["signal_noise"]).set_index("Guide")
    refd = pd.read_csv(ROOT / REFERENCES["depth_panel"]).set_index("target")
    prim = part1.loc[part1.variant == "primary"].set_index("target")
    adj = part1.loc[part1.variant == "depth-adjusted"].set_index("target")
    gp = guides.loc[guides.variant == "primary"].set_index("Guide")
    t2p = ex.test2(gp.same_predicted, gp.same_observed)
    ga = guides.loc[guides.variant == "depth-adjusted"]
    t2a = ex.test2(ga.same_predicted, ga.same_observed)
    checks = [
        ("G-guide estimator equals part1_measure at G = 4", float(not exact), 0.0),
        ("same vs notebook 01", float((prim.same - ref1.same.reindex(prim.index)).abs().max()), 1e-5),
        ("other vs notebook 01", float((prim.other - ref1.other.reindex(prim.index)).abs().max()), 1e-5),
        ("E vs notebook 01", float((prim.E - ref1.E.reindex(prim.index)).abs().max()), 1e-5),
        ("same_predicted vs notebook 01.5", float((gp.same_predicted - refg.same_predicted.reindex(gp.index)).abs().max()), 1e-5),
        ("same_observed vs notebook 01.5", float((gp.same_observed - refg.same_observed.reindex(gp.index)).abs().max()), 1e-5),
        ("r vs 0.9945 (notebook 01.5)", abs(t2p["r"] - float(np.corrcoef(refg.same_predicted, refg.same_observed)[0, 1])), 1e-4),
        ("depth-adjusted same vs notebook 01.5", float((adj.same - refd.same_adj.reindex(adj.index)).abs().max()), 1e-5),
        ("depth-adjusted E vs notebook 01.5", float((adj.E - refd.E_adj.reindex(adj.index)).abs().max()), 1e-5),
    ]
    bridge = pd.DataFrame(checks, columns=["check", "difference", "tolerance"])
    bridge["passed"] = bridge.difference <= bridge.tolerance
    references = dict(primary=dict(test1=ex.test1(prim.same), test2=t2p),
                      depth_adjusted=dict(test1=ex.test1(adj.same), test2=t2a),
                      variance_inflation_median=float(gp.variance_inflation.median()),
                      variance_inflation_quartiles=[float(q) for q in gp.variance_inflation.quantile([.25, .75])],
                      control_median_umi=float(meta.total_counts[meta.is_control].median()),
                      pools=[len(rep["cal"]), len(rep["con"]), len(rep["eva"])], control_offset=control_offset(rep))
    save_csv(run.dir / "bridge0.csv", bridge)
    save_csv(run.dir / "ours_part1.csv", part1)
    save_csv(run.dir / "ours_guides.csv", guides)
    write_json(run.dir / "ours_references.json", references)
    print(bridge.to_string(), flush=True)
    print(json.dumps(references, indent=1, default=str), flush=True)
    return dict(bridge0_passed=bool(bridge.passed.all()))


# ---------------------------------------------------------------------------------------------- strata
def strata_inputs(admitted_only=True):
    pairs = [(line, p) for line, ps in ARMS.items() for p in ps]
    return pairs


def stratum_units(meta, line, pathway):
    tg = meta.loc[~meta.is_control]
    counts = tg.groupby(["target", "Guide"]).size().rename("cells").reset_index()
    per = counts.groupby("target").agg(n_guides=("Guide", "nunique"), smallest=("cells", "min"), cells=("cells", "sum"))
    per["available"] = per.n_guides.eq(3) & per.smallest.ge(180)
    return per.reset_index().assign(line=line, pathway=pathway)


def knockdown_rows(meta, X, symbols, rep, target, number, ids):
    """Notebook 01.6's estimator: log2 guide / calibration-NT mean target CP10k, bootstrap (2,000)."""
    if target not in symbols:
        return [dict(target=target, Guide=g, informative=False, note="target not a gene of the object") for g in ids]
    counts = np.asarray(X[:, symbols.get_loc(target)].toarray()).ravel()
    cp10k = 1e4 * counts / meta.total_counts.to_numpy()
    baseline = cp10k[rep["cal"]]
    detected_ctrl = float((counts[rep["cal"]] > 0).mean())
    rows = []
    for i, g in enumerate(ids):
        mask = meta.Guide.to_numpy() == g
        boot = ex.knockdown_vs_control(cp10k[mask], baseline, N_BOOT,
                                       np.random.default_rng(np.random.SeedSequence([SEED, number, i + 1, 1601])))
        rows.append(dict(target=target, Guide=g, cells=int(mask.sum()), detected=float((counts[mask] > 0).mean()),
                         detected_ctrl=detected_ctrl, informative=detected_ctrl >= MIN_DETECTION, kd=boot["log2"],
                         kd_low=boot["ci_low"], kd_high=boot["ci_high"], se_guide=boot["se_guide"],
                         se_total=boot["se_total"], reduced=bool(boot["log2"] + 2 * boot["se_total"] < 0)))
    return rows


def stage_bridges(run):
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    strata, units, kd, b3, b4, b1 = [], [], [], [], [], []
    for line, pathway in strata_inputs():
        folder = export_dir(line, pathway)
        meta0 = pd.read_csv(ROOT / folder / "cells.csv", usecols=["gene", "guide"])
        targets_all = sorted(set(meta0.gene) - {"NT"})
        meta, symbols, X, genes = load_stratum(folder, targets_all, hallmark)
        nt = meta.loc[meta.is_control].groupby("Guide").size()
        small = ex.smallest_pool(nt.sort_index().to_numpy())
        intact = integrity(folder, meta, genes, line)
        print(line, pathway, json.dumps(intact), flush=True)
        if small < ex.POOL_MIN or not intact["passed"]:
            strata.append(dict(line=line, pathway=pathway, smallest_pool=small, admitted=small >= ex.POOL_MIN,
                               analysed=False, **{f"integrity_{k}": v for k, v in intact.items()}))
            continue
        rep = representation(meta, symbols, X, hallmark)
        matched = {p: len(set(m) & set(genes)) for p, m in hallmark.items()}
        per = stratum_units(meta, line, pathway)
        units.append(per)
        b1.append(dict(line=line, pathway=pathway, targets=len(targets_all), paper_targets=PAPER_TARGETS[pathway],
                       guides_per_target_3=bool(meta0.loc[meta0.gene != "NT"].groupby("gene").guide.nunique().le(3).all()),
                       nt_guides=int(nt.size)))
        strata.append(dict(line=line, pathway=pathway, admitted=True, cells=len(meta), nt_cells=int(meta.is_control.sum()),
                           pool_calibration=len(rep["cal"]), pool_construction=len(rep["con"]), pool_evaluation=len(rep["eva"]),
                           smallest_pool=small, inflation_at_threshold=ex.inflation(small),
                           measurable_genes=int(rep["usable"].sum()), hallmark_members_matched=int(sum(matched.values())),
                           hallmark_members_total=int(sum(len(m) for m in hallmark.values())),
                           median_umi_nt=float(meta.total_counts[meta.is_control].median()),
                           median_genes_nt=float(meta.n_genes_detected[meta.is_control].median()),
                           replicate2_share_nt=float(meta.Batch_info[meta.is_control].eq("Rep2").mean()),
                           nt_replicate_contrast=replicate_contrast(rep, meta), analysed=True,
                           **control_offset(rep), **{f"integrity_{k}": v for k, v in intact.items()}))
        for row in per.loc[per.available].itertuples():
            number = ex.gene_number(pathway, row.target, targets_all)
            ids = sorted(meta.loc[meta.target == row.target, "Guide"].unique())
            rows = knockdown_rows(meta, X, symbols, rep, row.target, number, ids)
            kd += [dict(r, line=line, pathway=pathway) for r in rows]
            # B3: within the unit's guide cells, target CP10k against the authors' score
            mask = meta.target.eq(row.target).to_numpy()
            score = meta.mixscale_score.to_numpy(dtype=float)[mask]
            informative = bool(rows[0].get("informative", False))
            complete = bool(np.isfinite(score).all())
            constant = bool(complete and np.allclose(score, score[0]))
            cp = (1e4 * np.asarray(X[mask][:, symbols.get_loc(row.target)].toarray()).ravel()
                  / meta.total_counts.to_numpy()[mask]) if row.target in symbols else np.zeros(mask.sum())
            flat = bool(np.allclose(cp, cp[0]))
            assessable = informative and complete and not constant and not flat
            rho = ex.spearman(cp, score) if assessable else np.nan
            b3.append(dict(line=line, pathway=pathway, target=row.target, informative=informative, scores_complete=complete,
                           constant_score=constant, constant_target=flat, assessable=assessable, rho=rho))
        for (pl, pp, t, programme, sign) in POSITIVE:
            if (pl, pp) != (line, pathway):
                continue
            ok = per.set_index("target").available.get(t, False)
            if not ok:
                b4.append(dict(line=line, pathway=pathway, target=t, programme=programme, available=False))
                continue
            d, z = unit_data(rep, meta, symbols, t, sorted(per.target), False)
            names = list(d["names"])
            cells = np.vstack(d["groups"])
            value = float(cells.mean(axis=0)[names.index(programme)] - d["build"][names.index(programme)]) if programme in names else np.nan
            b4.append(dict(line=line, pathway=pathway, target=t, programme=programme, available=True, z=value,
                           expected_sign=sign, as_expected=bool(np.sign(value) == sign) if np.isfinite(value) else None))
        del X, rep
    units = pd.concat(units, ignore_index=True) if units else pd.DataFrame()
    strata, kd, b3, b4, b1 = (pd.DataFrame(v) for v in (strata, kd, b3, b4, b1))
    verdicts = {}
    for line in ARMS:
        analysed = strata.loc[(strata.line == line) & strata.analysed.astype(bool), "pathway"].tolist()
        k = kd.loc[(kd.line == line) & kd.informative.fillna(False).astype(bool)]
        b2 = ("unavailable" if len(k) < 10 else "passed" if k.reduced.mean() > 0.5 else "failed")
        q = b3.loc[(b3.line == line) & b3.assessable.astype(bool)]
        b3v = ("unavailable" if len(q) < 5 else
               "passed" if (q.rho.median() < 0 and (q.rho < 0).mean() > 0.5) else "failed")
        verdicts[line] = dict(B2=b2, B2_informative_guides=int(len(k)), B2_reduced=int(k.reduced.sum()) if len(k) else 0,
                              B3=b3v, B3_units=int(len(q)), B3_median_rho=float(q.rho.median()) if len(q) else None,
                              B3_negative=int((q.rho < 0).sum()) if len(q) else 0, strata_analysed=analysed,
                              gating_passed=bool(analysed and b2 == "passed" and b3v != "failed"))
    for name, frame in dict(strata=strata, units=units, knockdown=kd, b1_structure=b1, b3_mixscale=b3,
                            b4_positive_controls=b4).items():
        save_csv(run.dir / f"{name}.csv", frame)
    write_json(run.dir / "bridge_verdicts.json", verdicts)
    print(strata.to_string(), flush=True)
    print(json.dumps(verdicts, indent=1), flush=True)
    return dict(bridge_verdicts=verdicts)


# ---------------------------------------------------------------------------------------------- stages 2-3: the measurement
def latest(step, flag):
    runs = sorted((ROOT / "results/runs").glob(f"*_external_{step}"))
    done = [r for r in runs if json.loads((r / "manifest.json").read_text()).get("status") == "completed"]
    if not done:
        raise RuntimeError(f"no completed {step} run")
    record = verify_manifest(done[-1] / "manifest.json")
    if flag not in record:
        raise RuntimeError(f"{done[-1].name} lacks {flag}")
    return done[-1], record


def stage_measure(run, arms):
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    part1, guides, selection, mix = [], [], [], []
    for line, strata_analysed in arms.items():
        for pathway in strata_analysed:
            folder = export_dir(line, pathway)
            meta0 = pd.read_csv(ROOT / folder / "cells.csv", usecols=["gene"])
            targets_all = sorted(set(meta0.gene) - {"NT"})
            meta, symbols, X, _ = load_stratum(folder, targets_all, hallmark)
            rep = representation(meta, symbols, X, hallmark)
            nt_rep2 = float(meta.Batch_info[meta.is_control].eq("Rep2").mean())
            per = stratum_units(meta, line, pathway)
            panel = sorted(per.target)
            stim = set(STIMULUS[pathway])
            for row in per.itertuples():
                number = ex.gene_number(pathway, row.target, targets_all)
                if not row.available:
                    if row.n_guides == 3 and row.smallest >= 30:        # selection check (§9.4): signal length only
                        d, z = unit_data(rep, meta, symbols, row.target, panel, False)
                        cf = ex.closed_form(d["groups"], d["build"], z[rep["con"]], z[rep["eva"]])
                        selection.append(dict(line=line, pathway=pathway, target=row.target, available=False,
                                              smallest=row.smallest, signal_median=float(cf.signal.median()),
                                              signal_max=float(cf.signal.max())))
                    part1.append(dict(line=line, pathway=pathway, target=row.target, available=False,
                                      n_guides=row.n_guides, smallest=row.smallest))
                    continue
                for depth_adjust in (False, True):
                    variant = "depth-adjusted" if depth_adjust else "primary"
                    d, z = unit_data(rep, meta, symbols, row.target, panel, depth_adjust)
                    p1, cf = measure_unit(d, z, rep, number)
                    names = list(d["names"])
                    observed = np.vstack([g.mean(axis=0) - d["build"] for g in d["groups"]])
                    share = [float((o[[names.index(s) for s in stim if s in names]] ** 2).sum() / (o ** 2).sum())
                             for o in observed]
                    rep2 = [float(meta.Batch_info[meta.Guide == g].eq("Rep2").mean()) - nt_rep2 for g in d["ids"]]
                    part1.append(dict(line=line, pathway=pathway, target=row.target, available=True, variant=variant,
                                      n_guides=3, smallest=row.smallest, programmes=len(names),
                                      same=p1["same"], other=p1["other"], E=p1["E"]))
                    guides.append(cf.assign(line=line, pathway=pathway, target=row.target, variant=variant,
                                            stimulus_share=share, replicate2_minus_nt=rep2))
                    if not depth_adjust:
                        selection.append(dict(line=line, pathway=pathway, target=row.target, available=True,
                                              smallest=row.smallest, signal_median=float(cf.signal.median()),
                                              signal_max=float(cf.signal.max())))
                        scores = [meta.mixscale_score[meta.Guide == g].to_numpy() for g in d["ids"]]
                        constant = bool(np.allclose(np.concatenate(scores), scores[0][0]))
                        kw = np.nan if constant else float(stats.kruskal(*scores).pvalue)
                        mix += [dict(line=line, pathway=pathway, target=row.target, Guide=g, mean_score=float(s.mean()),
                                     constant_score=constant, kruskal_p=kw, signal=float(sig))
                                for g, s, sig in zip(d["ids"], scores, cf.signal)]
            del X, rep
    guides = pd.concat(guides, ignore_index=True) if guides else pd.DataFrame()
    part1, selection, mix = (pd.DataFrame(v) for v in (part1, selection, mix))
    verdicts = {}
    for line, strata_analysed in arms.items():
        out = {}
        all_units = int(part1.loc[(part1.line == line)].drop_duplicates(["pathway", "target"]).shape[0])
        for variant in ("primary", "depth-adjusted"):
            u = part1.loc[(part1.line == line) & part1.available.astype(bool) & (part1.variant == variant)]
            g = guides.loc[(guides.line == line) & (guides.variant == variant)]
            per_gene = (u.sort_values(["target", "smallest", "pathway"], ascending=[True, False, True])
                        .drop_duplicates("target"))
            pg_guides = g.merge(per_gene[["target", "pathway"]], on=["target", "pathway"])
            out[variant] = dict(test1=ex.test1(u.same, all_units=all_units),
                                test2=ex.test2(g.same_predicted, g.same_observed),
                                undefined_units=u.loc[~np.isfinite(u[["same", "other", "E"]]).all(axis=1),
                                                      ["pathway", "target"]].values.tolist(),
                                per_gene_test1=ex.test1(per_gene.same),
                                per_gene_test2=ex.test2(pg_guides.same_predicted, pg_guides.same_observed),
                                guides_above=int((g.same_observed > ex.THRESHOLD).sum()), guides=int(len(g)),
                                per_stratum={p: dict(test1=ex.test1(u.loc[u.pathway == p, "same"], min_units=1),
                                                     test2=ex.test2(g.loc[g.pathway == p, "same_predicted"],
                                                                    g.loc[g.pathway == p, "same_observed"]))
                                             for p in strata_analysed})
        pv = (out["primary"]["test1"]["verdict"], out["primary"]["test2"]["verdict"])
        av = (out["depth-adjusted"]["test1"]["verdict"], out["depth-adjusted"]["test2"]["verdict"])
        out.update(test1=ex.read_pair(pv[0], av[0]), test2=ex.read_pair(pv[1], av[1]), law=ex.law_verdict(pv, av),
                   strata=strata_analysed)
        verdicts[line] = out
    for name, frame in dict(units=part1, guides=guides, selection=selection, mixscale=mix).items():
        save_csv(run.dir / f"{name}.csv", frame)
    write_json(run.dir / "verdicts.json", verdicts)
    print(json.dumps({l: dict(test1=v["test1"], test2=v["test2"], law=v["law"]) for l, v in verdicts.items()}, indent=1))
    return dict(verdicts={l: dict(test1=v["test1"], test2=v["test2"], law=v["law"]) for l, v in verdicts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["bridge0", "bridges", "measure"])
    args = parser.parse_args()
    inputs = [GMT, "config/cohort.yml"]
    if args.stage == "bridge0":
        inputs += [f"{DAY14}/{f}" for f in EXPORT_FILES] + list(REFERENCES.values())
    else:
        inputs += [f"{export_dir(l, p)}/{f}" for l, p in strata_inputs() for f in EXPORT_FILES]
    if args.stage == "measure":
        inputs += [str((latest(s, f)[0] / "manifest.json").relative_to(ROOT))
                   for s, f in (("bridge0", "bridge0_passed"), ("bridges", "bridge_verdicts"))]
    with RunRecord(f"external_{args.stage}", sorted(set(inputs)), SOURCES, dict(stage=args.stage, pool_min=ex.POOL_MIN),
                   seconds=5 * 3600) as run:
        if args.stage == "bridge0":
            extra = stage_bridge0(run)
        elif args.stage == "bridges":
            extra = stage_bridges(run)
        else:
            b0, r0 = latest("bridge0", "bridge0_passed")
            b, r = latest("bridges", "bridge_verdicts")
            if not r0["bridge0_passed"]:
                raise RuntimeError("B0 failed: nothing external may be measured")
            arms = {line: v["strata_analysed"] for line, v in r["bridge_verdicts"].items() if v["gating_passed"]}
            print(f"bridges {b.name}: arms passing their gating bridges: {arms}", flush=True)
            extra = dict(stage_measure(run, arms), bridge0_run=b0.name, bridges_run=b.name, arms=arms)
        run.finish(extra)


if __name__ == "__main__":
    main()
