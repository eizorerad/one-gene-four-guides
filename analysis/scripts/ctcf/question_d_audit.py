#!/usr/bin/env python3
"""CTCF task, question D — the **masked design audit** of the corrected attempt (decision 300 Amendment 4).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_d_audit.py     # inside a Slurm job

The first attempt (`20261029T205926Z_ct_d`) stands as a failed feasibility check: 71 of 3,063 response-set memberships
(2.32 %) found an admissible control under a joint 0.25 SD tolerance across ten covariates imposed without validating
achievable coverage. Consultation 305 found four defects in it; all four are fixed here.

**This run reads no CTCF annotation at all.** It decides only whether a matched comparison can be built, by the gates
declared in its constants before any width is examined:

* `RETENTION_LIMIT = 0.80` of complete-case responders, **per eligible analysis unit** — each D1 target, and each
  eligible guide for D2 — never pooled, because D1 has five eligible targets and one of them holds 507 of 735
  memberships;
* `BALANCE_LIMIT = 0.10` on the maximum absolute standardised mean difference of every covariate in that unit;
* the narrowest width of the declared ladder that passes **both, in every eligible unit**; **if none passes, the
  attempt stops** and D is recorded as "no admissible calibrated D comparison was obtained".

The ladder has already been run and seen in the failed attempt, so this is a **feasibility-informed revision**, never
a pre-specified rule. Passing this audit does not license reading D: Amendment 2 §4's calibration suite, with the
width selection reproduced inside it, still stands between the audit and any CTCF value.

Fixed here, per consultation 305:
1. `residual_variability` is computed properly — the control-only SD of log1p(CP10k) about its own depth fit — instead
   of being filled from the depth Spearman, which is a correlation and was never the named covariate;
2. the comparator is **sign-specific non-response within the same target**: a D1 control moves in no guide of that
   target, and a D2 control is not decreased in the guide being matched;
3. D2 keeps the **guide** as its unit before any within-target aggregation, and is labelled exploratory because no
   repeated-draw stability assessment is available;
4. an admission gate exists, and a unit that fails it is reported as failed rather than as a comparison.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import guide_response as gr
from ogfg.run_record import RunRecord, write_json

DATA = "data/interim/K562_Day14_CRISPRi"
PANELS = "results/runs/20261029T190142Z_ct_panels"
ATLAS = "results/runs/20261021T204823Z_notebook01_8"
FAILED = "results/runs/20261029T205926Z_ct_d"
SEED = 20260908
Q = 0.05
LADDER = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
RETENTION_LIMIT = 0.80
BALANCE_LIMIT = 0.10
NEIGHBOURS = 25
MIN_D1, MIN_D2 = 10, 5
COVARIATES = ["log_expression", "detection_calibration", "residual_variability", "depth_slope", "depth_spearman",
              "gc_500", "cpg_oe_500", "dnase_500", "h3k4me3_1k", "h3k27ac_1k", "log_length"]


def latest_features() -> str:
    candidates = sorted(p for p in (ROOT / "results/runs").glob("*_ct_features")
                        if (p / "universe_promoter_ctcf.csv.gz").exists())
    return str(candidates[-1].relative_to(ROOT))


FEATURES = latest_features()


def greedy_match(response, pool, matrix, caliper, rng):
    """One control per responder from its <= NEIGHBOURS nearest admissible candidates; no control used twice."""
    used, pairs, unmatched, distances = set(), [], [], []
    for i in rng.permutation(response):            # random order: fixed order can lose feasible assignments
        gaps = np.abs(matrix[pool] - matrix[i])
        inside = np.all(gaps <= caliper, axis=1)
        candidates = np.array([c for c in pool[inside] if c not in used])
        if not len(candidates):
            unmatched.append(int(i))
            continue
        d = np.linalg.norm(matrix[candidates] - matrix[i], axis=1)
        nearest = candidates[np.argsort(d)[:NEIGHBOURS]]
        pick = int(rng.choice(nearest))
        used.add(pick)
        pairs.append((int(i), pick))
        distances.append(float(np.linalg.norm(matrix[pick] - matrix[i])))
    return pairs, unmatched, distances


def main():
    bulk = json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
    inputs = [f"{DATA}/{n}" for n in ["cells.csv", "genes_all.csv", "counts_csc_i.int32.bin",
                                      "counts_csc_x.int32.bin", "counts_csc_p.float64.bin"]]
    inputs += [f"{PANELS}/readme.json", f"{PANELS}/panel_index.csv", f"{bulk}/n_matched.npz",
               f"{PANELS}/gene_covariates.csv.gz", f"{FEATURES}/universe_promoter_ctcf.csv.gz",
               f"{FEATURES}/guide_ctcf_features.csv", f"{ATLAS}/promoter_sites.csv",
               f"{FAILED}/d_feasibility.csv"]
    sources = ["scripts/ctcf/question_d_audit.py", "src/ogfg/guide_response.py", "src/ogfg/run_record.py",
               "src/ogfg/manifest.py"]
    parameters = dict(stage="masked design audit; no CTCF annotation is read", ladder=list(LADDER),
                      retention_limit=RETENTION_LIMIT, balance_limit=BALANCE_LIMIT, neighbours=NEIGHBOURS,
                      covariates=COVARIATES, seed=SEED, failed_attempt=FAILED, features_run=FEATURES,
                      label="re-specified after a failed feasibility check",
                      decision="docs/decisions/300-ctcf-plan.md")
    with RunRecord("ct_d_audit", inputs, sources, parameters, seconds=3 * 3600) as run:
        panel_index = pd.read_csv(ROOT / PANELS / "panel_index.csv")
        with np.load(ROOT / bulk / "n_matched.npz", allow_pickle=True) as z:
            names = np.array(z["genes"])
            log10q, zz = z["log10q"], z["z"]
        cov = pd.read_csv(ROOT / PANELS / "gene_covariates.csv.gz").set_index("gene").loc[names]
        prom = pd.read_csv(ROOT / FEATURES / "universe_promoter_ctcf.csv.gz").set_index("gene").reindex(names)
        letters = pd.read_csv(ROOT / FEATURES / "guide_ctcf_features.csv")[["gene", "guide", "guide_id"]]
        guide_id_of = {(r.gene, r.guide): r.guide_id for r in letters.itertuples()}
        sites = pd.read_csv(ROOT / ATLAS / "promoter_sites.csv")
        sites = sites.loc[sites.matrix_gene.notna() & ~sites.is_target]
        site_pairs = set(zip(sites.guide_id, sites.matrix_gene))

        # ---------------- defect 1: residual variability, computed, not borrowed from the depth correlation
        meta = pd.read_csv(ROOT / DATA / "cells.csv")
        all_genes = pd.read_csv(ROOT / DATA / "genes_all.csv")["gene"]
        pool_label = pd.Series("perturbation", index=meta.index)
        for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
            for name, idx in zip(["calibration", "construction", "evaluation"],
                                 np.array_split(rng.permutation(group.index), 3)):
                pool_label.loc[idx] = name
        indices = np.fromfile(ROOT / DATA / "counts_csc_i.int32.bin", dtype="<i4")
        values = np.fromfile(ROOT / DATA / "counts_csc_x.int32.bin", dtype="<i4")
        indptr = np.fromfile(ROOT / DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)
        X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(all_genes)))
        del indices, values
        totals = meta.total_counts.to_numpy()
        CP = gr.cp10k(X, totals)
        del X
        cal = np.flatnonzero(pool_label == "calibration")
        column = pd.Index(all_genes).get_indexer(names)
        block = np.log1p(CP[cal][:, column].toarray().astype(np.float64))
        u = np.log2(totals[cal])
        u = u - u.mean()
        slope = (block * u[:, None]).sum(axis=0) / (u @ u)
        residual = block - np.outer(u, slope)
        residual_variability = residual.std(axis=0, ddof=1)
        print(f"residual variability computed on {len(cal):,} calibration cells: "
              f"{residual_variability.min():.3f} to {residual_variability.max():.3f}", flush=True)
        del block, residual, CP

        covariates = pd.DataFrame(index=names)
        covariates["log_expression"] = np.log2(cov.mean_cp10k_calibration.to_numpy() + 1e-6)
        covariates["detection_calibration"] = cov.detection_calibration.to_numpy()
        covariates["residual_variability"] = residual_variability
        covariates["depth_slope"] = cov.depth_slope_log1p_per_log2umi.to_numpy()
        covariates["depth_spearman"] = cov.depth_spearman_calibration.to_numpy()
        for c in ["gc_500", "cpg_oe_500", "dnase_500", "h3k4me3_1k", "h3k27ac_1k"]:
            covariates[c] = prom[c].to_numpy()
        covariates["log_length"] = np.log10(prom.length_bp.to_numpy().astype(float))
        complete = covariates.notna().all(axis=1).to_numpy()
        standard = covariates.copy()
        for c in COVARIATES:
            v = standard[c].to_numpy(float)
            standard[c] = (v - np.nanmean(v[complete])) / np.nanstd(v[complete])
        matrix = standard[COVARIATES].to_numpy(float)
        print(f"complete-case genes: {complete.sum():,} of {len(names):,} "
              f"({len(names) - complete.sum()} lost to missing covariates)", flush=True)

        row_of = {(r.target, r.panel): i for i, r in panel_index.iterrows()}
        targets = sorted(panel_index.target.unique())
        units = []
        for target in targets:
            panels = [p for p in ["g1", "g2", "g3", "g4"] if (target, p) in row_of]
            hit = np.vstack([log10q[row_of[(target, p)]] < np.log10(Q) for p in panels])
            sign = np.vstack([np.sign(zz[row_of[(target, p)]]) for p in panels])
            not_target = names != target
            any_response = hit.sum(axis=0) >= 1
            # ---------------- defect 2: sign-specific non-response comparators
            shared = (((hit & (sign > 0)).sum(axis=0) >= 2) | ((hit & (sign < 0)).sum(axis=0) >= 2))
            d1_response = np.flatnonzero(shared & complete & not_target)
            d1_pool = np.flatnonzero(~any_response & complete & not_target)      # moves in NO guide of this target
            if len(d1_response) >= MIN_D1:
                units.append(dict(unit=f"{target} D1", target=target, kind="D1",
                                  response=d1_response, pool=d1_pool))
            # ---------------- defect 3: D2 keeps the guide as its unit
            for k, panel in enumerate(panels):
                gid = guide_id_of.get((target, panel))
                down = hit[k] & (sign[k] < 0)
                private = down & (hit.sum(axis=0) == 1)
                carries = np.array([bool(gid) and (gid, n) in site_pairs for n in names])
                response = np.flatnonzero(private & ~carries & complete & not_target)
                pool = np.flatnonzero(~down & complete & not_target)             # not decreased by THIS guide
                if len(response) >= MIN_D2:
                    units.append(dict(unit=f"{target} {panel} D2", target=target, kind="D2",
                                      response=response, pool=pool))
        print(f"eligible units: {sum(u['kind'] == 'D1' for u in units)} D1 targets, "
              f"{sum(u['kind'] == 'D2' for u in units)} D2 guides", flush=True)

        rows, pair_rows = [], []
        for width in LADDER:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 15, int(width * 100)]))
            for u in units:
                pairs, unmatched, distances = greedy_match(u["response"], u["pool"], matrix, width, rng)
                retention = len(pairs) / len(u["response"])
                balance = {}
                if pairs:
                    r_idx = np.array([a for a, _ in pairs])
                    c_idx = np.array([b for _, b in pairs])
                    for c in COVARIATES:
                        col = standard[c].to_numpy(float)
                        balance[c] = float(np.mean(col[r_idx]) - np.mean(col[c_idx]))
                worst = max((abs(v) for v in balance.values()), default=np.nan)
                rows.append(dict(caliper=width, unit=u["unit"], kind=u["kind"], responders=len(u["response"]),
                                 matched=len(pairs), retention=retention, worst_balance=worst,
                                 median_distance=float(np.median(distances)) if distances else np.nan,
                                 passes=bool(retention >= RETENTION_LIMIT and worst <= BALANCE_LIMIT),
                                 **{f"balance_{k}": v for k, v in balance.items()}))
                if width == LADDER[-1]:
                    for (a, b), d in zip(pairs, distances):
                        pair_rows.append(dict(caliper=width, unit=u["unit"], responder=names[a],
                                              control=names[b], distance=d))
        audit = pd.DataFrame(rows)
        summary = (audit.groupby(["caliper", "kind"])
                   .agg(units=("unit", "size"), passing=("passes", "sum"),
                        min_retention=("retention", "min"), worst_balance=("worst_balance", "max"))
                   .reset_index())
        print(summary.to_string(index=False), flush=True)
        passing_width = None
        for width in LADDER:
            at = audit.loc[audit.caliper == width]
            if len(at) and bool(at.passes.all()):
                passing_width = width
                break
        print(f"narrowest width passing retention >= {RETENTION_LIMIT:.0%} and balance <= {BALANCE_LIMIT} "
              f"in EVERY eligible unit: {passing_width if passing_width else 'NONE — the attempt stops'}", flush=True)

        audit.to_csv(run.dir / "d_audit.csv", index=False)
        summary.to_csv(run.dir / "d_audit_summary.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(run.dir / "d_audit_pairs_widest.csv.gz", index=False,
                                       compression={"method": "gzip", "mtime": 0})
        write_json(run.dir / "d_audit_result.json", dict(
            stage="masked design audit; the CTCF annotation was not read in this run",
            label="re-specified after a failed feasibility check; the ladder had already been seen",
            failed_attempt=FAILED, complete_case_genes=int(complete.sum()),
            units_d1=int(sum(u["kind"] == "D1" for u in units)), units_d2=int(sum(u["kind"] == "D2" for u in units)),
            retention_limit=RETENTION_LIMIT, balance_limit=BALANCE_LIMIT, ladder=list(LADDER),
            passing_width=passing_width,
            disposition=("a corrected D may proceed at this width, but only after Amendment 2 §4's calibration suite "
                         "with the width selection reproduced inside it"
                         if passing_width else
                         "no admissible calibrated D comparison was obtained; D is not read"),
            d2_label="exploratory: no repeated-draw stability assessment is available"))
        run.finish(dict(passing_width=passing_width))


if __name__ == "__main__":
    main()
