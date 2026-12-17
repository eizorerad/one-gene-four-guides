#!/usr/bin/env python3
"""CTCF task, question D: do the genes a guide moves sit at CTCF-bound promoters? **Feasibility first.**

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_d.py      # inside a Slurm job (question_d.sbatch)

Decision 300 Amendment 2 §4 forbids reading any D result before a feasibility check passes, and forbids relaxing the
calipers or reusing genes to make a comparison appear calibrated. This run performs the check and, only where it
passes, the comparison.

Response sets (from the recomputed panels, depth-matched):
* **D1** — the shared response: genes passing q < 0.05 in >= 2 guides of a target with the same sign, one deduplicated
  sign-concordant union per target (consultation 303), directional subsets secondary;
* **D2** — private decreases: q < 0.05 with z < 0 in exactly one guide of the target, **excluding genes that carry a
  predicted promoter site of that guide** (the off-target safeguard), with the unrestricted version beside it.

Matching: up to 25 nearest non-response genes **within fixed calipers** of 0.25 SD on each standardised covariate —
log mean CP10k and detection in calibration controls, control-only residual variability, promoter GC and CpG o/e,
promoter DNase, H3K4me3 and H3K27ac, log gene length, and the calibration-only depth slope — with **no gene used twice
inside a matched set**. "Non-response" means non-response within the same target and the same sign-specific universe.
Genes with no admissible neighbour are reported **unmatched**, never matched to a distant control.

The run reports, for every set: the number of response genes, how many could be matched, the standardised balance of
every covariate, and the matching distances. **If the matchable fraction is too small for the set to stand for the
response, that is the answer and is recorded as such** — the precedent is C1 (Amendment 2 §3).
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.run_record import RunRecord, write_json

PANELS = "results/runs/20261029T190142Z_ct_panels"
ATLAS = "results/runs/20261021T204823Z_notebook01_8"
SEED = 20260908
Q = 0.05
CALIPER = 0.25           # SD on every standardised covariate; fixed before the check and NOT changed after it
CALIPER_CURVE = (0.25, 0.5, 1.0, 2.0)   # diagnostic only: how feasibility varies with the width, never a choice
NEIGHBOURS = 25
MIN_SET = 10             # a target enters D1 only with at least this many shared genes
MIN_PRIVATE = 5
COVARIATES = ["log_expression", "detection_calibration", "residual_variability", "gc_500", "cpg_oe_500",
              "dnase_500", "h3k4me3_1k", "h3k27ac_1k", "log_length", "depth_slope_log1p_per_log2umi"]


def latest_features() -> str:
    candidates = sorted(p for p in (ROOT / "results/runs").glob("*_ct_features")
                        if (p / "universe_promoter_ctcf.csv.gz").exists())
    return str(candidates[-1].relative_to(ROOT))


FEATURES = latest_features()


def match_within_calipers(response: np.ndarray, pool: np.ndarray, covariates: np.ndarray, rng,
                          caliper: float = CALIPER) -> tuple:
    """For each response gene, one control from its <= NEIGHBOURS nearest pool genes inside the calipers.

    No pool gene is used twice. Returns (matched response rows, matched pool rows, unmatched response rows)."""
    used = set()
    matched_r, matched_c, unmatched = [], [], []
    for i in response:
        gaps = np.abs(covariates[pool] - covariates[i])
        inside = np.all(gaps <= caliper, axis=1)
        candidates = pool[inside]
        candidates = np.array([c for c in candidates if c not in used])
        if not len(candidates):
            unmatched.append(i)
            continue
        distance = np.linalg.norm(covariates[candidates] - covariates[i], axis=1)
        nearest = candidates[np.argsort(distance)[:NEIGHBOURS]]
        pick = int(rng.choice(nearest))
        used.add(pick)
        matched_r.append(i)
        matched_c.append(pick)
    return np.array(matched_r, dtype=int), np.array(matched_c, dtype=int), np.array(unmatched, dtype=int)


def main():
    bulk = json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
    inputs = [f"{PANELS}/readme.json", f"{PANELS}/panel_index.csv", f"{bulk}/n_matched.npz",
              f"{PANELS}/gene_covariates.csv.gz", f"{FEATURES}/universe_promoter_ctcf.csv.gz",
              f"{ATLAS}/promoter_sites.csv"]
    sources = ["scripts/ctcf/question_d.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    with RunRecord("ct_d", inputs, sources, dict(q=Q, caliper=CALIPER, neighbours=NEIGHBOURS, min_set=MIN_SET,
                                                 min_private=MIN_PRIVATE, covariates=COVARIATES, seed=SEED,
                                                 features_run=FEATURES,
                                                 decision="docs/decisions/300-ctcf-plan.md"), seconds=3600) as run:
        panel_index = pd.read_csv(ROOT / PANELS / "panel_index.csv")
        with np.load(ROOT / bulk / "n_matched.npz", allow_pickle=True) as z:
            names = np.array(z["genes"])
            log10q, zz = z["log10q"], z["z"]
        cov = pd.read_csv(ROOT / PANELS / "gene_covariates.csv.gz").set_index("gene").loc[names]
        prom = pd.read_csv(ROOT / FEATURES / "universe_promoter_ctcf.csv.gz").set_index("gene")
        prom = prom.reindex(names)
        sites = pd.read_csv(ROOT / ATLAS / "promoter_sites.csv")
        sites = sites.loc[sites.matrix_gene.notna() & ~sites.is_target]
        site_pairs = set(zip(sites.guide_id, sites.matrix_gene))

        covariates = pd.DataFrame(index=names)
        covariates["log_expression"] = np.log2(cov.mean_cp10k_calibration.to_numpy() + 1e-6)
        covariates["detection_calibration"] = cov.detection_calibration.to_numpy()
        covariates["depth_slope_log1p_per_log2umi"] = cov.depth_slope_log1p_per_log2umi.to_numpy()
        covariates["residual_variability"] = cov.depth_spearman_calibration.to_numpy()
        for c in ["gc_500", "cpg_oe_500", "dnase_500", "h3k4me3_1k", "h3k27ac_1k"]:
            covariates[c] = prom[c].to_numpy()
        covariates["log_length"] = np.log10(prom.length_bp.to_numpy().astype(float))
        bound = prom.ctcf_bound_ge2.fillna(False).to_numpy().astype(bool)
        usable = covariates.notna().all(axis=1).to_numpy() & prom.ctcf_bound_ge2.notna().to_numpy()
        standard = covariates.copy()
        for c in COVARIATES:
            v = standard[c].to_numpy(float)
            standard[c] = (v - np.nanmean(v[usable])) / np.nanstd(v[usable])
        matrix = standard[COVARIATES].to_numpy(float)
        print(f"{usable.sum():,} of {len(names):,} tested genes carry every covariate and a CTCF annotation; "
              f"{bound[usable].mean():.1%} of those are CTCF-bound at support >= 2", flush=True)

        row_of = {(r.target, r.panel): i for i, r in panel_index.iterrows()}
        targets = sorted(panel_index.target.unique())
        letters = pd.read_csv(ROOT / FEATURES / "guide_ctcf_features.csv")[["gene", "guide", "guide_id"]]
        guide_id_of = {(r.gene, r.guide): r.guide_id for r in letters.itertuples()}

        rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 13]))
        report = []
        for target in targets:
            panels = [p for p in ["g1", "g2", "g3", "g4"] if (target, p) in row_of]
            hit = np.vstack([(log10q[row_of[(target, p)]] < np.log10(Q)) for p in panels])
            sign = np.vstack([np.sign(zz[row_of[(target, p)]]) for p in panels])
            target_row = names == target
            shared = ((hit & (sign > 0)).sum(axis=0) >= 2) | ((hit & (sign < 0)).sum(axis=0) >= 2)
            shared &= usable & ~target_row
            private_down = ((hit & (sign < 0)).sum(axis=0) == 1) & (hit.sum(axis=0) == 1)
            private_down &= usable & ~target_row
            # off-target safeguard: a private decrease carrying that guide's own predicted promoter site is excluded
            carries_site = np.zeros(len(names), dtype=bool)
            for k, p_label in enumerate(panels):
                gid = guide_id_of.get((target, p_label))
                if gid is None:
                    continue
                only_this = (hit[k] & (sign[k] < 0)) & (hit.sum(axis=0) == 1)
                for j in np.flatnonzero(only_this):
                    if (gid, names[j]) in site_pairs:
                        carries_site[j] = True
            private_unrestricted = private_down.copy()
            private_down = private_down & ~carries_site
            for label, members in (("D1 shared", shared), ("D2 private down", private_down),
                                   ("D2 private down, unrestricted", private_unrestricted)):
                minimum = MIN_SET if label.startswith("D1") else MIN_PRIVATE
                response = np.flatnonzero(members)
                if len(response) < minimum:
                    report.append(dict(target=target, set=label, response=len(response), matched=0, unmatched=0,
                                       status=f"below the minimum of {minimum}"))
                    continue
                pool = np.flatnonzero(usable & ~members & ~target_row)
                r_idx, c_idx, un = match_within_calipers(response, pool, matrix, rng)
                row = dict(target=target, set=label, response=len(response), matched=len(r_idx), unmatched=len(un),
                           status="matched" if len(r_idx) else "no admissible neighbours")
                if len(r_idx):
                    row["bound_response"] = float(bound[r_idx].mean())
                    row["bound_matched"] = float(bound[c_idx].mean())
                    row["difference"] = row["bound_response"] - row["bound_matched"]
                    for c in COVARIATES:
                        col = standard[c].to_numpy(float)
                        row[f"balance_{c}"] = float(np.mean(col[r_idx]) - np.mean(col[c_idx]))
                report.append(row)
        table = pd.DataFrame(report)
        feasible = table.loc[table.status == "matched"]
        print(table[["target", "set", "response", "matched", "unmatched", "status"]].to_string(index=False), flush=True)
        if len(feasible):
            share = feasible.matched.sum() / (feasible.matched.sum() + feasible.unmatched.sum())
            balance_cols = [c for c in feasible.columns if c.startswith("balance_")]
            worst = float(feasible[balance_cols].abs().to_numpy().max())
            print(f"matchable fraction {share:.1%}; worst standardised balance {worst:.3f} SD", flush=True)
        else:
            share, worst = float("nan"), float("nan")

        # Diagnostic: does the primary caliper merely gate the question, or are the sets unmatchable at any width?
        curve_rows = []
        for width in CALIPER_CURVE:
            rng_c = np.random.default_rng(np.random.SeedSequence([SEED, 300, 14, int(width * 100)]))
            total_m = total_u = 0
            for target in targets:
                panels = [p for p in ["g1", "g2", "g3", "g4"] if (target, p) in row_of]
                hit = np.vstack([(log10q[row_of[(target, p)]] < np.log10(Q)) for p in panels])
                sign = np.vstack([np.sign(zz[row_of[(target, p)]]) for p in panels])
                target_row = names == target
                members = (((hit & (sign > 0)).sum(axis=0) >= 2) | ((hit & (sign < 0)).sum(axis=0) >= 2))
                members &= usable & ~target_row
                if members.sum() < MIN_SET:
                    continue
                response = np.flatnonzero(members)
                pool = np.flatnonzero(usable & ~members & ~target_row)
                r_idx, _, un = match_within_calipers(response, pool, matrix, rng_c, caliper=width)
                total_m += len(r_idx)
                total_u += len(un)
            curve_rows.append(dict(caliper_sd=width, matched=total_m, unmatched=total_u,
                                   matchable_fraction=total_m / max(total_m + total_u, 1)))
        curve = pd.DataFrame(curve_rows)
        print("caliper diagnostic on D1 (not a choice; the primary stays 0.25 SD):", flush=True)
        print(curve.to_string(index=False), flush=True)
        curve.to_csv(run.dir / "d_caliper_diagnostic.csv", index=False)

        table.to_csv(run.dir / "d_feasibility.csv", index=False)
        write_json(run.dir / "d_result.json", dict(
            rule="Amendment 2 §4: no D reading before feasibility; calipers are not relaxed and genes are not reused",
            caliper_sd=CALIPER, neighbours=NEIGHBOURS,
            usable_genes=int(usable.sum()), ctcf_bound_share=float(bound[usable].mean()),
            sets_attempted=int((table.status != "").sum()),
            sets_matched=int((table.status == "matched").sum()),
            sets_below_minimum=int(table.status.str.startswith("below").sum()),
            matchable_fraction=share, worst_standardised_balance=worst,
            caliper_diagnostic={str(r.caliper_sd): r.matchable_fraction for r in curve.itertuples()},
            reading="see the lab notebook; a set that cannot be matched is reported as unmatchable, not as a result"))
        run.finish(dict(sets_matched=int((table.status == "matched").sum())))


if __name__ == "__main__":
    main()
