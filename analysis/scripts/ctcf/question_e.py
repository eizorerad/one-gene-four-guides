#!/usr/bin/env python3
"""CTCF task, question E(a): does any guide's cells show less CTCF mRNA than depth-matched controls?

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_e.py      # inside a Slurm job (question_e.sbatch)

Decision 300 as amended by consultations 301 and 303: **E(a) is the primary E endpoint**, named "CTCF-mRNA decrease".

* All cells of each guide against depth-matched calibration controls, the Wilcoxon rank-sum reading already computed
  for every gene by the panels run (`all_matched`), read out at CTCF's row.
* **The direction is fixed in advance: only z < 0 counts.** A significant increase is not a candidate.
* Family: BH over the 64 guides. Beside it, the 64 same-size placebo groups drawn from evaluation controls in the same
  run, which say what this reading does when there is no perturbation.
* Power by **binomial thinning** of CTCF counts in control cells: each cell's CTCF UMIs are thinned to 90 %, 80 %,
  70 % and 50 %, the thinned group is tested exactly as a guide would be, and the share detected at the same BH
  threshold is the power against a planted CTCF-mRNA loss of that size.

Cohesin transcripts (RAD21, SMC1A, SMC3, STAG1, STAG2, NIPBL) are read out descriptively in the same way; they are not
in the family and no candidate rests on them.

Nothing here claims CTCF protein, occupancy or loop disruption: this endpoint is about the transcript only.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ctcf_panels as cp
from ogfg import guide_context as gc
from ogfg import guide_response as gr
from ogfg.run_record import RunRecord, write_json

DATA = "data/interim/K562_Day14_CRISPRi"
PANELS = "results/runs/20261029T190142Z_ct_panels"
NB016 = "results/runs/20260929T215332Z_notebook01_6"
SEED = 20260908
Q = 0.05
DEPTH_BINS = 10
FACTORS = ["CTCF", "RAD21", "SMC1A", "SMC3", "STAG1", "STAG2", "NIPBL"]
THINNING = (0.9, 0.8, 0.7, 0.5)
THIN_REPEATS = 40


def main():
    bulk = json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
    inputs = [f"{DATA}/{n}" for n in ["cells.csv", "genes_all.csv", "counts_csc_i.int32.bin",
                                      "counts_csc_x.int32.bin", "counts_csc_p.float64.bin"]]
    inputs += [f"{PANELS}/readme.json", f"{PANELS}/all_cells_index.csv", f"{bulk}/all_matched.npz",
               f"{PANELS}/gene_covariates.csv.gz", f"{NB016}/guide_features.csv"]
    sources = ["scripts/ctcf/question_e.py", "src/ogfg/ctcf_panels.py", "src/ogfg/guide_response.py",
               "src/ogfg/guide_context.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    parameters = dict(q=Q, factors=FACTORS, thinning=list(THINNING), thin_repeats=THIN_REPEATS, seed=SEED,
                      panels_run=PANELS, decision="docs/decisions/300-ctcf-plan.md",
                      direction="fixed in advance: only z < 0 counts as a CTCF-mRNA decrease")
    with RunRecord("ct_e", inputs, sources, parameters, seconds=3 * 3600) as run:
        index = pd.read_csv(ROOT / PANELS / "all_cells_index.csv")
        with np.load(ROOT / bulk / "all_matched.npz", allow_pickle=True) as z:
            names = list(z["genes"])
            zz, log10q, log2fc, detected = z["z"], z["log10q"], z["log2fc"], z["detected"]
        position = {n: i for i, n in enumerate(names)}
        missing = [f for f in FACTORS if f not in position]
        present = [f for f in FACTORS if f in position]
        print(f"factors present in the tested universe: {present}; absent: {missing}", flush=True)

        rows = []
        for i, r in index.iterrows():
            row = dict(target=r.target, guide=r.guide, kind=r.kind, cells=int(r.cells),
                       reference_cells=int(r.reference_cells))
            for f in present:
                j = position[f]
                row[f"{f}_z"] = float(zz[i, j])
                row[f"{f}_log2fc"] = float(log2fc[i, j])
                row[f"{f}_detected"] = float(detected[i, j])
            rows.append(row)
        table = pd.DataFrame(rows)
        guides = table.loc[table.kind == "guide"].reset_index(drop=True)
        placebo = table.loc[table.kind == "placebo"].reset_index(drop=True)

        # ---------------------------------------------------------------- E(a): the family of 64, direction fixed
        def one_sided_down(z_values):
            """One-sided p for a decrease: the fixed direction means an increase can never be a candidate."""
            return stats.norm.cdf(np.asarray(z_values, dtype=float))

        ea = pd.DataFrame({"target": guides.target, "guide": guides.guide, "cells": guides.cells,
                           "z": guides.CTCF_z, "log2fc": guides.CTCF_log2fc, "detected": guides.CTCF_detected})
        ea["p_one_sided_down"] = one_sided_down(ea.z)
        ea["q_bh"] = gc.benjamini_hochberg(ea.p_one_sided_down.to_numpy())
        ea["candidate"] = (ea.q_bh < Q) & (ea.z < 0)
        placebo_p = one_sided_down(placebo.CTCF_z)
        placebo_q = gc.benjamini_hochberg(placebo_p)
        print(f"E(a): {int(ea.candidate.sum())} of 64 guides reach q < {Q} with z < 0; "
              f"placebo groups reaching it: {int(((placebo_q < Q) & (placebo.CTCF_z < 0)).sum())} of {len(placebo)}",
              flush=True)
        print(f"  CTCF z over the 64 guides: {ea.z.min():+.2f} to {ea.z.max():+.2f} (median {ea.z.median():+.2f}); "
              f"placebo {placebo.CTCF_z.min():+.2f} to {placebo.CTCF_z.max():+.2f}", flush=True)
        print(f"  CTCF detection in guide cells: {ea.detected.min():.3f} to {ea.detected.max():.3f}", flush=True)

        # ---------------------------------------------------------------- power by binomial thinning
        meta = pd.read_csv(ROOT / DATA / "cells.csv")
        gene_names = pd.read_csv(ROOT / DATA / "genes_all.csv")["gene"]
        pool = pd.Series("perturbation", index=meta.index)
        for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
            parts = np.array_split(rng.permutation(group.index), 3)
            for name, indices in zip(["calibration", "construction", "evaluation"], parts):
                pool.loc[indices] = name
        indices = np.fromfile(ROOT / DATA / "counts_csc_i.int32.bin", dtype="<i4")
        values = np.fromfile(ROOT / DATA / "counts_csc_x.int32.bin", dtype="<i4")
        indptr = np.fromfile(ROOT / DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)
        X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(gene_names)))
        del indices, values
        totals = meta.total_counts.to_numpy()
        cal = np.flatnonzero(pool == "calibration")
        eva = np.flatnonzero(pool == "evaluation")
        depth_bin = gr.depth_bins(np.log10(totals), cal, DEPTH_BINS)
        ctcf_col = int(np.flatnonzero(gene_names.to_numpy() == "CTCF")[0])
        universe = np.array([ctcf_col])
        median_cells = int(np.median(guides.cells))
        counts = np.asarray(X[:, ctcf_col].todense()).ravel().astype(np.int64)
        print(f"CTCF counts: {counts.sum():,} UMI over {len(counts):,} cells; "
              f"carried by {(counts > 0).mean():.1%} of cells; median guide size {median_cells}", flush=True)

        power_rows = []
        for keep in THINNING:
            detections = 0
            for rep in range(THIN_REPEATS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 10, int(keep * 100), rep]))
                group = np.sort(rng.choice(eva, median_cells, replace=False))
                thinned_counts = rng.binomial(counts[group], keep)
                new_totals = totals[group] - (counts[group] - thinned_counts)
                # one-gene CP10k for the thinned group against the usual depth-matched reference
                ref = gr.matched_reference(group, cal, depth_bin, rng)
                group_cp = 1e4 * thinned_counts / new_totals
                ref_cp = 1e4 * counts[ref] / totals[ref]
                out = cp.rank_sum_dense(group_cp[:, None], ref_cp[:, None])
                # the planted guide is put into the real family of 64: BH over its p together with the 63 observed
                # guide p-values, so the detection rule is exactly the one E(a) applies.
                family = np.r_[float(stats.norm.cdf(out["z"][0])), ea.p_one_sided_down.to_numpy()[:63]]
                detections += bool(gc.benjamini_hochberg(family)[0] < Q)
            power_rows.append(dict(kept_fraction=keep, repeats=THIN_REPEATS, detected=detections,
                                   power=detections / THIN_REPEATS))
            print(f"  thinning to {keep:.0%} of CTCF UMIs: detected in {detections}/{THIN_REPEATS}", flush=True)
        power = pd.DataFrame(power_rows)

        # ---------------------------------------------------------------- cohesin, descriptive
        cohesin_rows = []
        for f in present:
            if f == "CTCF":
                continue
            p = one_sided_down(guides[f"{f}_z"])
            q = gc.benjamini_hochberg(p)
            cohesin_rows.append(dict(factor=f, guides_q05_down=int(((q < Q) & (guides[f"{f}_z"] < 0)).sum()),
                                     z_min=float(guides[f"{f}_z"].min()), z_max=float(guides[f"{f}_z"].max()),
                                     detection_median=float(guides[f"{f}_detected"].median())))
        cohesin = pd.DataFrame(cohesin_rows)
        print(cohesin.to_string(index=False), flush=True)

        ea.to_csv(run.dir / "ea_ctcf_mrna.csv", index=False)
        placebo.assign(p_one_sided_down=placebo_p, q_bh=placebo_q).to_csv(run.dir / "ea_placebo.csv", index=False)
        power.to_csv(run.dir / "ea_power_thinning.csv", index=False)
        cohesin.to_csv(run.dir / "e_cohesin_descriptive.csv", index=False)
        table.to_csv(run.dir / "e_factor_readings.csv", index=False)
        write_json(run.dir / "e_result.json", dict(
            endpoint="E(a), CTCF-mRNA decrease; the direction z < 0 was fixed before the reading",
            candidates=int(ea.candidate.sum()),
            placebo_candidates=int(((placebo_q < Q) & (placebo.CTCF_z < 0)).sum()),
            z_range=[float(ea.z.min()), float(ea.z.max())], z_median=float(ea.z.median()),
            smallest_q=float(ea.q_bh.min()), most_negative_guide=str(ea.loc[ea.z.idxmin(), "target"]) + " " +
            str(ea.loc[ea.z.idxmin(), "guide"]),
            ctcf_detection_in_guide_cells=[float(ea.detected.min()), float(ea.detected.max())],
            ctcf_umi_total=int(counts.sum()), ctcf_bearing_cell_share=float((counts > 0).mean()),
            power_by_thinning={str(r.kept_fraction): r.power for r in power.itertuples()},
            factors_absent_from_universe=missing,
            caveat="the transcript only: this says nothing about CTCF protein, occupancy, or loop disruption"))
        run.finish(dict(candidates=int(ea.candidate.sum())))


if __name__ == "__main__":
    main()
