#!/usr/bin/env python3
"""CTCF task (decision 300 §3): notebook 01.6b's 80 panels recomputed with every tested gene kept, plus the readings the
CTCF questions need. No CTCF feature is read here; this is the outcome side only.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/panels.py          # inside a Slurm job (panels.sbatch)

Readings (genes: 01.6b's universe, detected in >= 5 % of calibration controls plus the 16 targets):

* `n_matched` / `n_all`: 01.6b's panels exactly (each guide cut to its gene's N with 01.6b's seeds, fifth panel N
  evaluation controls; reference = depth-matched calibration controls / all calibration controls), every gene.
  **Gate:** hits per panel (q < 0.05, target excluded; down, up) equal 01.6b's `panel_summary.csv` for both references,
  and the target rows equal 01.6b's to 1e-9.
* `n_residual`: the same cells, log1p(CP10k) residualised on centred log2 UMI with calibration-only slopes, rank sum
  against all calibration controls (the depth-residualised variant of decision 300 §3).
* `all_matched` / `all_residual`: all cells of each guide (64), and for each a placebo group of the same size drawn from
  evaluation controls (64), against depth-matched calibration controls / residualised against all calibration controls.
* `depth_control`: the shallowest against the deepest fifth of evaluation controls (log UMI quintiles within that pool),
  a response made by depth alone (decision 300, D's depth positive control).
* gene covariates over calibration controls: mean CP10k, detection, depth sensitivity (Spearman of CP10k with log UMI),
  depth slope of log1p CP10k on log2 UMI.

Bulk arrays (panel x gene, float32) go to `data/processed/ctcf/<run_id>/` with sha256 siblings; small tables to the run
folder. Seeds: 01.6b's for its panels; `SeedSequence([20260908, 300, 1, gene, guide])` for the all-cell matching and
`[20260908, 300, 2, gene, guide]` for the placebo draws.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ctcf_panels as cp
from ogfg import guide_response as gr
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, write_json

DATA = "data/interim/K562_Day14_CRISPRi"
NB016 = "results/runs/20260929T215332Z_notebook01_6"
NB016B = "results/runs/20261021T161329Z_notebook01_6b"
SEED = 20260908
LABELS = ["g1", "g2", "g3", "g4"]
PANELS = [*LABELS, "controls"]
MIN_DETECTION, Q, DEPTH_BINS = 0.05, 0.05, 10
FIELDS = ["log2fc", "z", "log10p", "log10q", "mean_cp10k", "mean_cp10k_reference", "detected", "detected_reference"]
RESIDUAL_FIELDS = ["z", "log10p", "log10q", "mean", "mean_reference"]


def load():
    meta = pd.read_csv(ROOT / DATA / "cells.csv")
    genes = pd.read_csv(ROOT / DATA / "genes_all.csv")["gene"]
    pool = pd.Series("perturbation", index=meta.index)
    for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
        parts = np.array_split(rng.permutation(group.index), 3)
        for name, indices in zip(["calibration", "construction", "evaluation"], parts):
            pool.loc[indices] = name
    indices = np.fromfile(ROOT / DATA / "counts_csc_i.int32.bin", dtype="<i4")
    values = np.fromfile(ROOT / DATA / "counts_csc_x.int32.bin", dtype="<i4")
    indptr = np.fromfile(ROOT / DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)
    X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))
    del indices, values
    totals = meta.total_counts.to_numpy()
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals)
    CP = gr.cp10k(X, totals)
    del X
    return meta, genes, pool, CP, totals


def stack(tables, fields):
    return {f: np.stack([t[f] for t in tables]).astype(np.float32) for f in fields}


def main():
    inputs = [f"{DATA}/{n}" for n in ["cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin",
                                      "counts_csc_p.float64.bin"]]
    inputs += [f"{NB016}/guide_features.csv", f"{NB016B}/panel_summary.csv", f"{NB016B}/genes_at_q005_and_targets.csv"]
    sources = ["scripts/ctcf/panels.py", "src/ogfg/ctcf_panels.py", "src/ogfg/guide_response.py",
               "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    parameters = dict(seed=SEED, min_detection=MIN_DETECTION, q=Q, depth_bins=DEPTH_BINS, notebook_01_6_run=NB016,
                      notebook_01_6b_run=NB016B, decision="docs/decisions/300-ctcf-plan.md")
    with RunRecord("ct_panels", inputs, sources, parameters, seconds=3 * 3600) as run:
        t0 = time.time()
        meta, genes, pool, CP, totals = load()
        cal = np.flatnonzero(pool == "calibration")
        eva = np.flatnonzero(pool == "evaluation")
        detection = CP[cal].getnnz(axis=0) / len(cal)
        log_depth = np.log10(totals)
        log2_umi = np.log2(totals)
        depth_bin = gr.depth_bins(log_depth, cal, DEPTH_BINS)
        guides = pd.read_csv(ROOT / NB016 / "guide_features.csv")
        guides = guides[["gene", "guide", "guide_id", "cells", "kd"]].loc[:, lambda d: ~d.columns.duplicated()]
        GENES = sorted(guides.gene.unique())
        assert len(GENES) == 16 and len(guides) == 64
        guide_of_cell = meta.Guide.to_numpy()
        cells_of = {r.guide_id: np.flatnonzero(guide_of_cell == r.guide_id) for r in guides.itertuples()}
        assert all(len(cells_of[r.guide_id]) == r.cells for r in guides.itertuples())
        gene_index = pd.Index(genes)
        universe = np.flatnonzero((detection >= MIN_DETECTION) | gene_index.isin(GENES))
        names = genes.to_numpy()[universe]
        print(f"loaded in {time.time() - t0:.0f}s; {len(universe)} genes tested", flush=True)

        # 01.6b's draws and depth matching, exactly.
        panel_rows, references, index_rows = {}, {}, []
        for k, gene in enumerate(GENES):
            own = guides.loc[guides.gene == gene].sort_values("guide")
            n = int(own.cells.min())
            rows = {}
            for j, r in enumerate(own.itertuples()):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, k, j, 2026]))
                rows[r.guide] = np.sort(rng.choice(cells_of[r.guide_id], n, replace=False))
            rng = np.random.default_rng(np.random.SeedSequence([SEED, k, 99, 2026]))
            rows["controls"] = np.sort(rng.choice(eva, n, replace=False))
            panel_rows[gene] = rows
            for p, panel in enumerate(PANELS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, k, p, 7]))
                references[(gene, panel)] = gr.matched_reference(rows[panel], cal, depth_bin, rng)
                index_rows.append(dict(target=gene, panel=panel, N=n, reference_cells=len(references[(gene, panel)]),
                                       umi_vs_calibration=np.median(totals[rows[panel]]) / np.median(totals[cal])))
        panel_index = pd.DataFrame(index_rows)

        full_reference = gr.SortedReference(CP, cal, universe)
        matched, unmatched = [], []
        for gene in GENES:
            for panel in PANELS:
                rows = panel_rows[gene][panel]
                matched.append(gr.rank_sum(CP, rows, gr.SortedReference(CP, references[(gene, panel)], universe)))
                unmatched.append(gr.rank_sum(CP, rows, full_reference))
        print(f"01.6b panels in {time.time() - t0:.0f}s", flush=True)

        # Gate against 01.6b.
        old = pd.read_csv(ROOT / NB016B / "panel_summary.csv")
        old_targets = pd.read_csv(ROOT / NB016B / "genes_at_q005_and_targets.csv")
        target_pos = {g: int(np.flatnonzero(names == g)[0]) for g in GENES}
        gate_rows = []
        for i, r in panel_index.iterrows():
            keep = np.arange(len(names)) != target_pos[r.target]
            m, a = matched[i], unmatched[i]
            hit_m = (m["log10q"] < np.log10(Q)) & keep
            hit_a = (a["log10q"] < np.log10(Q)) & keep
            o = old.loc[(old.gene == r.target) & (old.panel == r.panel)].iloc[0]
            t = old_targets.loc[(old_targets.target == r.target) & (old_targets.panel == r.panel)
                                & (old_targets.gene == r.target)].iloc[0]
            gate_rows.append(dict(target=r.target, panel=r.panel, hits=int(hit_m.sum()), hits_01_6b=int(o.hits),
                                  down=int((hit_m & (m["z"] < 0)).sum()), down_01_6b=int(o.down),
                                  hits_all=int(hit_a.sum()), hits_all_01_6b=int(o["hits, all calibration"]),
                                  target_z_diff=abs(float(m["z"][target_pos[r.target]]) - float(t.z)),
                                  target_log2fc_diff=abs(float(m["log2fc"][target_pos[r.target]]) - float(t.log2fc))))
        gate = pd.DataFrame(gate_rows)
        gate_ok = bool((gate.hits == gate.hits_01_6b).all() and (gate.down == gate.down_01_6b).all()
                       and (gate.hits_all == gate.hits_all_01_6b).all() and gate.target_z_diff.max() < 1e-9
                       and gate.target_log2fc_diff.max() < 1e-9)
        gate.to_csv(run.dir / "gate_against_01_6b.csv", index=False)
        print(f"gate against 01.6b: {'PASSED' if gate_ok else 'FAILED'}", flush=True)
        if not gate_ok:
            raise AssertionError("the recomputed panels differ from 01.6b; see gate_against_01_6b.csv")

        # Depth-residualised reading on the same cells.
        cal_block = cp.log1p_block(CP, cal, universe)
        slope, centre = cp.depth_slope(cal_block, log2_umi[cal])
        cal_resid = cp.depth_residual(cal_block, log2_umi[cal], slope, centre)
        del cal_block
        residual = []
        for gene in GENES:
            for panel in PANELS:
                rows = panel_rows[gene][panel]
                block = cp.depth_residual(cp.log1p_block(CP, rows, universe), log2_umi[rows], slope, centre)
                residual.append(cp.rank_sum_dense(block, cal_resid))
        print(f"residual panels in {time.time() - t0:.0f}s", flush=True)

        # All cells of each guide, and a same-size placebo from evaluation controls.
        all_index, all_matched, all_residual = [], [], []
        for k, gene in enumerate(GENES):
            own = guides.loc[guides.gene == gene].sort_values("guide")
            for j, r in enumerate(own.itertuples()):
                rows = np.sort(cells_of[r.guide_id])
                rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 2, k, j]))
                placebo = np.sort(rng.choice(eva, len(rows), replace=False))
                for kind, group in [("guide", rows), ("placebo", placebo)]:
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 1, k, j, int(kind == "placebo")]))
                    ref = gr.matched_reference(group, cal, depth_bin, rng)
                    all_matched.append(gr.rank_sum(CP, group, gr.SortedReference(CP, ref, universe)))
                    block = cp.depth_residual(cp.log1p_block(CP, group, universe), log2_umi[group], slope, centre)
                    all_residual.append(cp.rank_sum_dense(block, cal_resid))
                    all_index.append(dict(target=gene, guide=r.guide, guide_id=r.guide_id, kind=kind, cells=len(group),
                                          reference_cells=len(ref),
                                          umi_vs_calibration=np.median(totals[group]) / np.median(totals[cal])))
        all_index = pd.DataFrame(all_index)
        print(f"all-cell readings in {time.time() - t0:.0f}s", flush=True)

        # Depth positive control: shallowest vs deepest fifth of evaluation controls.
        edges = np.quantile(log_depth[eva], [0.2, 0.8])
        shallow, deep = eva[log_depth[eva] <= edges[0]], eva[log_depth[eva] >= edges[1]]
        depth_control = gr.rank_sum(CP, shallow, gr.SortedReference(CP, deep, universe))

        covariates = pd.DataFrame({
            "gene": names, "mean_cp10k_calibration": full_reference.mean,
            "detection_calibration": 1.0 - full_reference.zeros / full_reference.n,
            "depth_spearman_calibration": cp.depth_sensitivity(CP, cal, universe, log_depth),
            "depth_slope_log1p_per_log2umi": slope,
            "depth_control_z": depth_control["z"], "depth_control_log10q": depth_control["log10q"],
            "depth_control_log2fc": depth_control["log2fc"]})

        bulk = ROOT / "data/processed/ctcf" / run.dir.name
        bulk.mkdir(parents=True, exist_ok=False)
        external = []
        for name, tables, fields in [("n_matched", matched, FIELDS), ("n_all", unmatched, FIELDS),
                                     ("n_residual", residual, RESIDUAL_FIELDS),
                                     ("all_matched", all_matched, FIELDS), ("all_residual", all_residual, RESIDUAL_FIELDS)]:
            path = bulk / f"{name}.npz"
            np.savez_compressed(path, genes=names, **stack(tables, fields))
            external.append(path.relative_to(ROOT))
        panel_index.to_csv(run.dir / "panel_index.csv", index=False)
        all_index.to_csv(run.dir / "all_cells_index.csv", index=False)
        covariates.to_csv(run.dir / "gene_covariates.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        write_json(run.dir / "readme.json", dict(
            bulk_directory=str(bulk.relative_to(ROOT)), panel_order="rows of n_* arrays follow panel_index.csv; rows of "
            "all_* arrays follow all_cells_index.csv; columns follow `genes`", gate_passed=gate_ok,
            genes_tested=int(len(universe)), calibration_cells=int(len(cal)), evaluation_cells=int(len(eva)),
            depth_control=dict(shallow_cells=int(len(shallow)), deep_cells=int(len(deep)),
                               genes_at_q005=int((depth_control["log10q"] < np.log10(Q)).sum())),
            bulk_sha256={str(p): sha256_file(ROOT / p) for p in external}))
        run.finish(dict(gate_passed=gate_ok, genes_tested=int(len(universe))), external_outputs=external)


if __name__ == "__main__":
    main()
