#!/usr/bin/env python3
"""CTCF task, question E(c): does any guide's response resemble the Replogle CTCF knockdown profile?

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_ec.py    # inside a Slurm job

Decision 300 Amendment 1 §4 and Amendment 2 §5. E(c) is named **"similarity to the weak Replogle CTCF profile"** and
is **inferential only if its composition-matched null passes a size check on control pseudo-guides**. Otherwise it is
reported descriptively and the notebook says a CTCF-specific resemblance test was unavailable.

* Statistic: Pearson correlation between a guide's gene-level rank-sum z and the Replogle CTCF row, over the genes
  shared by both, reported **raw and after removing the common axis** (the first k PCs of the knockdown x gene matrix,
  k by parallel analysis as in notebook 01.10's M5) — both together, because consultation 301 verified that PC removal
  can *create* cohesin matches (SH3KBP1 g3: SMC3 -0.006 raw -> +0.156 after).
* The intended target's transcript is excluded from each guide's query; CTCF's own transcript is excluded from the
  statistic, so E(a) cannot drive E(c).
* Null: **composition-matched** reference profiles — rows of the knockdown matrix matched to CTCF on the number of
  cells and on knockdown strength decile — which asks whether the resemblance is to CTCF specifically rather than to
  any weak profile.
* **Size check (the admission gate):** the complete procedure is run on the 64 placebo groups. The share of placebo
  groups called at BH q < 0.05 is the empirical size; if it exceeds 0.10 the statistic is not admitted as inferential.
"""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import guide_context as gc
from ogfg.run_record import RunRecord, write_json

PANELS = "results/runs/20261029T190142Z_ct_panels"
REPLOGLE = "data/raw/replogle2022_figshare_20029387/K562_gwps_normalized_bulk_01.h5ad"
SEED = 20260908
Q = 0.05
SIZE_LIMIT = 0.10          # declared before the check: empirical size above this and E(c) is not inferential
N_MATCHED = 300            # composition-matched reference profiles
K_CAP, PA_PERMUTATIONS, N_COMPONENTS = 10, 3, 15


def main():
    bulk = json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
    inputs = [f"{PANELS}/readme.json", f"{PANELS}/all_cells_index.csv", f"{bulk}/all_matched.npz", REPLOGLE]
    sources = ["scripts/ctcf/question_ec.py", "src/ogfg/guide_context.py", "src/ogfg/run_record.py",
               "src/ogfg/manifest.py"]
    parameters = dict(q=Q, size_limit=SIZE_LIMIT, n_matched=N_MATCHED, k_cap=K_CAP, seed=SEED, panels_run=PANELS,
                      gate="inferential only if the empirical size on placebo groups is at most the size limit",
                      decision="docs/decisions/300-ctcf-plan.md")
    with RunRecord("ct_ec", inputs, sources, parameters, seconds=3 * 3600) as run:
        index = pd.read_csv(ROOT / PANELS / "all_cells_index.csv")
        with np.load(ROOT / bulk / "all_matched.npz", allow_pickle=True) as z:
            names = np.array(z["genes"])
            zz = z["z"]

        with h5py.File(ROOT / REPLOGLE, "r") as f:
            var, obs = f["var"], f["obs"]
            gene_names = f["var"]["__categories"]["gene_name"][:].astype(str)[var["gene_name"][:]]
            perturbations = obs[obs.attrs["_index"]][:].astype(str)
            cells = obs["num_cells_filtered"][:]
            fold = obs["fold_expr"][:]
            X = f["X"][:]
        symbol_of = np.array([p.split("_")[1] for p in perturbations])
        ctcf_rows = np.flatnonzero(symbol_of == "CTCF")
        assert len(ctcf_rows) == 1
        ctcf_row = int(ctcf_rows[0])
        print(f"Replogle: {X.shape[0]:,} knockdowns x {X.shape[1]:,} genes; CTCF row {ctcf_row} "
              f"({cells[ctcf_row]:.0f} cells, fold_expr {fold[ctcf_row]:.3f})", flush=True)

        # Replogle's var carries duplicate symbols (one per Ensembl id); keep each symbol's first column.
        first_column = {}
        for column, symbol in enumerate(gene_names):
            first_column.setdefault(symbol, column)
        duplicates = len(gene_names) - len(first_column)
        # 73 of the 8,248 columns carry non-finite values (6,881 entries); they cannot enter a correlation or an SVD.
        finite_column = np.isfinite(X).all(axis=0)
        dropped_non_finite = sorted({g for g, c in first_column.items() if not finite_column[c]} & set(names))
        shared = np.array(sorted((set(names) & set(first_column)) - set(dropped_non_finite)))
        ours = pd.Index(names).get_indexer(shared)
        theirs = np.array([first_column[g] for g in shared])
        print(f"Replogle symbols: {len(first_column):,} distinct of {len(gene_names):,} columns "
              f"({duplicates} duplicate symbols, first column kept); "
              f"{int((~finite_column).sum())} columns hold non-finite values, "
              f"{len(dropped_non_finite)} of them shared with our universe and dropped", flush=True)
        keep = (shared != "CTCF")                   # CTCF's own transcript never enters the statistic
        ours, theirs, shared = ours[keep], theirs[keep], shared[keep]
        print(f"{len(shared):,} genes shared by both matrices (CTCF's own transcript excluded)", flush=True)

        # common axis: parallel analysis on the knockdown x gene matrix, as M5 did
        centred = X[:, theirs] - X[:, theirs].mean(axis=0)
        u, s, vt = np.linalg.svd(centred, full_matrices=False)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 16]))
        permuted_max = np.zeros(N_COMPONENTS)
        for _ in range(PA_PERMUTATIONS):
            shuffled = np.apply_along_axis(rng.permutation, 0, centred)
            ss = np.linalg.svd(shuffled, compute_uv=False)[:N_COMPONENTS]
            permuted_max = np.maximum(permuted_max, ss)
        k = int(min(K_CAP, np.sum(s[:N_COMPONENTS] > permuted_max)))
        basis = vt[:k]
        print(f"parallel analysis keeps k = {k} components for the common axis", flush=True)

        def residual(vector):
            return vector - basis.T @ (basis @ vector) if k else vector

        ctcf_raw = centred[ctcf_row]
        ctcf_axis = residual(ctcf_raw)

        # composition-matched references: similar cell count and knockdown strength, excluding CTCF itself
        order = np.argsort(np.abs(cells - cells[ctcf_row]) / max(cells[ctcf_row], 1)
                           + np.abs(fold - fold[ctcf_row]))
        matched_rows = [int(i) for i in order if i != ctcf_row][:N_MATCHED]
        matched_raw = centred[matched_rows]
        matched_axis = np.array([residual(v) for v in matched_raw])
        print(f"{len(matched_rows)} composition-matched reference profiles "
              f"(cells {cells[matched_rows].min():.0f}-{cells[matched_rows].max():.0f}, "
              f"fold_expr {fold[matched_rows].min():.3f}-{fold[matched_rows].max():.3f})", flush=True)

        def correlate(a, b):
            a = a - a.mean()
            b = b - b.mean()
            denominator = np.sqrt((a @ a) * (b @ b))
            return float(a @ b / denominator) if denominator > 0 else 0.0

        rows = []
        for i, r in index.iterrows():
            query = zz[i, ours].astype(np.float64)
            if r.kind == "guide":                      # the intended target never enters its own query
                hit = np.flatnonzero(shared == r.target)
                if len(hit):
                    query = query.copy()
                    query[hit[0]] = 0.0
            q_axis = residual(query)
            raw = correlate(query, ctcf_raw)
            axis = correlate(q_axis, ctcf_axis)
            null_raw = np.array([correlate(query, m) for m in matched_raw])
            null_axis = np.array([correlate(q_axis, m) for m in matched_axis])
            rows.append(dict(target=r.target, guide=r.guide, kind=r.kind, r_raw=raw, r_axis=axis,
                             p_raw=(1 + int((null_raw >= raw).sum())) / (1 + len(null_raw)),
                             p_axis=(1 + int((null_axis >= axis).sum())) / (1 + len(null_axis)),
                             null_axis_mean=float(null_axis.mean()), null_axis_sd=float(null_axis.std(ddof=1))))
        table = pd.DataFrame(rows)
        for kind in ("guide", "placebo"):
            sub = table.loc[table.kind == kind]
            for column in ("p_raw", "p_axis"):
                table.loc[sub.index, column.replace("p_", "q_")] = gc.benjamini_hochberg(sub[column].to_numpy())

        guides = table.loc[table.kind == "guide"]
        placebo = table.loc[table.kind == "placebo"]
        size_raw = float((placebo.q_raw < Q).mean())
        size_axis = float((placebo.q_axis < Q).mean())
        admitted = bool(max(size_raw, size_axis) <= SIZE_LIMIT)
        print(f"empirical size on the 64 placebo groups: raw {size_raw:.3f}, axis-removed {size_axis:.3f} "
              f"(limit {SIZE_LIMIT}) -> {'ADMITTED as inferential' if admitted else 'NOT admitted; descriptive only'}",
              flush=True)
        print(f"guides at q < {Q}: raw {int((guides.q_raw < Q).sum())}, axis-removed {int((guides.q_axis < Q).sum())} "
              f"of {len(guides)}", flush=True)
        print(f"r_raw {guides.r_raw.min():+.3f} to {guides.r_raw.max():+.3f} (median {guides.r_raw.median():+.3f}); "
              f"r_axis {guides.r_axis.min():+.3f} to {guides.r_axis.max():+.3f} "
              f"(median {guides.r_axis.median():+.3f})", flush=True)

        table.to_csv(run.dir / "ec_similarity.csv", index=False)
        write_json(run.dir / "ec_result.json", dict(
            endpoint="E(c), similarity to the weak Replogle CTCF profile",
            ctcf_profile=dict(cells=float(cells[ctcf_row]), fold_expr=float(fold[ctcf_row])),
            shared_genes=int(len(shared)), genes_dropped_non_finite=len(dropped_non_finite),
            common_axis_components=k, matched_references=len(matched_rows),
            empirical_size=dict(raw=size_raw, axis_removed=size_axis, limit=SIZE_LIMIT),
            admitted_as_inferential=admitted,
            guides_at_q05=dict(raw=int((guides.q_raw < Q).sum()), axis_removed=int((guides.q_axis < Q).sum())),
            r_raw_range=[float(guides.r_raw.min()), float(guides.r_raw.max())],
            r_axis_range=[float(guides.r_axis.min()), float(guides.r_axis.max())],
            caveat=("raw and axis-removed are reported together because PC removal can create matches "
                    "(consultation 301: SH3KBP1 g3 vs SMC3, -0.006 raw to +0.156 after); a resemblance is a "
                    "candidate, never evidence of loop disruption")))
        run.finish(dict(admitted=admitted))


if __name__ == "__main__":
    main()
