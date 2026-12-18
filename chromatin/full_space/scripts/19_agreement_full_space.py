#!/usr/bin/env python3
"""19_agreement_full_space.py

same / other / E computed on the FULL transcriptome - every retained gene as its own
dimension, no gene sets at all.

This is the basis-free control for "are the guides' real effects outside the Hallmark sets?".
A gene-set basis is a projection: it can only show effects that its sets span. The full gene
space spans everything measured, so if the Hallmark ranking of genes is reproduced here, no
choice of sets is hiding the effect.

Method identical to 11_frozen_responses.py except that a "programme" is a single gene: the
calibration SD, the construction/evaluation baselines, the 60+60 split, 100 resamples and the
cosine metric are unchanged. The target gene itself is dropped, as it is removed from
programmes in the set-based version.

Usage: python 19_agreement_full_space.py <export_dir> <fullspace_dir> <out_csv>
"""
import sys
import numpy as np
import pandas as pd

EXP, FULL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MOD = "crispri"
SEED = 20260930
N_RESAMPLE = 100
BUDGET = 60


def say(m):
    print(m, flush=True)


n_cells, n_genes = [int(x) for x in open(f"{FULL}/shape_{MOD}.txt").read().split()]
genes = np.array(open(f"{FULL}/genes_{MOD}.txt").read().split())
assert len(genes) == n_genes
say(f"loading {n_cells:,} x {n_genes:,} float32 ({n_cells*n_genes*4/1e9:.1f} GB)")
A = np.fromfile(f"{FULL}/expr_{MOD}.f32", dtype=np.float32).reshape(n_cells, n_genes)

cells = pd.read_csv(f"{EXP}/cells_{MOD}.csv.gz")
assert len(cells) == n_cells
targets = pd.read_csv(f"{EXP}/targets_{MOD}.csv")
ginfo = pd.read_csv(f"{EXP}/group_info_{MOD}.csv")
pool = cells["pool"].values
IDX = {k: np.where(pool == k)[0] for k in ("calibration", "construction", "evaluation")}
guide_cells = {g: np.asarray(v) for g, v in cells.groupby("guide_label").indices.items()}
gl = ginfo[(ginfo["kind"] == "guide") & (~ginfo["is_control"].astype(bool))
           & ginfo["target_gene"].notna()].copy()
out = pd.Series(index=gl.index, dtype=object)
for _, sub in gl.groupby("target_gene"):
    rank = {s: f"g{i+1}" for i, s in enumerate(sorted(sub["spacer"].dropna().unique()))}
    out.loc[sub.index] = sub["spacer"].map(rank)
gl["g_label"] = out
tguides = gl.sort_values(["target_gene", "g_label"]).reset_index(drop=True)
FOUR = sorted(targets.loc[targets["four_guide"], "target_gene"])


def cosine_dist(X, Y):
    xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return 1.0 - xn @ yn.T


gidx = {g: i for i, g in enumerate(genes)}
rng = np.random.default_rng(SEED)
rows = []
for target in FOUR:
    sub = tguides[tguides["target_gene"] == target]
    Mcal = A[IDX["calibration"]].astype(np.float64)
    sd = Mcal.std(axis=0, ddof=1)
    keep = sd > 0
    if target in gidx:
        keep[gidx[target]] = False                     # the knockdown itself is not a response
    sdk = sd[keep]
    b_con = A[IDX["construction"]].astype(np.float64).mean(axis=0)[keep]
    b_ev = A[IDX["evaluation"]].astype(np.float64).mean(axis=0)[keep]
    mats = [A[guide_cells[r.group]][:, keep].astype(np.float64) for r in sub.itertuples()]
    ng = len(mats)
    if any(m.shape[0] < 2 * BUDGET for m in mats):
        say(f"  !! {target}: a guide has <{2*BUDGET} cells"); continue
    K = int(keep.sum())
    same = np.zeros((ng, N_RESAMPLE)); other = np.zeros((ng, N_RESAMPLE))
    nrm = np.zeros((ng, N_RESAMPLE))
    for it in range(N_RESAMPLE):
        Vc = np.empty((ng, K)); Vr = np.empty((ng, K))
        for k, mm in enumerate(mats):
            pick = rng.permutation(mm.shape[0])[:2 * BUDGET]
            Vc[k] = (mm[pick[:BUDGET]].mean(axis=0) - b_con) / sdk
            Vr[k] = (mm[pick[BUDGET:]].mean(axis=0) - b_ev) / sdk
        D = cosine_dist(Vc, Vr)
        same[:, it] = np.diag(D)
        off = D.copy(); np.fill_diagonal(off, np.nan)
        other[:, it] = np.nanmean(off, axis=1)
        nrm[:, it] = np.linalg.norm(Vc, axis=1)
    rows.append({"space": "FULL_TRANSCRIPTOME", "target_gene": target, "n_programmes": K,
                 "n_cells": int(sum(m.shape[0] for m in mats)),
                 "same_mean": same.mean(), "other_mean": np.nanmean(other),
                 "E_mean": np.nanmean(other) - same.mean(),
                 "resp_norm": nrm.mean()})
    say(f"  {target}: {K:,} genes, same={same.mean():.3f}, E={rows[-1]['E_mean']:.4f}")

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False, float_format="%.6g")
say(f"wrote {OUT}: {len(res)} targets")
print("AGREEMENT_FULL_SPACE_OK")
