#!/usr/bin/env python3
"""05_cis_silencing_curve.py

How far does each guide's silencing actually reach, and does it reach equally for the four
guides of one gene?

Section 6 of notebook 11 decides "cis exposure" from TSS distance alone and concludes it is
all-or-none within a target, therefore shared by all four guides, therefore cancelling in any
between-guide comparison. That argument is geometric, not measured. The per-guide LFC table
contains the knockdown of EVERY measured gene, so the neighbour's knockdown can simply be
read off - and if it varies between sibling guides, it is a source of between-guide
disagreement that the geometric argument misses.

Outputs
  cis_silencing_pairs.csv.gz   every (guide, neighbour gene) within +/- WIN of the guide
  cis_silencing_curve.csv      median LFC by distance bin: the empirical spreading profile
  cis_per_target.csv           per target: how much the neighbour knockdown varies across guides

Usage: python 05_cis_silencing_curve.py <gtf> <coords.csv> <lfc.csv.gz> <outdir> [window_bp]
"""
import sys, gzip
import numpy as np
import pandas as pd

GTF, COORDS, LFC, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
WIN = int(sys.argv[5]) if len(sys.argv) > 5 else 100_000
ALIAS = {"IFT25": "HSPB11"}

lfc = pd.read_csv(LFC)
measured = set(lfc.gene.unique())
print(f"{len(measured):,} measured genes in the LFC table", flush=True)

# --- TSS of every measured gene, from the Ensembl GTF -----------------------
rows = []
op = gzip.open if GTF.endswith(".gz") else open
with op(GTF, "rt") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        f = line.split("\t", 9)
        if f[2] != "gene":
            continue
        attr = f[8]
        i = attr.find('gene_name "')
        if i < 0:
            continue
        name = attr[i + 11:attr.find('"', i + 11)]
        if name not in measured:
            continue
        rows.append((name, f[0], int(f[3]) if f[6] == "+" else int(f[4]), f[6]))
tss = pd.DataFrame(rows, columns=["gene", "chrom", "tss", "strand"]).drop_duplicates("gene")
print(f"{len(tss):,} of them located in the GTF", flush=True)

coords = pd.read_csv(COORDS).rename(columns={"guide_sequence": "spacer"})
coords = coords[coords.control_status.eq("not_control_by_label") & coords.uniquely_mapped]
coords["chrom"] = coords.chrom.astype(str)
tss["chrom"] = tss.chrom.astype(str)

# --- every (guide, nearby measured gene) pair ------------------------------
by_chrom = {c: d for c, d in tss.groupby("chrom")}
pairs = []
for r in coords.itertuples():
    d = by_chrom.get(str(r.chrom))
    if d is None:
        continue
    dist = d.tss.to_numpy() - r.protospacer_midpoint
    m = np.abs(dist) <= WIN
    if not m.any():
        continue
    sub = d[m]
    pairs.append(pd.DataFrame({"guide_id": r.guide_id, "target_gene": r.target_gene,
                               "spacer": r.spacer, "neighbour": sub.gene.to_numpy(),
                               "distance_bp": dist[m]}))
P = pd.concat(pairs, ignore_index=True)
P = P.merge(lfc[["spacer", "gene", "lfc_log2_vs_construction", "n_cells"]],
            left_on=["spacer", "neighbour"], right_on=["spacer", "gene"], how="inner").drop(columns=["gene"])
P["is_own_target"] = [n in (t, ALIAS.get(t, t)) for n, t in zip(P.neighbour, P.target_gene)]
P["abs_distance"] = P.distance_bp.abs()
P.to_csv(f"{OUT}/cis_silencing_pairs.csv.gz", index=False, float_format="%.6g")
print(f"{len(P):,} (guide, nearby gene) pairs within +/-{WIN//1000} kb", flush=True)

# --- the empirical spreading profile ---------------------------------------
edges = [0, 250, 500, 1000, 2000, 5000, 10000, 25000, 50000, 100000]
nb = P[~P.is_own_target].copy()
nb["bin"] = pd.cut(nb.abs_distance, edges, right=False)
curve = nb.groupby("bin", observed=True).lfc_log2_vs_construction.agg(
    n="size", median="median", mean="mean",
    frac_below_m05=lambda s: (s < -0.5).mean(), frac_below_m1=lambda s: (s < -1.0).mean())
curve.to_csv(f"{OUT}/cis_silencing_curve.csv")
print("\n=== empirical silencing vs distance (neighbour genes only) ===")
print(curve.round(3).to_string())

# --- does neighbour silencing differ BETWEEN the guides of one target? -----
close = nb[nb.abs_distance <= 2000]
recs = []
for (tg, nbr), g in close.groupby(["target_gene", "neighbour"]):
    if g.spacer.nunique() < 2:
        continue
    v = g.groupby("spacer").lfc_log2_vs_construction.first()
    recs.append({"target_gene": tg, "neighbour": nbr, "n_guides": len(v),
                 "min_lfc": v.min(), "max_lfc": v.max(), "range_lfc": v.max() - v.min(),
                 "median_lfc": v.median()})
T = pd.DataFrame(recs).sort_values("range_lfc", ascending=False)
T.to_csv(f"{OUT}/cis_per_target.csv", index=False, float_format="%.6g")
print(f"\n=== neighbours within 2 kb, silenced UNEQUALLY by a target's own guides ===")
print(T.head(12).round(2).to_string(index=False))
print("\nCIS_SILENCING_OK")
