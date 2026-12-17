"""Match cell counts and sequencing depth. Compute expression contrasts and promoter overlaps."""

from study import DATA, RAW, TABLE, RUNS, CHECKS, PAPER

import numpy as np
import pandas as pd
from scipy import sparse

from ogfg import guide_response as gr
from ogfg.sequence_scan import gencode_tss

SEED = 20260908
LABELS = ["g1", "g2", "g3", "g4"]
PANELS = [*LABELS, "controls"]
MIN_DETECTION = 0.05  # a gene is tested if detected in at least 5 % of calibration controls (notebook 01.5's "expressed")
Q = 0.05  # Benjamini–Hochberg threshold within one panel
DEPTH_BINS = 10  # depth matching: 10 bins of log10 UMI holding equal shares of calibration controls
CIS_WINDOW = 100_000  # neighbour: a gene whose TSS lies within 100 kb of the target's TSS (as in section 4 of notebook 01.5)
QUIET, ONE_GUIDE_FOLD = (
    20,
    5,
)  # descriptive thresholds of section 6 (chosen after seeing the prototype)

# %% [load]
meta = pd.read_csv(DATA / "cells.csv")
genes = pd.read_csv(DATA / "genes_all.csv")["gene"]

# The same three control parts as in notebooks 01–01.6.
pool = pd.Series("perturbation", index=meta.index)
for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
    parts = np.array_split(rng.permutation(group.index), 3)
    for name, indices in zip(["calibration", "construction", "evaluation"], parts):
        pool.loc[indices] = name
cal = np.flatnonzero(pool == "calibration")
eva = np.flatnonzero(pool == "evaluation")

indices = np.fromfile(DATA / "counts_csc_i.int32.bin", dtype="<i4")
values = np.fromfile(DATA / "counts_csc_x.int32.bin", dtype="<i4")
indptr = np.fromfile(DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)
X = sparse.csr_matrix(
    (values, indices, indptr), shape=(len(meta), len(genes))
)  # cells × genes, raw UMI
totals = meta.total_counts.to_numpy()
assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals)
CP = gr.cp10k(X, totals)  # CP10k: UMI of the gene per 10,000 UMI of the cell
del X, indices, values

detection = CP[cal].getnnz(axis=0) / len(cal)
log_depth = np.log10(totals)
depth_bin = gr.depth_bins(log_depth, cal, DEPTH_BINS)
print(
    f"{CP.shape[0]:,} cells × {CP.shape[1]:,} genes; calibration controls {len(cal):,}, "
    f"evaluation controls {len(eva):,}; median UMI of calibration controls {np.median(totals[cal]):,.0f}."
)


NB015 = RUNS / "20260927T202534Z_notebook01_5"
NB016 = TABLE
# %% [guides]
guides = pd.read_csv(NB016 / "guide_features.csv")
guides = guides[
    [
        "gene",
        "guide",
        "guide_id",
        "cells",
        "kd",
        "kd_low",
        "kd_high",
        "detected_ctrl",
        "offset",
    ]
]
GENES = sorted(guides.gene.unique())
assert len(GENES) == 16 and len(guides) == 64
guide_of_cell = meta.Guide.to_numpy()
cells_of = {
    r.guide_id: np.flatnonzero(guide_of_cell == r.guide_id) for r in guides.itertuples()
}
assert all(len(cells_of[r.guide_id]) == r.cells for r in guides.itertuples())

gene_index = pd.Index(genes)
universe = np.flatnonzero((detection >= MIN_DETECTION) | gene_index.isin(GENES))
names = genes.to_numpy()[universe]

# Promoter sites of the guides (±500 bp around a TSS, ≤ 3 mismatches; notebook 01.5), without the guide's own target.
sites = pd.read_csv(NB015 / "promoter_sites_le3mm.csv")[["Guide", "gene", "mismatches"]]
sites = sites.loc[sites.gene != sites.Guide.str.split("_").str[0]]

# Neighbours: genes whose median GENCODE v32 TSS lies within 100 kb of the target's TSS (the rule of 01.5).
tss = gencode_tss(
    RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
).replace({"gene": {"HSPB11": "IFT25"}})
tss_by_gene = tss.groupby("gene").agg(chrom=("chrom", "first"), tss=("tss", "median"))
cis = {}
for target in GENES:
    chrom, position = tss_by_gene.loc[target]
    near = tss_by_gene.loc[
        (tss_by_gene.chrom == chrom)
        & ((tss_by_gene.tss - position).abs() <= CIS_WINDOW)
    ]
    cis[target] = (
        near.assign(distance_kb=(near.tss - position).abs() / 1000)
        .drop(index=target)
        .distance_kb.sort_values()
    )
print(
    f"Genes tested: {len(universe):,} (detected in at least {MIN_DETECTION:.0%} of calibration controls, plus the 16 targets). "
    f"Sites of guides in other genes' promoters with ≤ 3 mismatches: {len(sites)}; neighbours within 100 kb: "
    f"{sum(len(v) for v in cis.values())} around the 16 targets."
)

# %% [cells_table]
cells_table = guides.pivot(index="gene", columns="guide", values="cells")[LABELS]
cells_table["N"] = cells_table.min(axis=1)
cells_table["max / min"] = cells_table[LABELS].max(axis=1) / cells_table.N


# %% [draws]
def draws(gene_number, gene):
    """Cells of the gene's five panels: the four guides cut to N, and N evaluation controls (the prototype's seeds)."""
    own = guides.loc[guides.gene == gene].sort_values("guide")
    n = int(own.cells.min())
    rows = {}
    for j, r in enumerate(own.itertuples()):
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, gene_number, j, 2026])
        )
        rows[r.guide] = np.sort(rng.choice(cells_of[r.guide_id], n, replace=False))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, gene_number, 99, 2026]))
    rows["controls"] = np.sort(rng.choice(eva, n, replace=False))
    return rows


def matched(gene_number, panel_number, rows):
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, gene_number, panel_number, 7])
    )
    return gr.matched_reference(rows, cal, depth_bin, rng)


def as_table(result):
    return pd.DataFrame(
        {
            key: result[key]
            for key in [
                "log2fc",
                "z",
                "log10p",
                "log10q",
                "mean_cp10k",
                "mean_cp10k_reference",
                "detected",
                "detected_reference",
            ]
        },
        index=pd.Index(names, name="gene"),
    )


panel_rows = {gene: draws(k, gene) for k, gene in enumerate(GENES)}

full_reference = gr.SortedReference(CP, cal, universe)
# %% [compute]
results, references = {}, {}
for k, gene in enumerate(GENES):
    for p, panel in enumerate(PANELS):
        rows = panel_rows[gene][panel]
        ref = matched(k, p, rows)
        references[(gene, panel)] = ref
        results[(gene, panel, "matched")] = as_table(
            gr.rank_sum(CP, rows, gr.SortedReference(CP, ref, universe))
        )
        results[(gene, panel, "all")] = as_table(gr.rank_sum(CP, rows, full_reference))


# %% [summary_functions]
def hits(table, gene):
    """Genes with q < Q, without the target itself."""
    return table.loc[(table.log10q < np.log10(Q)) & (table.index != gene)]


def hit_matrix(gene, reference="matched"):
    """For one gene: gene × guide tables of passing, log2 fold change and direction by the sign of the rank-sum test."""
    passed = pd.DataFrame(
        {g: results[(gene, g, reference)].log10q < np.log10(Q) for g in LABELS}
    ).drop(index=gene)
    fold = pd.DataFrame({g: results[(gene, g, reference)].log2fc for g in LABELS}).drop(
        index=gene
    )
    sign = pd.DataFrame(
        {g: np.sign(results[(gene, g, reference)].z) for g in LABELS}
    ).drop(index=gene)
    return passed, fold, sign


def status(gene, panel, passed, sign):
    """ns / shared / opposite / private / false for every gene of the panel (target excluded; sign of the rank-sum test)."""
    table = results[(gene, panel, "matched")].drop(index=gene)
    significant = (table.log10q < np.log10(Q)).to_numpy()
    out = np.full(len(table), "ns", dtype=object)
    if panel == "controls":
        out[significant] = "false"
        return pd.Series(out, index=table.index)
    own = sign[panel].to_numpy()
    same, opposite = np.zeros(len(table), dtype=bool), np.zeros(len(table), dtype=bool)
    for other in LABELS:
        if other != panel:
            elsewhere = passed[other].to_numpy()
            same |= elsewhere & (sign[other].to_numpy() == own)
            opposite |= elsewhere & (sign[other].to_numpy() == -own)
    out[significant & same] = "shared"
    out[significant & ~same & opposite] = "opposite"
    out[significant & ~same & ~opposite] = "private"
    return pd.Series(out, index=table.index)


def site_mismatches(gene, panel):
    if panel == "controls":
        return {}
    guide_id = guides.loc[
        (guides.gene == gene) & (guides.guide == panel), "guide_id"
    ].iloc[0]
    return sites.loc[sites.Guide == guide_id].groupby("gene").mismatches.min().to_dict()


summary_rows = []
for gene in GENES:
    passed, fold, sign = hit_matrix(gene)
    for k, panel in enumerate(PANELS):
        table = results[(gene, panel, "matched")]
        found = hits(table, gene)
        tags = status(gene, panel, passed, sign)
        rows = panel_rows[gene][panel]
        summary_rows.append(
            {
                "gene": gene,
                "panel": panel,
                "N": len(rows),
                "reference cells": len(references[(gene, panel)]),
                "down": int((found.z < 0).sum()),
                "up": int((found.z > 0).sum()),
                "private": int((tags == "private").sum()),
                "shared": int((tags == "shared").sum()),
                "opposite": int((tags == "opposite").sum()),
                "direction differs from log2fc": int(
                    (np.sign(found.z) != np.sign(found.log2fc)).sum()
                ),
                "hits, all calibration": len(hits(results[(gene, panel, "all")], gene)),
                "UMI vs calibration": np.median(totals[rows]) / np.median(totals[cal]),
                "UMI vs matched reference": np.median(totals[rows])
                / np.median(totals[references[(gene, panel)]]),
                "target log2fc (N cells)": float(table.loc[gene, "log2fc"]),
                "map KD": float(
                    guides.loc[
                        (guides.gene == gene) & (guides.guide == panel), "kd"
                    ].iloc[0]
                )
                if panel != "controls"
                else np.nan,
            }
        )
summary = pd.DataFrame(summary_rows)
summary["hits"] = summary.down + summary.up
assert (summary.loc[summary.panel == "controls", "hits"] == 0).all()

summary.to_csv(TABLE / "moved_genes_panel_summary.csv", index=False)
summary.to_csv(PAPER / "expression.csv", index=False)
cells_table.to_csv(TABLE / "moved_genes_cells_per_guide.csv")
counts = summary.pivot(index="gene", columns="panel", values="hits")[PANELS]


def pattern(row):
    top, second = row[LABELS].nlargest(2)
    if top < QUIET:
        return "quiet"
    if top >= ONE_GUIDE_FOLD * (second + 1):
        return f"one guide ({row[LABELS].idxmax()})"
    return "several guides"


patterns = counts.add_prefix("genes ")
patterns.insert(0, "N", cells_table.N)
patterns["pattern"] = counts.apply(pattern, axis=1)
patterns.to_csv(TABLE / "moved_genes_gene_patterns.csv")

# Retain the entire COTL1 panel, including the intended target, for the volcano plot.
volcano = []
for label in PANELS:
    frame = results["COTL1", label, "matched"].copy()
    frame["panel"] = label
    frame["is_target"] = frame.index == "COTL1"
    frame["moved"] = frame.log10q < np.log10(Q)
    frame["site_mismatches"] = frame.index.map(site_mismatches("COTL1", label))
    frame["near_target"] = frame.index.isin(cis["COTL1"].index)
    volcano.append(frame)
pd.concat(volcano).to_csv(
    TABLE / "volcano_COTL1.csv.gz", compression={"method": "gzip", "mtime": 0}
)

# Collapse the scan to the closest match per tested gene, while retaining position
# to distinguish a shared annotation from separate sites.
raw_sites = pd.read_csv(NB015 / "promoter_sites_le3mm.csv")
conditions = ["exact copy", "1 to 2 mismatches", "3 mismatches", "no site"]
detail = []
records = []
total = np.zeros((4, 2), int)
for g in guides.itertuples():
    hits_for_guide = results[g.gene, g.guide, "matched"].drop(index=g.gene)
    below = (hits_for_guide.z < 0) & (hits_for_guide.log10q < np.log10(Q))
    matches = raw_sites[raw_sites.Guide == g.guide_id].sort_values(
        "mismatches", kind="stable"
    )
    own = matches[(matches.gene == g.gene) & (matches.mismatches == 0)].iloc[0]
    best = (
        matches[matches.gene.isin(hits_for_guide.index)]
        .drop_duplicates("gene")
        .set_index("gene")
    )
    mismatches = best.mismatches.reindex(hits_for_guide.index)
    row = {"target": g.gene, "guide": g.guide, "panel_down": int(below.sum())}
    for i, (key, mask) in enumerate(
        zip(
            ("exact", "1to2", "3", "none"),
            [
                mismatches == 0,
                mismatches.isin([1, 2]),
                mismatches == 3,
                mismatches.isna(),
            ],
        )
    ):
        n = int(mask.sum())
        down = int((mask & below).sum())
        total[i] += (n, down)
        row["pairs_" + key] = n
        row["down_" + key] = down
    row["down_1to3"] = row["down_1to2"] + row["down_3"]
    row["down_at_any_site"] = row["down_1to3"] + row["down_exact"]
    records.append(row)
    for name, hit in best.iterrows():
        dec = bool(below.loc[name])
        if hit.mismatches == 3 and not (dec and g.gene == "COTL1" and g.guide == "g2"):
            continue
        detail.append(
            {
                "class": conditions[
                    0 if hit.mismatches == 0 else 1 if hit.mismatches < 3 else 2
                ],
                "guide": g.guide,
                "target": g.gene,
                "gene": name,
                "mismatches": int(hit.mismatches),
                "went_down": "yes" if dec else "no",
                "site_chrom": hit.chrom,
                "site_start": hit.site_start,
                "same_place_as_own_site": "yes"
                if (hit.chrom, hit.site_start) == (own.chrom, own.site_start)
                else "no",
            }
        )
details = pd.DataFrame(detail)
details[details.mismatches <= 2].to_csv(
    TABLE / "near_match_pairs.tsv", index=False, sep="	"
)
pd.DataFrame(records).to_csv(TABLE / "near_match_by_guide.tsv", index=False, sep="	")
recount = pd.DataFrame(total, columns=["pairs", "down"])
recount.insert(0, "class", conditions)
recount["share"] = recount.down / recount.pairs
recount.to_csv(TABLE / "near_match_recount.tsv", index=False, sep="	")
matched = details.query("target=='COTL1' and guide=='g2' and went_down=='yes'").copy()
matched = matched.sort_values(
    ["mismatches", "site_start", "site_chrom", "gene"],
)
matched["site_group"] = (
    matched.groupby(["site_chrom", "site_start"], sort=False).ngroup() + 1
)
matched[["gene", "mismatches", "site_group"]].to_csv(
    CHECKS / "shared_sites.csv", index=False
)
print(recount)
