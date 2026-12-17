# %% [setup]
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse, stats
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from IPython.display import display, Markdown, Image

from ogfg import guide_response as gr
from ogfg.sequence_scan import gencode_tss

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config/cohort.yml").exists())
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
RAW = ROOT / "data/raw"
NB015 = ROOT / "results/runs/20260927T202534Z_notebook01_5"
NB016 = ROOT / "results/runs/20260929T215332Z_notebook01_6"
SEED = 20260908
LABELS = ["g1", "g2", "g3", "g4"]
PANELS = [*LABELS, "controls"]
MIN_DETECTION = 0.05   # a gene is tested if detected in at least 5 % of calibration controls (notebook 01.5's "expressed")
Q = 0.05               # Benjamini–Hochberg threshold within one panel
DEPTH_BINS = 10        # depth matching: 10 bins of log10 UMI holding equal shares of calibration controls
CIS_WINDOW = 100_000   # neighbour: a gene whose TSS lies within 100 kb of the target's TSS (as in section 4 of notebook 01.5)
QUIET, ONE_GUIDE_FOLD = 20, 5   # descriptive thresholds of section 6 (chosen after seeing the prototype)

# One meaning, one colour, in every figure.
GUIDE_COLORS = {"g1": "tab:blue", "g2": "tab:red", "g3": "tab:green", "g4": "tab:purple"}  # as in the knockdown figure of 01.6
NS_COLOR = "#cfcfcf"        # the gene does not pass
SHARED_COLOR = "#2b5c8a"    # passes in this guide and in at least one other guide of the same gene, with the same sign
OPPOSITE_COLOR = "#8c564b"  # passes in another guide of the same gene too, but with the opposite sign
PRIVATE_COLOR = "#e6730b"   # passes in this guide only
FALSE_COLOR = "#555555"     # passes in the controls-vs-controls panel
CIS_COLOR = "#7b3294"       # ring: a neighbour of the target within 100 kb
SITE_COLOR = "#d62728"      # ring: the gene's promoter holds a site of this guide with ≤ 2 mismatches
WEAK_SITE_COLOR = "#f19c9c" # ring: a site with 3 mismatches
INK = "#111111"

plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 3)
pd.set_option("display.width", 180)


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")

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
X = sparse.csr_matrix((values, indices, indptr), shape=(len(meta), len(genes)))   # cells × genes, raw UMI
totals = meta.total_counts.to_numpy()
assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), totals)
CP = gr.cp10k(X, totals)                       # CP10k: UMI of the gene per 10,000 UMI of the cell
del X, indices, values

detection = CP[cal].getnnz(axis=0) / len(cal)
log_depth = np.log10(totals)
depth_bin = gr.depth_bins(log_depth, cal, DEPTH_BINS)
print(f"{CP.shape[0]:,} cells × {CP.shape[1]:,} genes; calibration controls {len(cal):,}, "
      f"evaluation controls {len(eva):,}; median UMI of calibration controls {np.median(totals[cal]):,.0f}.")

# %% [guides]
guides = pd.read_csv(NB016 / "guide_features.csv")
guides = guides[["gene", "guide", "guide_id", "cells", "kd", "kd_low", "kd_high", "detected_ctrl", "offset"]]
GENES = sorted(guides.gene.unique())
assert len(GENES) == 16 and len(guides) == 64
guide_of_cell = meta.Guide.to_numpy()
cells_of = {r.guide_id: np.flatnonzero(guide_of_cell == r.guide_id) for r in guides.itertuples()}
assert all(len(cells_of[r.guide_id]) == r.cells for r in guides.itertuples())

gene_index = pd.Index(genes)
universe = np.flatnonzero((detection >= MIN_DETECTION) | gene_index.isin(GENES))
names = genes.to_numpy()[universe]

# Promoter sites of the guides (±500 bp around a TSS, ≤ 3 mismatches; notebook 01.5), without the guide's own target.
sites = pd.read_csv(NB015 / "promoter_sites_le3mm.csv")[["Guide", "gene", "mismatches"]]
sites = sites.loc[sites.gene != sites.Guide.str.split("_").str[0]]

# Neighbours: genes whose median GENCODE v32 TSS lies within 100 kb of the target's TSS (the rule of 01.5).
tss = gencode_tss(RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz").replace({"gene": {"HSPB11": "IFT25"}})
tss_by_gene = tss.groupby("gene").agg(chrom=("chrom", "first"), tss=("tss", "median"))
cis = {}
for target in GENES:
    chrom, position = tss_by_gene.loc[target]
    near = tss_by_gene.loc[(tss_by_gene.chrom == chrom) & ((tss_by_gene.tss - position).abs() <= CIS_WINDOW)]
    cis[target] = (near.assign(distance_kb=(near.tss - position).abs() / 1000).drop(index=target)
                   .distance_kb.sort_values())
print(f"Genes tested: {len(universe):,} (detected in at least {MIN_DETECTION:.0%} of calibration controls, plus the 16 targets). "
      f"Sites of guides in other genes' promoters with ≤ 3 mismatches: {len(sites)}; neighbours within 100 kb: "
      f"{sum(len(v) for v in cis.values())} around the 16 targets.")

# %% [cells_table]
cells_table = guides.pivot(index="gene", columns="guide", values="cells")[LABELS]
cells_table["N"] = cells_table.min(axis=1)
cells_table["max / min"] = cells_table[LABELS].max(axis=1) / cells_table.N
display(cells_table)
print(f"Cells per guide: from {guides.cells.min()} to {guides.cells.max():,}; within one gene up to a "
      f"{cells_table['max / min'].max():.1f}-fold difference ({cells_table['max / min'].idxmax()}). "
      f"N per gene: from {cells_table.N.min()} to {cells_table.N.max():,}.")

# %% [draws]
def draws(gene_number, gene):
    """Cells of the gene's five panels: the four guides cut to N, and N evaluation controls (the prototype's seeds)."""
    own = guides.loc[guides.gene == gene].sort_values("guide")
    n = int(own.cells.min())
    rows = {}
    for j, r in enumerate(own.itertuples()):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, gene_number, j, 2026]))
        rows[r.guide] = np.sort(rng.choice(cells_of[r.guide_id], n, replace=False))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, gene_number, 99, 2026]))
    rows["controls"] = np.sort(rng.choice(eva, n, replace=False))
    return rows


def matched(gene_number, panel_number, rows):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, gene_number, panel_number, 7]))
    return gr.matched_reference(rows, cal, depth_bin, rng)


def as_table(result):
    return pd.DataFrame({key: result[key] for key in ["log2fc", "z", "log10p", "log10q", "mean_cp10k",
                                                      "mean_cp10k_reference", "detected", "detected_reference"]},
                        index=pd.Index(names, name="gene"))


panel_rows = {gene: draws(k, gene) for k, gene in enumerate(GENES)}

# %% [null_check]
full_reference = gr.SortedReference(CP, cal, universe)
null_rows = []
for k, gene in enumerate(GENES):
    rows = panel_rows[gene]["controls"]
    welch = gr.welch_log1p(CP, rows, cal, universe)
    rank_full = gr.rank_sum(CP, rows, full_reference)
    rank_matched = gr.rank_sum(CP, rows, gr.SortedReference(CP, matched(k, 4, rows), universe))
    null_rows.append({"gene": gene, "N": len(rows),
                      "Welch z, log1p (01.5)": int((welch["log10q"] < np.log10(Q)).sum()),
                      "Welch: largest |z|": float(np.abs(welch["z"]).max()),
                      "rank-sum, all calibration": int((rank_full["log10q"] < np.log10(Q)).sum()),
                      "rank-sum, depth-matched": int((rank_matched["log10q"] < np.log10(Q)).sum())})
    if gene == cells_table.N.idxmin():
        null_example = {"gene": gene, "rows": rows, "welch": welch, "rank": rank_full}
null_table = pd.DataFrame(null_rows).set_index("gene")
display(null_table)

# %% [null_text]
worst = null_table["Welch z, log1p (01.5)"].idxmax()
small = null_table.loc[null_table.N < 400]
display(Markdown(
    f"**Result.** On control cells the Welch z on log1p found a “response” in the panels of "
    f"{int((null_table['Welch z, log1p (01.5)'] > 0).sum())} genes out of 16; the number of genes at q < {Q}: "
    f"{int(null_table['Welch z, log1p (01.5)'].sum())}; the most, "
    f"{null_table.loc[worst, 'Welch z, log1p (01.5)']}, in the panel of {worst} at N = {null_table.loc[worst, 'N']}, "
    f"largest |z| {null_table['Welch: largest |z|'].max():.1f}. At N < 400 ({', '.join(small.index)}) false genes: "
    f"{int(small['Welch z, log1p (01.5)'].sum())}, at N ≥ 400: {int(null_table.loc[null_table.N >= 400, 'Welch z, log1p (01.5)'].sum())}. "
    f"The rank-sum test on the same cells: {int(null_table['rank-sum, all calibration'].sum())} against all calibration "
    f"controls and {int(null_table['rank-sum, depth-matched'].sum())} against depth-matched ones."))

# %% [null_figure]
def null_figure(example):
    welch, rank = example["welch"], example["rank"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for ax, result, title in [(axes[0], welch, "Welch z on log1p CP10k (statistic of notebook 01.5)"),
                              (axes[1], rank, "Wilcoxon rank-sum on CP10k")]:
        hit = result["log10q"] < np.log10(Q)
        x = gr.log2_ratio(rank["mean_cp10k"], rank["mean_cp10k_reference"]).clip(-4, 4)
        y = -result["log10q"]
        ax.scatter(x[~hit], y[~hit], s=5, color=NS_COLOR, linewidths=0, rasterized=True)
        ax.scatter(x[hit], y[hit], s=14, color=PRIVATE_COLOR, linewidths=0)
        ax.axhline(-np.log10(Q), color=INK, linewidth=0.7, linestyle="--")
        ax.set(title=f"{title}\n{int(hit.sum())} genes at q < {Q}", xlabel="log2 fold change (ratio of mean CP10k)")
    axes[0].set_ylabel("−log10 q (BH)")
    fig.suptitle(f"The same {len(example['rows'])} control cells (evaluation pool) against the calibration pool "
                 f"(N of {example['gene']})", fontsize=9)
    plt.show()
    return fig


fig_null = null_figure(null_example)

# %% [compute]
results, references = {}, {}
for k, gene in enumerate(GENES):
    for p, panel in enumerate(PANELS):
        rows = panel_rows[gene][panel]
        ref = matched(k, p, rows)
        references[(gene, panel)] = ref
        results[(gene, panel, "matched")] = as_table(gr.rank_sum(CP, rows, gr.SortedReference(CP, ref, universe)))
        results[(gene, panel, "all")] = as_table(gr.rank_sum(CP, rows, full_reference))

# Check: the target on all cells of a guide against calibration controls equals the KD on the 01.6 map.
target_cp = pd.DataFrame(CP[:, gene_index.get_indexer(GENES)].toarray().astype(np.float64), columns=GENES)
check = [abs(np.log2(target_cp[r.gene].to_numpy()[cells_of[r.guide_id]].mean() / target_cp[r.gene].to_numpy()[cal].mean()) - r.kd)
         for r in guides.itertuples()]
assert max(check) < 1e-4
print(f"{len(results)} comparisons; the target on all cells matches the KD of the 01.6 map (largest difference {max(check):.1e}).")

# %% [summary_functions]
def hits(table, gene):
    """Genes with q < Q, without the target itself."""
    return table.loc[(table.log10q < np.log10(Q)) & (table.index != gene)]


def hit_matrix(gene, reference="matched"):
    """For one gene: gene × guide tables of passing, log2 fold change and direction by the sign of the rank-sum test."""
    passed = pd.DataFrame({g: results[(gene, g, reference)].log10q < np.log10(Q) for g in LABELS}).drop(index=gene)
    fold = pd.DataFrame({g: results[(gene, g, reference)].log2fc for g in LABELS}).drop(index=gene)
    sign = pd.DataFrame({g: np.sign(results[(gene, g, reference)].z) for g in LABELS}).drop(index=gene)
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
    guide_id = guides.loc[(guides.gene == gene) & (guides.guide == panel), "guide_id"].iloc[0]
    return sites.loc[sites.Guide == guide_id].groupby("gene").mismatches.min().to_dict()


summary_rows = []
for gene in GENES:
    passed, fold, sign = hit_matrix(gene)
    for k, panel in enumerate(PANELS):
        table = results[(gene, panel, "matched")]
        found = hits(table, gene)
        tags = status(gene, panel, passed, sign)
        rows = panel_rows[gene][panel]
        summary_rows.append({
            "gene": gene, "panel": panel, "N": len(rows), "reference cells": len(references[(gene, panel)]),
            "down": int((found.z < 0).sum()), "up": int((found.z > 0).sum()),
            "private": int((tags == "private").sum()), "shared": int((tags == "shared").sum()),
            "opposite": int((tags == "opposite").sum()),
            "direction differs from log2fc": int((np.sign(found.z) != np.sign(found.log2fc)).sum()),
            "hits, all calibration": len(hits(results[(gene, panel, "all")], gene)),
            "UMI vs calibration": np.median(totals[rows]) / np.median(totals[cal]),
            "UMI vs matched reference": np.median(totals[rows]) / np.median(totals[references[(gene, panel)]]),
            "target log2fc (N cells)": float(table.loc[gene, "log2fc"]),
            "map KD": float(guides.loc[(guides.gene == gene) & (guides.guide == panel), "kd"].iloc[0])
            if panel != "controls" else np.nan})
summary = pd.DataFrame(summary_rows)
summary["hits"] = summary.down + summary.up
assert (summary.loc[summary.panel == "controls", "hits"] == 0).all()

# %% [depth_table]
depth_view = summary.loc[summary.panel != "controls"].set_index(["gene", "panel"])[
    ["UMI vs calibration", "UMI vs matched reference", "reference cells", "hits, all calibration", "hits"]]
low = depth_view.loc[depth_view["UMI vs calibration"] < 0.93].rename(columns={"hits": "hits, depth-matched"})
# Separate the sample size from the matching: random calibration cells, as many as in the matched sample.
same_size = []
for gene, panel in low.index:
    k, p = GENES.index(gene), PANELS.index(panel)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k, p, 17]))
    random_reference = np.sort(rng.choice(cal, len(references[(gene, panel)]), replace=False))
    found = gr.rank_sum(CP, panel_rows[gene][panel], gr.SortedReference(CP, random_reference, universe))
    same_size.append(int(((found["log10q"] < np.log10(Q)) & (names != gene)).sum()))
low.insert(4, "hits, random calibration of the same size", same_size)
display(low.round(3))
print(f"Median UMI, guide / calibration controls, over 64 guides: from {depth_view['UMI vs calibration'].min():.2f} "
      f"to {depth_view['UMI vs calibration'].max():.2f}; after matching: from {depth_view['UMI vs matched reference'].min():.3f} "
      f"to {depth_view['UMI vs matched reference'].max():.3f}. Cells in the matched sample: from {depth_view['reference cells'].min():,} "
      f"to {depth_view['reference cells'].max():,} out of {len(cal):,}.")

# %% [depth_null]
SHALLOW = 0.9   # the matching is checked on guides whose median UMI is below 0.9 of calibration controls
shallow = summary.loc[(summary.panel != "controls") & (summary["UMI vs calibration"] < SHALLOW)]
rows_out, examples = [], {}
for r in shallow.to_dict("records"):
    gene, panel = r["gene"], r["panel"]
    k, p = GENES.index(gene), PANELS.index(panel)
    guide_rows = panel_rows[gene][panel]
    # "fake shallow guide": for every cell of the guide, the evaluation control of nearest depth
    fake = gr.nearest_depth_cells(guide_rows, eva, log_depth, np.random.default_rng(np.random.SeedSequence([SEED, k, p, 11])))
    fake_reference = gr.matched_reference(fake, cal, depth_bin, np.random.default_rng(np.random.SeedSequence([SEED, k, p, 13])))
    against_all = gr.rank_sum(CP, fake, full_reference)
    against_matched = gr.rank_sum(CP, fake, gr.SortedReference(CP, fake_reference, universe))
    rows_out.append({"guide": f"{gene} {panel}", "N": len(fake), "UMI guide / calibration": r["UMI vs calibration"],
                     "UMI fake / calibration": np.median(totals[fake]) / np.median(totals[cal]),
                     "fake: genes vs all calibration": int((against_all["log10q"] < np.log10(Q)).sum()),
                     "fake: genes vs depth-matched": int((against_matched["log10q"] < np.log10(Q)).sum()),
                     "fake: down vs all calibration": int(((against_all["log10q"] < np.log10(Q)) & (against_all["z"] < 0)).sum())})
    examples[f"{gene} {panel}"] = (against_all, against_matched)
depth_null = pd.DataFrame(rows_out).set_index("guide")
display(depth_null.round(3))

fig_depth_null, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained", sharey=True)
example = depth_null["fake: genes vs all calibration"].idxmax()
for ax, result, title in [(axes[0], examples[example][0], "against all calibration controls"),
                          (axes[1], examples[example][1], "against depth-matched calibration controls")]:
    hit = result["log10q"] < np.log10(Q)
    x, y = result["log2fc"].clip(-3, 3), -result["log10q"]
    ax.scatter(x[~hit], y[~hit], s=5, color=NS_COLOR, linewidths=0, rasterized=True)
    ax.scatter(x[hit], y[hit], s=12, color=FALSE_COLOR, linewidths=0)
    ax.axhline(-np.log10(Q), color=INK, linewidth=0.7, linestyle="--")
    ax.set(title=f"{title}: {int(hit.sum())} genes at q < {Q}", xlabel="log2 fold change (ratio of mean CP10k)")
axes[0].set_ylabel("−log10 q (BH)")
fig_depth_null.suptitle(f"Control cells chosen to the depth of {example} (each guide cell paired with the evaluation control "
                        f"of nearest depth)", fontsize=9)
plt.show()

fake_all, fake_matched = depth_null["fake: genes vs all calibration"], depth_null["fake: genes vs depth-matched"]
real = low.loc[low["UMI vs calibration"] < SHALLOW]
a, b, c = (int(real[column].sum()) for column in
           ["hits, all calibration", "hits, random calibration of the same size", "hits, depth-matched"])
verdict = (f"**Result.** For {len(depth_null)} fake shallow guides (median UMI {depth_null['UMI fake / calibration'].min():.2f}–"
           f"{depth_null['UMI fake / calibration'].max():.2f} of calibration controls) genes without matching: "
           f"{fake_all.sum()}, with matching: {fake_matched.sum()}. For the same {len(real)} real guides "
           f"({', '.join(f'{g} {p}' for g, p in real.index)}) together, genes against all calibration controls: {a}, "
           f"against random controls as many as in the matched sample: {b}, against depth-matched controls: {c}. ")
if fake_all.sum() == 0 and b > c:
    verdict += (f"A depth gap of this size does not make false genes by itself at these N. The difference {a} − {b} comes "
                f"from the smaller number of controls, and {b} − {c} from the depth matching itself: not an artefact of "
                f"counting molecules but differences tied to the cells' own depth; part of them may be a real response.")
display(Markdown(verdict))

# %% [figure_functions]
def axis_limits(gene):
    """Shared axes of the gene's five panels: every gene with q < Q and 99.5 % of the others fit; the target may go off scale."""
    tables = [results[(gene, p, "matched")].drop(index=gene) for p in PANELS]
    every = pd.concat(tables)
    found = every.loc[every.log10q < np.log10(Q)]
    x_lim = float(np.clip(1.15 * max(found.log2fc.abs().max() if len(found) else 0,
                                     np.quantile(every.log2fc.abs(), 0.995)), 1.0, 4.0))
    y_top = max(3.0, 1.12 * float(-every.log10q.min()))
    return x_lim, y_top


def place_labels(ax, items, fontsize=6):
    """Labels one by one: try several offsets and keep the first that overlaps nothing."""
    renderer = ax.figure.canvas.get_renderer()
    placed = []
    inside = ax.get_window_extent(renderer)
    for x, y, text, colour in items:
        for dx, dy in [(4, 3), (4, -9), (-4, 3), (-4, -9), (6, 10), (-6, 10), (6, -16), (-6, -16)]:
            label = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize,
                                color=colour, ha="left" if dx > 0 else "right", va="bottom",
                                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.4, shrinkA=0, shrinkB=2))
            box = label.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(b) for b in placed) and inside.x0 <= box.x0 and box.x1 <= inside.x1 and box.y1 <= inside.y1 + 2:
                placed.append(box)
                break
            label.remove()


def volcano_panel(ax, gene, panel, passed, sign, x_lim, y_top, first):
    table = results[(gene, panel, "matched")]
    rest = table.drop(index=gene)
    tags = status(gene, panel, passed, sign).to_numpy()
    x = rest.log2fc.clip(-x_lim, x_lim).to_numpy()
    y = np.minimum(-rest.log10q.to_numpy(), y_top)
    colours = {"ns": NS_COLOR, "shared": SHARED_COLOR, "opposite": OPPOSITE_COLOR, "private": PRIVATE_COLOR,
               "false": FALSE_COLOR}
    for name in ["ns", "shared", "opposite", "private", "false"]:
        m = tags == name
        ax.scatter(x[m], y[m], s=5 if name == "ns" else 9, color=colours[name], linewidths=0,
                   zorder=2 if name == "ns" else 3, rasterized=True)
    own_sites = site_mismatches(gene, panel)
    mm = rest.index.map(own_sites).to_numpy(dtype=float)
    found = tags != "ns"
    near = found & rest.index.isin(cis[gene].index)
    strong, weak = found & (mm <= 2), found & (mm == 3)
    ax.scatter(x[near], y[near], s=34, facecolors="none", edgecolors=CIS_COLOR, linewidths=0.9, zorder=4)
    ax.scatter(x[weak], y[weak], s=50, facecolors="none", edgecolors=WEAK_SITE_COLOR, linewidths=0.8, zorder=4)
    ax.scatter(x[strong], y[strong], s=50, facecolors="none", edgecolors=SITE_COLOR, linewidths=1.0, zorder=4)

    t = table.loc[gene]
    tx, ty = float(np.clip(t.log2fc, -x_lim, x_lim)), float(min(-t.log10q, y_top))
    off_scale = t.log2fc < -x_lim or -t.log10q > y_top
    ax.scatter([tx], [ty], marker="*", s=95, color=INK, edgecolors="white", linewidths=0.6, zorder=5, clip_on=False)
    labels = [(tx, ty, f"{gene} {t.log2fc:+.2f}" + (" (off scale)" if off_scale else ""), INK)]
    order = [i for i in np.argsort(rest.log10q.to_numpy()) if found[i]]
    flagged = [i for i in order if near[i] or strong[i] or weak[i]]
    for i in list(dict.fromkeys([*order[:3], *flagged, *order]))[:6]:
        name = rest.index[i]
        k = own_sites.get(name)
        suffix = f" ({k} mm)" if k is not None else " (near)" if name in cis[gene].index else ""
        colour = SITE_COLOR if k is not None and k <= 2 else "#c96a6a" if k == 3 else CIS_COLOR if name in cis[gene].index else "0.15"
        labels.append((x[i], y[i], name + suffix, colour))

    ax.axhline(-np.log10(Q), color="0.35", linewidth=0.6, linestyle="--", zorder=1)
    ax.axvline(0, color="0.75", linewidth=0.5, zorder=1)
    ax.set_xlim(-1.04 * x_lim, 1.04 * x_lim)
    ax.set_ylim(-0.03 * y_top, 1.04 * y_top)
    ax.tick_params(labelsize=7)
    if first:
        ax.set_ylabel("−log10 q (BH)", fontsize=7)
    else:
        ax.set_yticklabels([])
    down, up = int((found & (rest.z.to_numpy() < 0)).sum()), int((found & (rest.z.to_numpy() > 0)).sum())
    if panel == "controls":
        ax.set_title(f"controls vs controls\n{down} down · {up} up", fontsize=7.5, color="0.25")
        ax.set_facecolor("#f6f6f6")
    else:
        kd = guides.loc[(guides.gene == gene) & (guides.guide == panel), "kd"].iloc[0]
        ax.set_title(f"{panel}  (map KD {kd:+.2f})\n{down} down · {up} up", fontsize=7.5, color=GUIDE_COLORS[panel])
    place_labels(ax, labels)


def fold_strip(ax, fig, gene, passed, fold, max_genes=40):
    """Every gene that passes in at least one guide: its log2 fold change in the four guides."""
    any_hit = passed.any(axis=1)
    if not any_hit.any():
        ax.axis("off")
        ax.text(0.5, 0.5, f"No gene beyond {gene} passes q < {Q} in any guide.", ha="center", va="center",
                fontsize=8, transform=ax.transAxes)
        return
    chosen = passed.index[any_hit]
    order = pd.DataFrame({"n": passed.loc[chosen].sum(axis=1), "first": passed.loc[chosen].to_numpy().argmax(axis=1),
                          "fc": fold.loc[chosen].mean(axis=1)}, index=chosen)
    order = order.sort_values(["n", "first", "fc"], ascending=[False, True, True])
    shown = list(order.index[:max_genes])
    matrix = fold.loc[shown, LABELS].T.to_numpy()
    limit = float(min(2.0, max(0.5, np.nanmax(np.abs(matrix)))))
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -limit, limit), interpolation="nearest")
    for r, guide in enumerate(LABELS):
        columns = np.flatnonzero(passed.loc[shown, guide].to_numpy())
        ax.scatter(columns, np.full(len(columns), r), s=5, color=INK, linewidths=0)
    ax.set_yticks(range(4), LABELS, fontsize=7)
    for tick, guide in zip(ax.get_yticklabels(), LABELS):
        tick.set_color(GUIDE_COLORS[guide])
    strong_sites = set(sites.loc[sites.Guide.isin(guides.loc[guides.gene == gene, "guide_id"]) & (sites.mismatches <= 2), "gene"])
    ax.set_xticks(range(len(shown)), [g if len(g) <= 13 else g[:12] + "…" for g in shown], rotation=90, fontsize=5.5)
    for tick, name in zip(ax.get_xticklabels(), shown):
        tick.set_color(SITE_COLOR if name in strong_sites else CIS_COLOR if name in cis[gene].index else "0.15")
    extra = f", first {len(shown)} shown" if len(order) > len(shown) else ""
    ax.set_title(f"log2 fold change of every gene that passes q < {Q} in at least one guide ({len(order)} genes{extra}; "
                 f"dot = passes in that guide; genes shared by more guides first)", fontsize=6.5)
    bar = fig.colorbar(image, ax=ax, fraction=0.015, pad=0.01)
    bar.ax.tick_params(labelsize=6)
    bar.set_label("log2 FC", fontsize=6)


def response_figure(gene):
    passed, fold, sign = hit_matrix(gene)
    x_lim, y_top = axis_limits(gene)
    n = len(panel_rows[gene]["controls"])
    fig = plt.figure(figsize=(9, 5.3))
    grid = fig.add_gridspec(2, 5, height_ratios=[2.6, 1.0], hspace=0.62, wspace=0.08,
                            left=0.07, right=0.93, top=0.8, bottom=0.2)
    axes = [fig.add_subplot(grid[0, k]) for k in range(5)]
    for k, (ax, panel) in enumerate(zip(axes, PANELS)):
        volcano_panel(ax, gene, panel, passed, sign, x_lim, y_top, first=(k == 0))
    axes[2].set_xlabel("log2 fold change vs depth-matched controls (ratio of mean CP10k)", fontsize=7)
    fig.suptitle(f"{gene}: transcriptome response of each guide. N = {n} cells per panel (every guide subsampled to the "
                 f"gene's smallest; last panel: N control cells,\nwhat no effect looks like). Wilcoxon rank-sum on CP10k "
                 f"against calibration controls matched to the panel's sequencing depth; BH q within each panel, dashed "
                 f"q = {Q}.\nOrange: passes in this guide only; blue: also in a sibling guide with the same sign; brown: a sibling "
                 f"passes with the opposite sign. Rings: purple = gene within 100 kb of the target;\nred = the gene's promoter "
                 f"holds a site of this guide with ≤ 2 mismatches, pink = 3 mismatches. Star: the target in this panel's cells.",
                 fontsize=6.3, y=0.995)
    fold_strip(fig.add_subplot(grid[1, :]), fig, gene, passed, fold)
    return fig

# %% [overview]
hit_table = summary.pivot(index="gene", columns="panel", values="hits")[PANELS]
kd_table = summary.pivot(index="gene", columns="panel", values="map KD")[LABELS]
fig_overview, ax = plt.subplots(figsize=(9, 7.6), layout="constrained")
shade = np.log10(hit_table.to_numpy(dtype=float) + 1)
ax.imshow(shade, cmap="Oranges", vmin=0, vmax=3.2, aspect="auto")
for r, gene in enumerate(hit_table.index):
    for c, panel in enumerate(PANELS):
        value = int(hit_table.loc[gene, panel])
        text = f"{value}" if panel == "controls" else f"{value}\nKD {kd_table.loc[gene, panel]:+.2f}"
        ax.text(c, r, text, ha="center", va="center", fontsize=7.5, color="white" if shade[r, c] > 2.2 else INK)
ax.set_xticks(range(5), [*LABELS, "controls vs controls"], fontsize=8)
for tick, panel in zip(ax.get_xticklabels(), PANELS):
    tick.set_color(GUIDE_COLORS.get(panel, "0.25"))
ax.set_yticks(range(16), [f"{g}  (N = {cells_table.loc[g, 'N']})" for g in hit_table.index], fontsize=8)
ax.set_title(f"Genes each guide moves: q < {Q} (Wilcoxon, depth-matched controls, BH within the panel), the target "
             f"itself excluded.\nAll guides of a gene use the same N cells, so counts compare within a row, not between "
             f"rows.\nKD = knockdown of the target on the 01.6 map (all cells).", fontsize=7.5)
plt.show()

# %% [overview_text]
per_gene = hit_table[LABELS]
top, second = per_gene.max(axis=1), per_gene.apply(lambda r: r.sort_values().iloc[-2], axis=1)
quiet = per_gene.index[top < QUIET].tolist()
one_guide = per_gene.index[(top >= QUIET) & (top >= ONE_GUIDE_FOLD * (second + 1))].tolist()
several = [g for g in per_gene.index if g not in quiet and g not in one_guide]
leader = per_gene.idxmax(axis=1)
display(Markdown(
    f"**Three patterns** (descriptive thresholds: “quiet” — every guide moves fewer than {QUIET} genes; “one guide” — "
    f"the leader moves at least {QUIET} genes and at least {ONE_GUIDE_FOLD} × (the next guide's count + 1)):\n\n"
    f"* **Almost nothing beyond the target** ({len(quiet)}): {', '.join(quiet)}.\n"
    f"* **A response in several guides** ({len(several)}): "
    + ", ".join(f"{g} ({' / '.join(str(int(v)) for v in per_gene.loc[g])})" for g in several) + ".\n"
    f"* **A response of its own in one guide** ({len(one_guide)}): "
    + ", ".join(f"{g} {leader[g]} ({int(top[g])} against ≤ {int(second[g])} in the others)" for g in one_guide) + ".\n\n"
    f"Controls vs controls at the same N, genes over all 16 rows: {int(hit_table['controls'].sum())}."))

# %% [gene_page]
def gene_text(gene):
    """Numbers for the gene's figure: hits per guide, shared and private genes, sites and neighbours among the hits."""
    passed, fold, sign = hit_matrix(gene)
    rows = summary.loc[(summary.gene == gene) & (summary.panel != "controls")].set_index("panel")
    parts = [f"**{gene}, N = {int(rows.N.iloc[0])}.** Genes at q < {Q} (down / up): "
             + "; ".join(f"{g} {int(rows.loc[g, 'down'])} / {int(rows.loc[g, 'up'])}" for g in LABELS)
             + f". Controls vs controls: {int(summary.loc[(summary.gene == gene) & (summary.panel == 'controls'), 'hits'].iloc[0])}."]
    agree = passed.sum(axis=1)
    same_sign = sign.where(passed).nunique(axis=1) <= 1
    common = agree.index[(agree >= 3) & same_sign]
    if len(common):
        top_common = fold.loc[common].mean(axis=1).abs().sort_values(ascending=False).index[:6]
        parts.append(f"Shared (pass in ≥ 3 guides, one sign): {len(common)}; strongest — "
                     + ", ".join(f"{g} ({signed(fold.loc[g].mean())})" for g in top_common) + ".")
    mixed = passed.index[(agree >= 2) & ~same_sign]
    if len(mixed):
        parts.append(f"With different signs in different guides: {len(mixed)} — " + ", ".join(
            f"{n} (" + ", ".join(f"{g} {signed(fold.loc[n, g])}" for g in LABELS if passed.loc[n, g]) + ")" for n in mixed[:5]) + ".")
    for g in LABELS:
        tags = status(gene, g, passed, sign)
        own = tags.index[tags == "private"]
        if len(own) >= 3:
            strongest = results[(gene, g, "matched")].loc[own].log10q.sort_values().index[:5]
            parts.append(f"Only in {g}: {len(own)}; first by q — "
                         + ", ".join(f"{n} ({signed(fold.loc[n, g])})" for n in strongest) + ".")
    flagged = []
    for g in LABELS:
        for name, mm in site_mismatches(gene, g).items():
            if name in passed.index and passed.loc[name, g]:
                flagged.append(f"{name} in {g} ({mm} mm, {signed(fold.loc[name, g])})")
    if flagged:
        parts.append("Promoter sites of the guide among the hits: " + "; ".join(flagged) + ".")
    near = [n for n in cis[gene].index if n in passed.index and passed.loc[n].any()]
    if near:
        parts.append("Neighbours (≤ 100 kb) among the hits: " + "; ".join(
            f"{n} ({cis[gene][n]:.1f} kb: " + ", ".join(f"{g} {signed(fold.loc[n, g])}" for g in LABELS if passed.loc[n, g]) + ")"
            for n in near) + ".")
    return " ".join(parts)


gene_figures = {}


def show_gene(gene):
    display(Image(filename=str(NB016 / f"gene_map_{gene}.png"), width=990))
    fig = response_figure(gene)
    plt.show()
    gene_figures[gene] = fig
    display(Markdown(gene_text(gene)))

# %% [kd_vs_response]
guide_rows = summary.loc[summary.panel != "controls"].copy()
fig_kd, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
cmap = plt.get_cmap("tab20")
for k, gene in enumerate(GENES):
    own = guide_rows.loc[guide_rows.gene == gene].sort_values("map KD")
    ax.plot(own["map KD"], own.hits + 1, color=cmap(k % 20), linewidth=0.8, alpha=0.7)
    ax.scatter(own["map KD"], own.hits + 1, color=cmap(k % 20), s=18, zorder=3, label=gene)
ax.set_yscale("log")
ax.set(xlabel="knockdown of the target on the 01.6 map (log2, all cells)", ylabel="genes at q < 0.05 + 1 (same N within a gene)",
       title="Response size against knockdown depth: 64 guides, lines join the guides of one gene")
ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
plt.show()
rho_all = stats.spearmanr(-guide_rows["map KD"], guide_rows.hits).statistic
within = [stats.spearmanr(-g["map KD"], g.hits).statistic for _, g in guide_rows.groupby("gene") if g.hits.nunique() > 1]
deepest = guide_rows.loc[guide_rows.groupby("gene")["map KD"].idxmin()].set_index("gene").panel
largest = guide_rows.loc[guide_rows.groupby("gene").hits.idxmax()].set_index("gene").panel
display(Markdown(
    f"Spearman of knockdown depth (−KD) with the number of genes over 64 guides: {signed(rho_all)}; within a gene on average "
    f"{signed(np.mean(within))} (from {signed(min(within))} to {signed(max(within))}, genes: {len(within)}; with four guides one "
    f"gene says almost nothing, section 11 of notebook 01.6). Genes where the guide with the deepest knockdown also moves "
    f"the most genes: {int((deepest == largest.reindex(deepest.index)).sum())} of 16. For example, in COTL1 g4 knocks down "
    f"deepest ({signed(kd_table.loc['COTL1', 'g4'])}) and moves genes: {int(hit_table.loc['COTL1', 'g4'])}; in IFT25 g2 knocks "
    f"down weakest ({signed(kd_table.loc['IFT25', 'g2'])}) and moves genes: {int(hit_table.loc['IFT25', 'g2'])}."))

# %% [sites]
pairs = []
for gene in GENES:
    for g in LABELS:
        own_sites = site_mismatches(gene, g)
        table = results[(gene, g, "matched")].drop(index=gene)
        mm = table.index.map(own_sites).to_numpy(dtype=float)
        down = (table.log10q < np.log10(Q)).to_numpy() & (table.z < 0).to_numpy()
        pairs.append(pd.DataFrame({"site": np.where(mm <= 2, "0–2 mismatches", np.where(mm == 3, "3 mismatches", "no site ≤ 3")),
                                   "near": table.index.isin(cis[gene].index), "down": down}))
pairs = pd.concat(pairs, ignore_index=True)
site_table = pairs.groupby("site").agg(pairs=("down", "size"), down_at_q=("down", "sum"), share=("down", "mean"))
near_table = pairs.groupby("near").agg(pairs=("down", "size"), down_at_q=("down", "sum"), share=("down", "mean"))
near_table.index = ["farther than 100 kb or another chromosome", "within 100 kb of the target"]
display(site_table, near_table)

# %% [summary]
summary_view = summary.pivot(index="gene", columns="panel", values="hits")[PANELS]
summary_view.columns = [f"genes {c}" for c in PANELS]
summary_view.insert(0, "N", cells_table.N)
summary_view["pattern"] = ["quiet" if g in quiet else f"one guide ({leader[g]})" if g in one_guide else "several guides"
                           for g in summary_view.index]
display(summary_view)

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_notebook01_6b")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
found_rows = []
for (gene, panel, reference), table in results.items():
    if reference != "matched":
        continue
    passed = table.loc[(table.log10q < np.log10(Q)) | (table.index == gene)]
    found_rows.append(passed.reset_index().assign(target=gene, panel=panel, N=len(panel_rows[gene][panel])))
pd.concat(found_rows, ignore_index=True).to_csv(out / "genes_at_q005_and_targets.csv", index=False)
summary.to_csv(out / "panel_summary.csv", index=False)
null_table.to_csv(out / "controls_vs_controls.csv")
cells_table.to_csv(out / "cells_per_guide.csv")
site_table.to_csv(out / "promoter_sites_and_hits.csv")
near_table.to_csv(out / "neighbours_and_hits.csv")
summary_view.to_csv(out / "gene_patterns.csv")
depth_null.to_csv(out / "shallow_fake_guides.csv")
low.to_csv(out / "shallow_guides_depth_comparison.csv")
parameters = {"seed": SEED, "min_detection": MIN_DETECTION, "q": Q, "depth_bins": DEPTH_BINS, "cis_window_bp": CIS_WINDOW,
              "pattern_quiet_below": QUIET, "pattern_one_guide_fold": ONE_GUIDE_FOLD, "shallow_check_below": SHALLOW,
              "notebook_01_6_run": NB016.name, "notebook_01_5_run": NB015.name, "genes_tested": int(len(universe)),
              "calibration_cells": int(len(cal)), "evaluation_cells": int(len(eva)),
              "kernel_python": sys.executable, "guide_response_module": gr.__file__,
              "kernel_versions": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "matplotlib"]}}
(out / "parameters.json").write_text(json.dumps(parameters, indent=2, ensure_ascii=False) + "\n")
for name, figure in [("overview", fig_overview), ("controls_two_tests", fig_null), ("knockdown_vs_response", fig_kd),
                     ("shallow_fake_guides", fig_depth_null),
                     *[(f"response_{gene}", fig) for gene, fig in gene_figures.items()]]:
    figure.savefig(out / f"{name}.png", dpi=150)
print("Results:", out.relative_to(ROOT), f"({len(list(out.iterdir()))} files)")
