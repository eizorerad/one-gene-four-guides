# %% [setup]
from pathlib import Path
from datetime import datetime, timezone
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from IPython.display import display, Markdown
from scipy import stats

from ogfg import guide_context as gc
from ogfg.bigwig import BigFile
from ogfg.sequence_scan import gencode_tss

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config/cohort.yml").exists())
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
RAW = ROOT / "data/raw"
REG = RAW / "regulatory_k562"
GUIDE_RUN = ROOT / "results/runs/20260929T183041Z_cohort_guide_coordinates_v1"
NB015 = ROOT / "results/runs/20260927T202534Z_notebook01_5"
SEED, N_BOOT, N_PERMUTATIONS, N_LOGO, N_POWER = 20260908, 2000, 200_000, 2000, 4000
MIN_DETECTION = 0.10       # genes whose target is detected in fewer control cells are "not resolvable"
Q_THRESHOLD = 0.05 / 16    # Cochran Q: a gene is "heterogeneous" below this p (Bonferroni over 16 genes)
SITE_DISTANCE = 3          # breaks this close (bp), same strand: the same site
FLOOR = -4.32              # log2 knockdown reached if 5% of the cells carry a wrong guide (Jost et al., 2020)
CO_LOCATED = 20            # all four breaks within this many bp: "context constant"

KD_CMAP = LinearSegmentedColormap.from_list("magma_light", plt.cm.magma(np.linspace(0.14, 1.0, 256)))   # deepest knockdown is not pure black

plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 3)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

# %% [guides]
guides = pd.read_csv(GUIDE_RUN / "cohort_guides_hg38.csv")
design = pd.read_csv(RAW / "authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt", sep="\t")
design = design.dropna(subset=["Target Gene Symbol"])
design["guide_id"] = design["Target Gene Symbol"] + "_" + design["sgRNA Sequence"]
guides = guides.merge(design.set_index("guide_id")[["Orientation", "On-Target Efficacy Score", "DHS Score", "Picking Round"]],
                      left_on="guide_id", right_index=True, validate="one_to_one")
guides = guides.rename(columns={"On-Target Efficacy Score": "on_target", "DHS Score": "dhs", "Picking Round": "picking_round"})
assert len(guides) == 64 and guides.gene.nunique() == 16
guides["offset"] = [int(gc.offset_from_tss(int(r.crispick_cut_position), r.target_strand, int(r.crispick_tss)))
                    for r in guides.itertuples()]
assert (guides.offset == guides.cut_tss_offset).all()
guides["zone_distance"] = gc.distance_from_zone(guides.offset)
guides["gc"] = guides.spacer.map(lambda s: (s.count("G") + s.count("C")) / 20)
guides["antisense"] = (guides.Orientation == "antisense").astype(int)
noise = pd.read_csv(NB015 / "guide_signal_noise.csv").set_index("Guide")
private = pd.read_csv(NB015 / "per_guide_private.csv").set_index("Guide")
neighbours = pd.read_csv(NB015 / "neighbour_repression.csv").rename(columns={"target": "gene"}).drop(columns="Unnamed: 0")
spacer_pairs = pd.read_csv(NB015 / "spacer_pairs.csv").rename(columns={"target": "gene"})[["gene", "pair", "shared_nt"]]
assert (noise.loc[guides.guide_id, "guide"].to_numpy() == guides.guide.to_numpy()).all()
authors = pd.read_csv(RAW / "authors_reference/CRISPRko-CRISPRi-perturbseq-benchmark-guides.csv")
authors = authors.loc[authors.modality == "CRISPRi"].set_index("guide_id_long").guide_id_short
guides["author_id"] = guides.gene + "_" + design.set_index("guide_id").loc[guides.guide_id, "Pick Order"].astype(int).astype(str).to_numpy()
listed = authors.reindex(guides.guide_id)
assert (listed.dropna().to_numpy() == guides.author_id[listed.notna().to_numpy()].to_numpy()).all()  # 62 of 64 are listed as CRISPRi
guides["signal"] = noise.loc[guides.guide_id, "signal"].to_numpy()
guides["private_decreases"] = private.loc[guides.guide_id, "private_decreases_z_below_-5"].to_numpy()
guides = guides.set_index("guide_id", drop=False)
GENES = sorted(guides.gene.unique())
print(f"{len(guides)} guides, {len(GENES)} genes; every offset reproduces the CRISPick value.")
display(guides.loc[guides.gene == "COTL1", ["guide", "author_id", "chrom", "strand", "spacer_start", "spacer_end", "offset",
                                             "zone_distance", "gc", "on_target", "dhs", "picking_round", "cells_published"]])

# %% [knockdown]
meta = pd.read_csv(DATA / "cells.csv")
gene_names = pd.read_csv(DATA / "genes_all.csv")["gene"]

# The same three control pools as in notebook 01; the calibration part is the baseline.
pool = pd.Series("perturbation", index=meta.index)
for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
    parts = np.array_split(rng.permutation(group.index), 3)
    for name, indices in zip(["calibration", "construction", "evaluation"], parts):
        pool.loc[indices] = name
calibration = np.flatnonzero(pool == "calibration")

counts = gc.gene_counts_per_cell(DATA, pd.Index(gene_names).get_indexer(GENES), len(gene_names))
cp10k = pd.DataFrame(1e4 * counts / meta.total_counts.to_numpy()[:, None], columns=GENES)
guide_of_cell = meta.Guide.to_numpy()
rows = []
for gene_number, gene in enumerate(GENES):
    baseline_cells = cp10k[gene].to_numpy()[calibration]
    baseline_raw = counts[calibration, gene_number].mean()
    for guide in guides.loc[guides.gene == gene].itertuples():
        mask = guide_of_cell == guide.guide_id
        seed = np.random.SeedSequence([SEED, gene_number, int(guide.guide[1:]), 1601])
        boot = gc.knockdown_bootstrap(cp10k[gene].to_numpy()[mask], baseline_cells, N_BOOT, np.random.default_rng(seed))
        raw_mean = counts[mask, gene_number].mean()
        rows.append({"guide_id": guide.guide_id, "cells": int(mask.sum()), "detected": float((counts[mask, gene_number] > 0).mean()),
                     "detected_ctrl": float((counts[calibration, gene_number] > 0).mean()),
                     "kd": boot["log2"], "kd_low": boot["ci_low"], "kd_high": boot["ci_high"], "se_guide": boot["se_guide"],
                     "kd_raw": float(np.log2(raw_mean / baseline_raw)) if raw_mean > 0 else -8.0})
knockdown = pd.DataFrame(rows).set_index("guide_id")
difference = (knockdown.kd - noise.loc[knockdown.index, "target_log2"]).abs().max()
assert difference < 1e-4 and (knockdown.cells == guides.cells_published).all()
guides = guides.join(knockdown)
guides["depth"] = -guides.kd          # knockdown depth: larger = deeper repression
guides["floored"] = guides.kd <= FLOOR
print(f"Knockdown of all 64 guides reproduces notebook 01.5 (largest difference {difference:.1e}); {N_BOOT} bootstrap resamples per guide.")
display(guides.loc[guides.gene == "COTL1", ["guide", "cells", "detected", "detected_ctrl", "kd", "kd_low", "kd_high", "se_guide", "kd_raw"]])

# Do the within-gene rankings survive a change of estimator? (genes with target detection >= 10% in controls)
readable = [g for g in GENES if guides.loc[guides.gene == g, "detected_ctrl"].iloc[0] >= MIN_DETECTION]
by_detection = [stats.spearmanr(guides.loc[guides.gene == g, "depth"], -guides.loc[guides.gene == g, "detected"]).statistic for g in readable]
by_raw = [stats.spearmanr(guides.loc[guides.gene == g, "depth"], -guides.loc[guides.gene == g, "kd_raw"]).statistic for g in readable]
print(f"Within-gene ranking of the mean-ratio knockdown against the ranking by target detection rate: mean Spearman {np.mean(by_detection):.2f}; against the raw-UMI estimate: {np.mean(by_raw):.2f} ({len(readable)} genes with detection >= {MIN_DETECTION:.0%}).")
print(f"{int(guides.floored.sum())} guides are at or beyond the 5% floor of {FLOOR} log2 and are not ranked against each other: {', '.join(guides.index[guides.floored].map(lambda i: guides.loc[i, 'gene'] + ' ' + guides.loc[i, 'guide']))}.")

# %% [sites]
pairs = gc.matched_pairs(guides, SITE_DISTANCE)
pairs_any_strand = gc.matched_pairs(guides, SITE_DISTANCE, same_strand_only=False)
site_share = gc.same_site_variance_share(pairs, guides)
share_variants = gc.same_site_share_variants(pairs, pairs_any_strand, guides, 10_000, np.random.SeedSequence([SEED, 1620]))
guides_in_pairs = pairs.groupby("gene").apply(lambda s: len(set(s.guide_a) | set(s.guide_b)), include_groups=False)
disjoint_pairs = int((guides_in_pairs // 2).sum())                                             # pairs that can be chosen without a shared guide
pairs_sharing_a_guide = int(pairs.groupby("gene").size()[pairs.groupby("gene").size() > guides_in_pairs // 2].sum())
distinct_sites = guides.groupby("gene").offset.agg(lambda s: 1 + int((np.diff(np.sort(s.to_numpy())) > 5).sum()))
display(pairs[["gene", "guide_a", "guide_b", "cut_distance", "d_depth", "se_diff", "z", "d_on_target", "d_gc"]].round(2))
pairs_opposite = pairs_any_strand.loc[~pairs_any_strand.same_strand, ["gene", "guide_a", "guide_b", "cut_distance", "d_depth", "se_diff", "z", "d_on_target", "d_gc"]].reset_index(drop=True)
display(pairs_opposite.round(2))
print(f"{site_share['pairs']} same-strand pairs in {site_share['genes']} genes have breaks at most {SITE_DISTANCE} bp apart; {site_share['pairs_above_2se']} of them differ in knockdown by more than 2 SE, where about {share_variants['expected_pairs_above_2se']:.1f} would by noise alone (median |difference| {site_share['median_abs_delta']:.2f} log2, median within-gene SD {site_share['median_within_gene_sd']:.2f} log2).")
print(f"Noise-corrected variance between guides at one site: {site_share['pair_variance']:.2f} log2^2, against {site_share['gene_variance']:.2f} log2^2 between all four guides of the same genes: a ratio of {site_share['share']:.0%}. The ratio is not stable: {share_variants['equal_genes']:.0%} when every gene counts once, {share_variants['opposite_strand']:.0%} when the {share_variants['opposite_strand_pairs']} opposite-strand pair within {SITE_DISTANCE} bp is added, {share_variants['bootstrap_low']:.0%} to {share_variants['bootstrap_high']:.0%} (95%) when the genes are resampled.")
print(f"Breaks within 5 bp of each other, on either strand, cut nearly the same site: the 64 guides make {int(distinct_sites.sum())} distinct sites; {', '.join(distinct_sites.index[distinct_sites == 2])} have only two.")

# %% [tss]
tss_annotation = gencode_tss(RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz").replace({"gene": {"HSPB11": "IFT25"}})
TSS_TRACKS = {"+": {"RAMPAGE": ["ENCFF434CDZ", "ENCFF058ICP"], "CAGE": ["ENCFF984SIR", "ENCFF213LMH"]},
              "-": {"RAMPAGE": ["ENCFF211HCL", "ENCFF669JOT"], "CAGE": ["ENCFF034IZI", "ENCFF602FWY"]}}
tss_rows, profiles, start_rows = [], {}, []
for gene, r in guides.drop_duplicates("gene").set_index("gene").iterrows():
    design_tss = int(r.crispick_tss)
    per_assay, everything = {}, []
    for assay, accessions in TSS_TRACKS[r.target_strand].items():
        tracks = [BigFile(REG / f"{a}.bigWig") for a in accessions]
        per_assay[assay] = gc.resolve_tss(gc.tss_signal(tracks, r.chrom, design_tss), r.target_strand, design_tss)
        everything += tracks
    profiles[gene] = gc.tss_signal(everything, r.chrom, design_tss)
    found = gc.resolve_tss(profiles[gene], r.target_strand, design_tss)
    own = tss_annotation.loc[(tss_annotation.gene == gene) & (tss_annotation.chrom == r.chrom), "tss"].to_numpy()
    start_rows += [{"gene": gene, "offset": int((1 if r.target_strand == "+" else -1) * (x - design_tss))} for x in own if abs(x - design_tss) <= 3000]
    tss_rows.append({"gene": gene, "chrom": r.chrom, "strand": r.target_strand, "design_tss": design_tss,
                     "signal_total": found["signal_total"], "peak_position": found["peak_position"], "peak_offset": found["peak_offset"],
                     "peak_signal": found["peak_signal"], "rampage_peak_offset": per_assay["RAMPAGE"]["peak_offset"],
                     "cage_peak_offset": per_assay["CAGE"]["peak_offset"],
                     "status": gc.tss_status(found["signal_total"], per_assay["RAMPAGE"]["peak_offset"], per_assay["CAGE"]["peak_offset"]),
                     "gencode_starts_1kb": int((np.abs(own - design_tss) <= gc.TSS_HALF_WIDTH).sum()),
                     "nearest_gencode_bp": int(np.abs(own - design_tss).min())})
tss_info = pd.DataFrame(tss_rows).set_index("gene")
tss_info["resolved"] = tss_info.status == "resolved"
gencode_starts = pd.DataFrame(start_rows).sort_values(["gene", "offset"])
display(tss_info[["strand", "signal_total", "status", "peak_offset", "rampage_peak_offset", "cage_peak_offset", "nearest_gencode_bp"]].round(1))
print(f"K562 TSS status (pooled signal >= {gc.RESOLVED_TSS_MIN_SIGNAL:g} within ±{gc.TSS_HALF_WIDTH} bp and RAMPAGE and CAGE peaks within 50 bp): {int((tss_info.status == 'resolved').sum())} resolved, {int((tss_info.status == 'ambiguous').sum())} ambiguous, {int((tss_info.status == 'weak').sum())} weak; the annotated design TSS is a GENCODE v32 start for {int((tss_info.nearest_gencode_bp == 0).sum())} of 16.")

# %% [tracks]
dnase, h3k4me3, h3k27ac = [BigFile(REG / f"{a}.bigWig") for a in ("ENCFF414OGC", "ENCFF806YEZ", "ENCFF849TDM")]
ccre = BigFile(REG / "encodeCcreK562.bb")
rows = []
for r in guides.itertuples():
    foot = gc.footprint(r.spacer_start, r.spacer_end, r.pam_start, r.pam_end)
    hist = gc.histone_window(int(r.crispick_cut_position))
    d_mean, d_cover = gc.window_mean(dnase, r.chrom, *foot)
    k4_mean, k4_cover = gc.window_mean(h3k4me3, r.chrom, *hist)
    k27_mean, k27_cover = gc.window_mean(h3k27ac, r.chrom, *hist)
    entries = ccre.entries(r.chrom, foot[0] - 1, foot[1])
    base = gc.downstream_base(int(r.crispick_cut_position), r.target_strand)
    status = tss_info.loc[r.gene, "status"]
    coverage = gc.design_window_coverage(profiles[r.gene], int(r.crispick_cut_position), r.target_strand) if status != "weak" else np.nan
    rows.append({"guide_id": r.guide_id, "dnase": d_mean, "h3k4me3": k4_mean, "h3k27ac": k27_mean,
                 "signal_covered": min(d_cover, k4_cover, k27_cover),
                 "promoter_bp": gc.ccre_overlap_bp(entries, *foot), "ccre_class": gc.ccre_class_at(entries, base),
                 "coverage": coverage,
                 "k562_offset": (int(gc.offset_from_tss(int(r.crispick_cut_position), r.target_strand, int(tss_info.loc[r.gene, "peak_position"])))
                                 if status == "resolved" else np.nan)})
regulatory = pd.DataFrame(rows).set_index("guide_id")
assert regulatory.signal_covered.min() == 1.0
features = guides.join(regulatory)
features["log2_cells"] = np.log2(features.cells)
features["kd_bound"] = np.log2(np.maximum(1 - features.coverage, 2.0 ** -8))     # deepest knockdown if only initiation inside the window were silenced
features["beyond_bound"] = features.kd < features.kd_bound - 2 * features.se_guide
print(f"A K562 promoter cCRE covers the whole 23-nt footprint of {int((regulatory.promoter_bp == 23).sum())} guides, part of it for {int(((regulatory.promoter_bp > 0) & (regulatory.promoter_bp < 23)).sum())}, none of it for {int((regulatory.promoter_bp == 0).sum())}; all tracks cover every base of every window.")
display(features.loc[features.gene == "COTL1", ["guide", "offset", "dnase", "h3k4me3", "h3k27ac", "promoter_bp", "ccre_class", "coverage", "k562_offset", "kd"]])

# %% [features]
FEATURES = {"offset": "offset from the design TSS (bp, downstream +)", "on_target": "CRISPick RS3seq on-target score",
            "dnase": "K562 DNase, 23-nt footprint", "h3k4me3": "K562 H3K4me3, 201 bp", "h3k27ac": "K562 H3K27ac, 201 bp",
            "gc": "GC fraction of the spacer", "antisense": "guide antisense to the gene", "dhs": "CRISPick DHS flag",
            "picking_round": "CRISPick picking round", "zone_distance": "distance from the preferred zone [25, 75] (bp)"}
PRIMARY = ["offset", "on_target"]
DESCRIPTIVE = {"promoter_bp": "footprint bases in a K562 promoter cCRE", "log2_cells": "log2 cells of the guide (reverse-causation diagnostic)",
               "coverage": "share of K562 TSS signal for which the break lies in the design window (post hoc)"}
by_gene = features.groupby("gene")
spread = pd.DataFrame({name: by_gene[name].agg(lambda s: s.max() - s.min()) for name in [*FEATURES, *DESCRIPTIVE]})
fold = pd.DataFrame({name: by_gene[name].agg(lambda s: s.max() / s.min() if s.min() > 0 else np.nan) for name in ["dnase", "h3k4me3", "h3k27ac"]})
feature_variation = pd.DataFrame({"within-gene range, median": spread.median(), "genes where constant": (spread == 0).sum()})
display(feature_variation.rename(index={**FEATURES, **DESCRIPTIVE}))
feature_variation["genes where varying"] = 16 - feature_variation["genes where constant"]
collinear = pd.DataFrame({name: by_gene.apply(lambda s, n=name: np.nan if np.ptp(s[n]) == 0 else stats.spearmanr(s.offset, s[n]).statistic, include_groups=False) for name in ["dnase", "h3k4me3", "h3k27ac"]})
print(f"Within a gene the chromatin follows the offset: mean Spearman with the offset {collinear.dnase.mean():.2f} (DNase), {collinear.h3k4me3.mean():.2f} (H3K4me3), {collinear.h3k27ac.mean():.2f} (H3K27ac); exactly ±1 in {int((collinear.dnase.abs() > 0.999).sum())}, {int((collinear.h3k4me3.abs() > 0.999).sum())}, {int((collinear.h3k27ac.abs() > 0.999).sum())} of 16 genes. Median max/min over the four guides: {fold.dnase.median():.2f}, {fold.h3k4me3.median():.2f}, {fold.h3k27ac.median():.2f}.")
chromatin_summary = pd.DataFrame({"spearman_with_offset_mean": collinear.mean(), "genes_exactly_pm1": (collinear.abs() > 0.999).sum(), "max_over_min_median": fold.median()})
inside = features.offset.between(*gc.PREFERRED_ZONE)
tier_rule = np.select([inside & (features.dhs == 1), inside, features.offset.between(0, 100)], [1, 2, 3], default=4)
tiers = features.groupby("picking_round").agg(guides=("offset", "size"), offset_min=("offset", "min"), offset_max=("offset", "max"), dhs_min=("dhs", "min"), dhs_max=("dhs", "max"))
display(tiers)
assert (tier_rule == features.picking_round.to_numpy()).all()
print(f"{int((~inside).sum())} of 64 guides lie outside the preferred zone [25, 75]; the CRISPick picking round is exactly: 1 = DHS flag 1 inside the zone, 2 = DHS flag 0 inside it, 3 = outside it within [0, 100], 4 = beyond.")
dnase_by_dhs = features.groupby("dhs").dnase.mean()
varying = [g for g in GENES if features.loc[features.gene == g, "dhs"].nunique() > 1]
dhs_summary = features.groupby("dhs").agg(guides=("dnase", "size"), dnase_mean=("dnase", "mean"), in_TMED4_NDUFV2=("gene", lambda s: int(s.isin(["TMED4", "NDUFV2"]).sum())))
within_dhs = {g: features.loc[(features.gene == g) & (features.dhs == 1), "dnase"].mean() - features.loc[(features.gene == g) & (features.dhs == 0), "dnase"].mean() for g in varying}
dhs_gene_contrasts = pd.Series(within_dhs, name="dnase_flag1_minus_flag0").rename_axis("gene").to_frame()
print(f"K562 DNase in the footprint, mean by CRISPick DHS flag: 0 -> {dnase_by_dhs[0.0]:.1f}, 1 -> {dnase_by_dhs[1.0]:.1f}; but {int(((features.dhs == 0) & features.gene.isin(['TMED4', 'NDUFV2'])).sum())} of the {int((features.dhs == 0).sum())} guides with flag 0 are in TMED4 and NDUFV2, the most accessible promoters; within the {len(varying)} genes where the flag varies the DNase of the flag-1 guides is higher in {sum(v > 0 for v in within_dhs.values())} ({', '.join(f'{g} {v:+.2f}' for g, v in within_dhs.items())}).")

# %% [where_figure]
fig_where, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
cmap = KD_CMAP
for row, gene in enumerate(GENES):
    sub = features.loc[features.gene == gene]
    ax.scatter(sub.offset, np.full(len(sub), row), c=sub.kd, cmap=cmap, vmin=-5, vmax=0, s=46, edgecolor="black", linewidth=0.5, zorder=3)
    info = tss_info.loc[gene]
    if info.status == "weak":       # the position of a peak in a weak signal is noise: no bar
        ax.text(436, row, "weak TSS signal: no call", ha="right", va="center", fontsize=6.5, color="0.45", style="italic")
    else:
        ax.scatter(info.peak_offset, row, marker="|", s=260, color={"resolved": "tab:green", "ambiguous": "tab:olive"}[info.status], zorder=2)
ax.axvspan(*gc.DESIGN_WINDOW, color="0.93", zorder=0)
ax.axvspan(*gc.PREFERRED_ZONE, color="0.85", zorder=0)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_yticks(range(len(GENES)), GENES)
ax.set_xlim(-60, 440)
ax.invert_yaxis()
ax.set(xlabel="offset from the design TSS (bp, downstream +)", title="Where the 64 guides sit: colour = knockdown (log2)\nbar = dominant K562 TSS (green resolved, olive ambiguous); genes with a weak signal have no bar")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-5, 0))
fig_where.colorbar(sm, ax=ax, label="target knockdown, log2 (darker = deeper)", shrink=0.7)
plt.show()

# %% [kd_figure]
fig_kd, ax = plt.subplots(figsize=(10.5, 4.2), layout="constrained")
palette = dict(zip(["g1", "g2", "g3", "g4"], ["tab:blue", "tab:red", "tab:green", "tab:purple"]))
for k, gene in enumerate(GENES):
    sub = features.loc[features.gene == gene]
    x = k + np.linspace(-0.27, 0.27, 4)
    ax.errorbar(x, sub.kd, yerr=[sub.kd - sub.kd_low, sub.kd_high - sub.kd], fmt="none", ecolor="0.72", linewidth=1)
    ax.errorbar(x, sub.kd, yerr=1.96 * sub.se_guide, fmt="none", ecolor="0.3", linewidth=2.6)
    ax.scatter(x, sub.kd, c=[palette[g] for g in sub.guide], s=22, zorder=3)
    ax.text(k, 0.35, f"{sub.detected_ctrl.iloc[0]:.0%}", ha="center", fontsize=7, color="0.3")
ax.axhline(0, color="black", linewidth=0.6)
ax.axhline(FLOOR, color="0.5", linewidth=0.8, linestyle=":")
ax.set_xticks(range(len(GENES)), GENES, rotation=90, fontsize=8)
ax.set_ylim(top=0.6)
ax.set(ylabel="log2(target RNA / control)", title="Target knockdown per guide (g1–g4 coloured). Thin line: 95% cell bootstrap including the control; thick line: guide cells only,\nthe spread that compares guides of one gene (the control cancels). Grey % = target detection in controls; dotted = 5% floor")
plt.show()
weakest, strongest = features.kd.idxmax(), features.kd.idxmin()
print(f"Knockdown runs from {features.kd.max():.2f} ({features.loc[weakest, 'gene']} {features.loc[weakest, 'guide']}) to {features.kd.min():.2f} ({features.loc[strongest, 'gene']} {features.loc[strongest, 'guide']}) log2; the median spread within a gene is {features.groupby('gene').kd.agg(lambda s: s.max() - s.min()).median():.2f} log2.")

# %% [heterogeneity]
het_rows = []
for gene in GENES:
    sub = features.loc[features.gene == gene]
    y, se = sub.kd.to_numpy(), sub.se_guide.to_numpy()
    q, p = gc.cochran_q(y, se)
    outlier, z = gc.leave_one_out_outlier(y, se)
    rest = np.arange(4) != outlier
    _, p_rest = gc.cochran_q(y[rest], se[rest])
    het_rows.append({"gene": gene, "detected_ctrl": sub.detected_ctrl.iloc[0], "min_kd": y.min(), "max_kd": y.max(),
                     "spread": y.max() - y.min(), "Q": q, "p": p, "outlier": sub.guide.iloc[outlier], "outlier_z": z,
                     "outlier_is": "weaker" if y[outlier] > np.mean(y[rest]) else "stronger", "p_rest": p_rest,
                     "pairs_separated": gc.pairs_separated(y, se), "offset_range": int(sub.offset.max() - sub.offset.min()),
                     "floored_guides": int(sub.floored.sum())})
het = pd.DataFrame(het_rows).set_index("gene")
het["informative"] = het.detected_ctrl >= MIN_DETECTION
het["heterogeneous"] = het.p < Q_THRESHOLD
het["co_located"] = het.offset_range <= CO_LOCATED
het["verdict"] = np.select(
    [~het.informative | (het.pairs_separated == 0), het.p >= 0.05, ~het.heterogeneous, het.co_located, het.p_rest >= 0.01],
    ["not resolvable", "uniform", "suggestive", "context constant, knockdown not", "one guide deviates"], default="several guides differ")
SET_A = het.index[het.heterogeneous].tolist()
SET_DETECTION = het.index[het.informative].tolist()
display(het[["detected_ctrl", "spread", "Q", "p", "pairs_separated", "outlier", "outlier_z", "outlier_is", "p_rest", "offset_range", "verdict"]])
print(f"{len(SET_A)} of 16 genes are heterogeneous beyond measurement noise (Cochran Q, p < {Q_THRESHOLD:.4f}): {', '.join(SET_A)}; {int((~het.informative).sum())} genes have target detection below {MIN_DETECTION:.0%} in controls.")
pair_z = gc.pair_table(features)          # all six pairs of every gene; the guide-only SE decides "separated"
assert (pair_z.groupby("gene").separated.sum() == het.pairs_separated).all()
set_a_share = gc.same_site_variance_share(pairs.loc[pairs.gene.isin(SET_A)], guides)
print(f"Same-site variance share within the {len(SET_A)} genes of set A only: {set_a_share['share']:.0%} ({set_a_share['pairs']} pairs in {set_a_share['genes']} genes).")

# The guide-only SE depends on the floor given to a bootstrap resample without any molecule (-8 log2 in the main run).
floor_rows = []
for floor in (-12.0, -20.0):
    for gene_number, gene in enumerate(GENES):
        se_floor = []
        for guide in guides.loc[guides.gene == gene].itertuples():
            seed = np.random.SeedSequence([SEED, gene_number, int(guide.guide[1:]), 1601])
            se_floor.append(gc.knockdown_bootstrap(cp10k[gene].to_numpy()[guide_of_cell == guide.guide_id], cp10k[gene].to_numpy()[calibration],
                                                   N_BOOT, np.random.default_rng(seed), floor=floor)["se_guide"])
        floor_rows.append({"floor": floor, "gene": gene, "q_p": gc.cochran_q(features.loc[features.gene == gene, "kd"].to_numpy(), np.array(se_floor))[1]})
floor_table = pd.DataFrame(floor_rows).set_index(["floor", "gene"])
same_set_a = all(sorted(floor_table.loc[f].index[floor_table.loc[f].q_p < Q_THRESHOLD]) == sorted(SET_A) for f in (-12.0, -20.0))
print(f"Sensitivity of the guide-only SE to the floor of the bootstrap (-8 log2 in the main run, used when a resample has no molecule at all): SPAG7 Q p = {het.loc['SPAG7', 'p']:.4f} at -8, {floor_table.loc[(-12.0, 'SPAG7'), 'q_p']:.4f} at -12 and {floor_table.loc[(-20.0, 'SPAG7'), 'q_p']:.4f} at -20; set A unchanged: {same_set_a}.")

# %% [power]
def within_gene_lists(feature, genes):
    genes = [g for g in genes if features.loc[features.gene == g, feature].notna().all()]
    xs = [features.loc[features.gene == g, feature].to_numpy(dtype=float) for g in genes]
    ys = [features.loc[features.gene == g, "depth"].to_numpy(dtype=float) for g in genes]
    return genes, xs, ys


scale = float(features.loc[features.gene.isin(SET_A)].groupby("gene").depth.std().median())
holm_first = 0.05 / 3
rows = []
for k, feature in enumerate(PRIMARY):
    genes_f, xs, ys = within_gene_lists(feature, SET_A)
    table, usable = gc.within_gene_rho_table(xs, ys)
    null = gc.null_distribution(table, usable, N_PERMUTATIONS, np.random.SeedSequence([SEED, 1610, k]))
    se_lists = [features.loc[features.gene == g, "se_guide"].to_numpy() for g, u in zip(genes_f, usable) if u]
    x_used = [x for x, u in zip(xs, usable) if u]
    for r_true in (0.3, 0.5, 0.7):
        power = gc.power_simulation(x_used, se_lists, scale, r_true, [0.05, holm_first], N_POWER, null, np.random.SeedSequence([SEED, 1611, k, int(r_true * 10)]))
        rows.append({"feature": feature, "genes": int(usable.sum()), "null_sd": float(null.std(ddof=1)), "critical_T_0.05": float(np.quantile(np.abs(null), 0.95)),
                     "true_rho": r_true, "power_0.05": power["power_0.05"], "power_holm_first": power[f"power_{holm_first:g}"]})
power_table = pd.DataFrame(rows).set_index(["feature", "true_rho"])
display(power_table.round(3))
# pipeline positive control: a feature built from the real knockdowns with a planted correlation goes through the same code
control_rows = []
ys_A = [features.loc[features.gene == g, "depth"].to_numpy() for g in SET_A]
for r_true in (0.0, 0.3, 0.5, 0.7):
    x_syn = gc.synthetic_feature(ys_A, r_true, np.random.SeedSequence([SEED, 1612, int(r_true * 10)]))
    table, usable = gc.within_gene_rho_table(x_syn, ys_A)
    result = gc.within_gene_permutation_test(table, usable, N_PERMUTATIONS, np.random.SeedSequence([SEED, 1613, int(r_true * 10)]))
    control_rows.append({"planted_rho": r_true, "mean_rho": result["mean_rho"], "p": result["p"]})
positive_control = pd.DataFrame(control_rows).set_index("planted_rho")
display(positive_control.round(4))
pairs_used = pairs.loc[pairs.d_on_target != 0]
crit = next(k for k in range(len(pairs_used) + 1) if stats.binomtest(k, len(pairs_used), 0.5).pvalue <= 0.05 and k > len(pairs_used) / 2)
pair_power = {q: float(stats.binom.sf(crit - 1, len(pairs_used), q) + stats.binom.cdf(len(pairs_used) - crit, len(pairs_used), q)) for q in (0.6, 0.7, 0.8, 0.9)}
print(f"Set A has {len(SET_A)} genes; the within-gene statistic has null SD {power_table.null_sd.iloc[0]:.3f} and needs |mean rho| >= {power_table['critical_T_0.05'].iloc[0]:.2f} for p < 0.05. A planted within-gene correlation of 0.3 / 0.5 / 0.7 is found with probability {power_table.loc[('offset', 0.3), 'power_0.05']:.2f} / {power_table.loc[('offset', 0.5), 'power_0.05']:.2f} / {power_table.loc[('offset', 0.7), 'power_0.05']:.2f} at 0.05 (offset feature, scale {scale:.2f} log2), and with {power_table.loc[('offset', 0.3), 'power_holm_first']:.2f} / {power_table.loc[('offset', 0.5), 'power_holm_first']:.2f} / {power_table.loc[('offset', 0.7), 'power_holm_first']:.2f} at the first Holm threshold {holm_first:.4f}.")
print(f"Matched-pair sign test on {len(pairs_used)} pairs: it needs {crit} agreeing pairs for p < 0.05; if the higher-scoring guide is deeper in 60% / 70% / 80% / 90% of pairs it succeeds with probability {pair_power[0.6]:.2f} / {pair_power[0.7]:.2f} / {pair_power[0.8]:.2f} / {pair_power[0.9]:.2f}.")

# %% [association]
FAMILY = list(FEATURES)


def association_table(genes, label):
    rows = []
    for k, feature in enumerate([*FAMILY, *DESCRIPTIVE]):
        genes_f, xs, ys = within_gene_lists(feature, genes)
        table, usable = gc.within_gene_rho_table(xs, ys)
        result = gc.within_gene_permutation_test(table, usable, N_PERMUTATIONS, np.random.SeedSequence([SEED, 1602, k]))
        rows.append({"feature": feature, "kind": "primary" if feature in PRIMARY else "secondary" if feature in FAMILY else "descriptive",
                     "genes": result["genes"], "mean_rho": result["mean_rho"], "same_sign_genes": result["same_sign"],
                     "null_sd": result["null_sd"], "null_abs_q95": result["null_abs_q95"], "p": result["p"],
                     "min_attainable_p": gc.minimum_attainable_p(table, usable)})
    out = pd.DataFrame(rows).set_index("feature")
    family = out.kind != "descriptive"
    out["p_holm"] = np.nan
    out["q_bh"] = np.nan
    out.loc[family, "q_bh"] = gc.benjamini_hochberg(out.loc[family, "p"].to_numpy())
    out.insert(0, "set", label)
    return out


def pair_test():
    used = pairs.loc[pairs.d_on_target != 0]
    result = gc.sign_test(used.d_on_target, used.d_depth)
    rho = stats.spearmanr(used.d_on_target, used.d_depth)
    return {"pairs": result["pairs"], "agree": result["agree"], "p": result["p"], "spearman_delta_score_delta_depth": rho.statistic, "spearman_p": rho.pvalue}


assoc_a = association_table(SET_A, f"A: Q significant ({len(SET_A)} genes)")
assoc_detection = association_table(SET_DETECTION, f"detection >= 10% ({len(SET_DETECTION)} genes)")
assoc_all = association_table(GENES, "all 16 genes")
pair_result = pair_test()
holm_p = gc.holm(np.array([assoc_a.loc["offset", "p"], assoc_a.loc["on_target", "p"], pair_result["p"]]))
assoc_a.loc["offset", "p_holm"], assoc_a.loc["on_target", "p_holm"], pair_result["p_holm"] = holm_p
display(assoc_a.drop(columns="set").round(4))
display(pd.DataFrame([pair_result]).round(4))
print(f"Within-gene Spearman with knockdown depth, labels shuffled within genes ({N_PERMUTATIONS:,} draws, reference recomputed on the genes usable for each feature). Primary tests, Holm over three: offset {holm_p[0]:.3f}, RS3seq score {holm_p[1]:.3f}, RS3seq in matched pairs {holm_p[2]:.3f}; smallest BH q over the ten features: {assoc_a.q_bh.min():.3f}.")

# %% [association_figure]
fig_assoc, ax = plt.subplots(figsize=(9.0, 5.4), layout="constrained")
order = [*FAMILY, *DESCRIPTIVE]
y = np.arange(len(order))
ax.hlines(y, -assoc_a.null_abs_q95.loc[order], assoc_a.null_abs_q95.loc[order], color="0.78", linewidth=7, zorder=1)
ax.hlines(y + 0.22, -assoc_all.null_abs_q95.loc[order], assoc_all.null_abs_q95.loc[order], color="0.86", linewidth=3, zorder=1)
ax.scatter(assoc_a.mean_rho.loc[order], y, c=["tab:red" if f in PRIMARY else "tab:blue" if f in FAMILY else "tab:orange" for f in order], s=34, zorder=3)
ax.scatter(assoc_all.mean_rho.loc[order], y + 0.22, marker="s", s=14, color="0.35", zorder=3)
ax.axvline(0, color="black", linewidth=0.7)
ax.set_yticks(y, [f"{f} ({'primary' if f in PRIMARY else 'secondary' if f in FAMILY else 'descriptive'})  genes: {assoc_a.genes.loc[f]} | {assoc_all.genes.loc[f]}" for f in order], fontsize=8)
ax.text(-0.68, order.index("dhs") + 0.05, "q >= 0.21\nby construction", ha="right", va="center", fontsize=6.5, color="0.25")
ax.invert_yaxis()
ax.set(xlabel="mean within-gene Spearman rho with knockdown depth\n(positive = deeper knockdown at a higher feature value)",
       title="Feature vs knockdown depth within genes\ncircle, thick band: set A; square, thin band: all 16 genes\nband = where shuffled labels put 95% of |mean rho|\nrow label, genes = genes in which the feature varies, in set A | in all 16",
       xlim=(-1.05, 1.05))
ax.title.set_fontsize(9)
plt.show()

# %% [integrated]
LOGO_FEATURES = list(FEATURES)
subset = features.loc[features.gene.isin(SET_A)]
logo = gc.logo_permutation_test(subset[LOGO_FEATURES].to_numpy(dtype=float), subset.depth.to_numpy(), subset.gene.to_numpy(), N_LOGO, np.random.SeedSequence([SEED, 1603]))
in_detection = features.gene.isin(SET_DETECTION)
logo_detection = gc.logo_ridge_r2(features.loc[in_detection, LOGO_FEATURES].to_numpy(dtype=float), features.loc[in_detection, "depth"].to_numpy(), features.loc[in_detection, "gene"].to_numpy())
logo_all = gc.logo_ridge_r2(features[LOGO_FEATURES].to_numpy(dtype=float), features.depth.to_numpy(), features.gene.to_numpy())
ridge_df = gc.ridge_effective_df(subset[LOGO_FEATURES].to_numpy(dtype=float), subset.gene.to_numpy())
print(f"Leave-one-gene-out ridge (features centred within genes, scaled to unit SD, lambda = 1; {ridge_df:.1f} effective degrees of freedom) on the ten features, {len(SET_A)} genes: out-of-sample R2 = {logo['r2']:.3f}; shuffled labels: median {logo['null_median']:.3f}, 95th percentile {logo['null_q95']:.3f}, p = {logo['p']:.3f}.")
print(f"Sensitivity: detection >= 10% set R2 = {logo_detection:.3f}; all 16 genes R2 = {logo_all:.3f}. A negative R2 is the expected outcome when the features carry no information.")
x_fit = gc.centre_within_genes(subset[LOGO_FEATURES].to_numpy(dtype=float), subset.gene.to_numpy())
x_fit = x_fit / np.where(x_fit.std(axis=0, ddof=1) > 0, x_fit.std(axis=0, ddof=1), 1.0)
y_fit = gc.centre_within_genes(subset[["depth"]].to_numpy(dtype=float), subset.gene.to_numpy())[:, 0]
ridge_coefficients = pd.Series(np.linalg.solve(x_fit.T @ x_fit + np.eye(x_fit.shape[1]), x_fit.T @ y_fit), index=LOGO_FEATURES)
display(ridge_coefficients.sort_values(key=abs, ascending=False).round(3).to_frame("standardised coefficient, set A fit"))

# %% [between]
between = tss_info[["status", "peak_offset", "signal_total"]].join(
    features.groupby("gene").agg(mean_kd=("kd", "mean"), kd_deepest=("kd", "min"), kd_weakest=("kd", "max"), mean_coverage=("coverage", "mean"), min_coverage=("coverage", "min"),
                                 mean_bound=("kd_bound", "mean"), beyond_bound=("beyond_bound", "sum")))
between = between.join(het[["informative"]])
usable_between = between.loc[(between.status == "resolved") & between.informative]
rho_between = stats.spearmanr(usable_between.mean_coverage, usable_between.mean_kd)
display(between.sort_values("mean_coverage").round(2))
gng5 = features.loc[features.gene == "GNG5"]
print(f"Resolved TSS and detectable target ({len(usable_between)} genes): Spearman of design-window coverage with mean knockdown = {rho_between.statistic:.2f}; a description of {len(usable_between)} points.")
print(f"GNG5: {gng5.coverage.mean():.2f} of the K562 TSS signal lies inside the design window of its guides, so silencing only that initiation could not go deeper than {gng5.kd_bound.mean():.2f} log2; the guides reach {gng5.kd.max():.2f} to {gng5.kd.min():.2f} ({int(gng5.beyond_bound.sum())} of 4 beyond the bound by more than 2 SE).")
fig_between, ax = plt.subplots(figsize=(6.8, 4.6), layout="constrained")
nudge = {"TMED4": (-6, 4, "right"), "EPB41L2": (6, 3, "left"), "MPG": (-6, -8, "right")}
for gene, r in between.iterrows():
    ax.scatter(r.mean_coverage, r.mean_kd, marker="o" if r.status == "resolved" else "^", color={"resolved": "tab:green", "ambiguous": "tab:olive", "weak": "0.6"}[r.status], edgecolor="black" if r.informative else "none", s=42)
    dx, dy, align = nudge.get(gene, (4, 3, "left"))
    ax.annotate(gene, (r.mean_coverage, r.mean_kd), fontsize=7, xytext=(dx, dy), textcoords="offset points", ha=align)
ax.scatter([], [], marker="o", color="tab:green", edgecolor="black", s=42, label="resolved K562 TSS")
ax.scatter([], [], marker="^", color="tab:olive", edgecolor="black", s=42, label="ambiguous K562 TSS")
ax.legend(loc="lower left", fontsize=7, frameon=False)
ax.text(0.97, 0.97, f"Spearman {rho_between.statistic:.2f} over the {len(usable_between)} genes with a resolved TSS\n{int((usable_between.mean_coverage >= 0.75).sum())} of {len(usable_between)} have coverage >= 0.75; one gene (GNG5) sits far left",
        transform=ax.transAxes, va="top", ha="right", fontsize=7.5)
ax.set(xlabel="share of K562 TSS signal inside the design window of the guides (mean of 4)", ylabel="mean knockdown of the gene's guides (log2)", title="Do the guides sit around the K562 TSS?\ngreen resolved, olive ambiguous; genes with weak signal are not drawn")
plt.show()

# %% [gene_card]
CCRE_COLOURS = {"Promoter": "#d62728", "Proximal enhancer": "#ff7f0e", "Distal enhancer": "#d4b800", "CA-H3K4me3": "#e377c2",
                "CA-CTCF": "#1f77b4", "CA-TF": "#9467bd", "CA": "#7f7f7f", "TF": "#8c564b", "Low-DNase": "#c7c7c7"}
X_RANGE = (-500, 700)
kd_norm = plt.Normalize(-5, 0)
gene_figures = {}
checklists = []
orderings = []
contrasts = []


def to_offset(strand, tss, genomic):
    """Genomic coordinate -> offset from the design TSS in gene orientation (downstream +)."""
    genomic = np.asarray(genomic)
    return genomic - tss if strand == "+" else tss - genomic


def along_gene(track, chrom, strand, tss):
    x = np.arange(X_RANGE[0], X_RANGE[1] + 1)
    genomic = tss + x if strand == "+" else tss - x
    values = track.values(chrom, int(genomic.min()) - 1, int(genomic.max()))
    return x, values if strand == "+" else values[::-1]


def gene_checklist(gene):
    sub = features.loc[features.gene == gene]
    h, t = het.loc[gene], tss_info.loc[gene]
    outlier = sub.loc[sub.guide == h.outlier].iloc[0]
    others = sub.loc[sub.guide != h.outlier]
    row = {"gene": gene, "detected_ctrl": h.detected_ctrl, "verdict": h.verdict, "pairs_separated": h.pairs_separated,
           "outlier": h.outlier, "outlier_is": h.outlier_is, "outlier_z": h.outlier_z, "p": h.p, "floored_guides": h.floored_guides,
           "k562_tss_status": t.status, "k562_peak_offset": int(t.peak_offset) if t.status == "resolved" else np.nan,
           "mean_coverage": float(sub.coverage.mean()) if t.status != "weak" else np.nan}
    for name in ["offset", "dnase", "h3k4me3", "h3k27ac", "on_target", "gc", "promoter_bp"]:
        value, rest = outlier[name], others[name].to_numpy()
        row[f"outlier_{name}"] = "highest" if value > rest.max() else "lowest" if value < rest.min() else "between"
        row[f"outlier_{name}_separation"] = gc.separation_ratio(float(value), rest)
        row[f"outlier_{name}_gap"] = gc.separation_gap(float(value), rest)
    return row


def show_gene(gene):
    sub = features.loc[features.gene == gene].sort_values("guide")
    r0, t = sub.iloc[0], tss_info.loc[gene]
    chrom, strand, tss = r0.chrom, r0.target_strand, int(r0.crispick_tss)
    tracks = {"K562 TSS signal (RAMPAGE + CAGE)": None, "K562 DNase": dnase, "K562 H3K4me3": h3k4me3, "K562 H3K27ac": h3k27ac}
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(9, 7.6), height_ratios=[1, 1, 1, 1, 2.9], layout="constrained")
    for ax, (label, track) in zip(axes[:4], tracks.items()):
        if track is dnase:
            dnase_x, dnase_values = along_gene(track, chrom, strand, tss)
        if track is None:
            profile = profiles[gene]
            x = to_offset(strand, tss, profile.position.to_numpy())
            order = np.argsort(x)
            ax.fill_between(x[order], profile.signal.to_numpy()[order], step="mid", color="tab:green", alpha=0.75)
        else:
            x, values = along_gene(track, chrom, strand, tss)
            ax.fill_between(x, np.nan_to_num(values), step="mid", color="0.35", alpha=0.8)
        ax.set_ylabel(label.replace(" (", "\n("), fontsize=7)
        ax.axvspan(*gc.DESIGN_WINDOW, color="0.94", zorder=0)
        ax.axvspan(*gc.PREFERRED_ZONE, color="0.86", zorder=0)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        if t.status == "resolved":
            ax.axvline(t.peak_offset, color="tab:green", linewidth=1.0, linestyle=":")
    ax = axes[4]
    ax.axvspan(*gc.DESIGN_WINDOW, color="0.94", zorder=0)
    ax.axvspan(*gc.PREFERRED_ZONE, color="0.86", zorder=0)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    lo, hi = (tss + X_RANGE[0], tss + X_RANGE[1]) if strand == "+" else (tss - X_RANGE[1], tss - X_RANGE[0])
    entries = ccre.entries(chrom, lo - 1, hi)
    for e in entries.itertuples():
        x0, x1 = sorted(to_offset(strand, tss, [e.chromStart + 1, e.chromEnd]))
        ax.add_patch(Rectangle((x0, 4.55), x1 - x0, 0.35, color=CCRE_COLOURS.get(e.cCRE_class, "0.5"), zorder=2))
    labelled = set()
    for e in tss_annotation.loc[(tss_annotation.chrom == chrom) & tss_annotation.tss.between(lo, hi)].itertuples():
        xt = int(to_offset(strand, tss, e.tss))
        forward = (e.strand == strand)
        colour = "tab:blue" if e.gene == gene else "0.4"
        ax.annotate("", xy=(xt + (40 if forward else -40), 4.2), xytext=(xt, 4.2), arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=1.0))
        if e.gene not in labelled:
            labelled.add(e.gene)
            ax.text(xt, 4.06 - 0.16 * (len(labelled) % 2), e.gene, fontsize=6, color=colour, ha="center", va="top")
    for k, g in enumerate(sub.itertuples()):
        y = 3 - k
        x0, x1 = sorted(to_offset(strand, tss, [g.spacer_start, g.spacer_end]))
        p0, p1 = sorted(to_offset(strand, tss, [g.pam_start, g.pam_end]))
        ax.add_patch(Rectangle((x0 - 0.5, y - 0.3), x1 - x0 + 1, 0.6, color=KD_CMAP(kd_norm(g.kd)), zorder=3, ec="black", lw=0.5))
        ax.add_patch(Rectangle((p0 - 0.5, y - 0.3), p1 - p0 + 1, 0.6, facecolor="black", edgecolor="white", lw=0.6, zorder=4))
        ax.text(X_RANGE[0] + 8, y, g.guide, fontsize=8, va="center", weight="bold")
        ax.text(X_RANGE[1] - 8, y, f"KD {g.kd:.2f}  [{g.kd_low:.2f}, {g.kd_high:.2f}]  offset {g.offset:+d}", fontsize=7, ha="right", va="center")
    ax.set(ylim=(-0.6, 5.3), yticks=[])
    ax.set_xlim(*X_RANGE)
    ax.set_xlabel("offset from the design TSS (bp, downstream +)\nshaded: design window [−50, +300], darker: preferred zone [25, 75]; dashed: design TSS; dotted green: K562 TSS signal peak", fontsize=7)
    fig.suptitle(f"{gene} ({chrom}, {'+' if strand == '+' else '−'} strand). Bottom panel: guide bars (black tip with white edge = PAM, colour = knockdown), K562 cCREs (coloured strip), GENCODE v32 starts (arrows)", fontsize=8)
    plt.show()
    gene_figures[gene] = fig
    view = sub[["guide", "author_id", "offset", "k562_offset", "coverage", "antisense", "zone_distance", "dnase", "h3k4me3", "h3k27ac",
                "promoter_bp", "gc", "on_target", "dhs", "picking_round", "cells", "kd", "kd_low", "kd_high", "se_guide", "floored", "signal", "private_decreases"]]
    display(view.set_index("guide").round(2))
    display(pair_z.loc[pair_z.gene == gene].drop(columns="gene").set_index(["guide_a", "guide_b"]).round(2))
    own_pairs = pairs.loc[pairs.gene == gene, ["guide_a", "guide_b", "cut_distance", "d_depth", "z", "d_on_target"]]
    if len(own_pairs):
        display(own_pairs.set_index(["guide_a", "guide_b"]).round(2))
    own_neighbours = neighbours.loc[neighbours.gene == gene].drop(columns="gene")
    own_shared = spacer_pairs.loc[spacer_pairs.gene == gene].drop(columns="gene")
    if len(own_neighbours):
        display(own_neighbours.set_index("neighbour").round(1))
    if len(own_shared):
        display(own_shared.set_index("pair"))
    dnase_peak = int(np.nan_to_num(dnase_values).argmax())      # maximum of the DNase signal within the map (x range of this figure)
    contrast = {"gene": gene, "offset_range": int(sub.offset.max() - sub.offset.min()), "dnase_fold": sub.dnase.max() / sub.dnase.min(),
                "dnase_peak_offset": int(dnase_x[dnase_peak]), "dnase_peak": float(dnase_values[dnase_peak]),
                "guide_share_of_dnase_peak_min": sub.dnase.min() / float(dnase_values[dnase_peak]),
                "guide_share_of_dnase_peak_max": sub.dnase.max() / float(dnase_values[dnase_peak]),
                "h3k4me3_fold": sub.h3k4me3.max() / sub.h3k4me3.min(), "h3k27ac_fold": (sub.h3k27ac.max() / sub.h3k27ac.min()) if sub.h3k27ac.min() > 0 else np.nan,
                "on_target_range": sub.on_target.max() - sub.on_target.min(), "gc_range": sub.gc.max() - sub.gc.min(), "cells_fold": sub.cells.max() / sub.cells.min()}
    contrasts.append(contrast)
    display(pd.DataFrame([contrast]).set_index("gene").round(2))
    check = gene_checklist(gene)
    checklists.append(check)
    display(pd.DataFrame([check]).set_index("gene").T)
    order_rows = {"gene": gene}
    for name in [*FEATURES, *DESCRIPTIVE]:
        x = sub[name].to_numpy(dtype=float)
        order_rows[name] = np.nan if np.isnan(x).any() or np.ptp(x) == 0 else stats.spearmanr(x, sub.depth.to_numpy()).statistic
    orderings.append(order_rows)
    display(pd.DataFrame([order_rows]).set_index("gene").round(2).rename(columns=lambda c: c[:9]))


# %% [gene_COTL1]
show_gene("COTL1")

# %% [gene_CTBP1]
show_gene("CTBP1")

# %% [gene_EPB41L2]
show_gene("EPB41L2")

# %% [gene_ETHE1]
show_gene("ETHE1")

# %% [gene_GNG5]
show_gene("GNG5")

# %% [gene_IFT25]
show_gene("IFT25")

# %% [gene_MGAT4B]
show_gene("MGAT4B")

# %% [gene_MPG]
show_gene("MPG")

# %% [gene_NDUFV2]
show_gene("NDUFV2")

# %% [gene_PDHA1]
show_gene("PDHA1")

# %% [gene_RPL29]
show_gene("RPL29")

# %% [gene_SH3KBP1]
show_gene("SH3KBP1")

# %% [gene_SPAG7]
show_gene("SPAG7")

# %% [gene_STK24]
show_gene("STK24")

# %% [gene_TMED4]
show_gene("TMED4")

# %% [gene_TMSB10]
show_gene("TMSB10")

# %% [bridge]
depth_panel = pd.read_csv(NB015 / "depth_adjusted_panel.csv").set_index("target")
genes_b, xs, ys = within_gene_lists("depth", SET_A)
ys = [features.loc[features.gene == g, "signal"].to_numpy(dtype=float) for g in genes_b]
table, usable = gc.within_gene_rho_table(xs, ys)
bridge = gc.within_gene_permutation_test(table, usable, N_PERMUTATIONS, np.random.SeedSequence([SEED, 1604]))
overall = stats.spearmanr(features.depth, features.signal)
gene_level = het[["spread"]].join(depth_panel[["E", "E_adj"]]).join(features.groupby("gene").signal.mean().rename("mean_signal"))
rho_e = stats.spearmanr(gene_level.spread, gene_level.E)
rho_e_adj = stats.spearmanr(gene_level.spread, gene_level.E_adj)
print(f"Response length (notebook 01.5 `signal`) against knockdown depth: within the {bridge['genes']} genes of set A mean rho = {bridge['mean_rho']:.2f} (p = {bridge['p']:.2f}); over all 64 guides Spearman {overall.statistic:.2f}.")
print(f"Over 16 genes, knockdown spread vs E: Spearman {rho_e.statistic:.2f}; vs depth-adjusted E: {rho_e_adj.statistic:.2f}.")
display(gene_level.round(3))

# %% [summary]
checklist_table = pd.DataFrame(checklists).set_index("gene")
contrast_table = pd.DataFrame(contrasts).set_index("gene")
fact_rows = []
for gene in GENES:
    sub = features.loc[features.gene == gene]
    rest = sub.loc[sub.guide != het.loc[gene, "outlier"]]
    row = {"gene": gene, "kd_rest_mean": rest.kd.mean(),
           "kd_outlier_minus_rest": sub.loc[sub.guide == het.loc[gene, "outlier"], "kd"].iloc[0] - rest.kd.mean()}
    for name in ["kd", "offset", "dnase", "h3k4me3", "h3k27ac", "on_target", "gc", "cells"]:
        row[f"{name}_min"], row[f"{name}_max"] = sub[name].min(), sub[name].max()
    fact_rows.append(row)
gene_facts = pd.DataFrame(fact_rows).set_index("gene")
summary = het[["detected_ctrl", "spread", "p", "pairs_separated", "verdict"]].join(checklist_table[["outlier", "outlier_is", "k562_tss_status", "k562_peak_offset", "mean_coverage"]])
display(summary.round(3))
print(pd.Series(summary.verdict).value_counts().to_string())

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_notebook01_6")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
tables = {"guide_features": features, "tss_signal": tss_info, "heterogeneity": het, "same_site_pairs": pairs, "power": power_table,
          "positive_control": positive_control, "association_A": assoc_a, "association_detection": assoc_detection, "association_all16": assoc_all,
          "between_genes": between, "gene_checklists": checklist_table, "bridge_gene_level": gene_level, "preferred_zone_tiers": tiers,
          "gene_facts": gene_facts, "gene_feature_rho": pd.DataFrame(orderings).set_index("gene"),
          "gene_contrasts": contrast_table, "feature_collinearity": collinear,
          "ridge_coefficients": ridge_coefficients.to_frame("standardised_coefficient").rename_axis("feature"), "neighbour_repression": neighbours,
          "shared_spacer_pairs": spacer_pairs, "gencode_starts": gencode_starts, "same_site_pairs_opposite_strand": pairs_opposite, "feature_variation": feature_variation.rename_axis("feature"), "chromatin_summary": chromatin_summary.rename_axis("feature"),
          "dhs_summary": dhs_summary, "dhs_gene_contrasts": dhs_gene_contrasts, "pair_z": pair_z.set_index(["gene", "guide_a", "guide_b"]),
          "floor_sensitivity": floor_table}
tables["verdict_counts"] = summary.verdict.value_counts().rename_axis("verdict").to_frame("genes")
tables["tss_status_counts"] = tss_info.status.value_counts().rename_axis("status").to_frame("genes")
for name, table in tables.items():
    table.to_csv(out / f"{name}.csv", index=table.index.name is not None or table.index.nlevels > 1)
pd.DataFrame([{"logo_r2_A": logo["r2"], "logo_p": logo["p"], "logo_null_median": logo["null_median"], "logo_null_q95": logo["null_q95"],
               "logo_df": ridge_df, "logo_r2_detection": logo_detection, "logo_r2_all16": logo_all, "between_rho": rho_between.statistic,
               "between_genes": len(usable_between), "bridge_within_rho": bridge["mean_rho"], "bridge_p": bridge["p"],
               "bridge_overall_rho": overall.statistic, "spread_vs_E": rho_e.statistic, "spread_vs_E_adj": rho_e_adj.statistic,
               **{f"pair_{k}": v for k, v in pair_result.items()}, **{f"site_{k}": v for k, v in site_share.items()},
               "kd_vs_detection_rho": float(np.mean(by_detection)), "kd_vs_raw_rho": float(np.mean(by_raw)), "set_A_size": len(SET_A),
               "set_A_scale_sd": scale, "distinct_sites": int(distinct_sites.sum()), "holm_first": holm_first, "kd_reproduction_max_diff": float(difference),
               "guides_at_floor": int(guides.floored.sum()), "promoter_full": int((regulatory.promoter_bp == 23).sum()),
               "promoter_partial": int(((regulatory.promoter_bp > 0) & (regulatory.promoter_bp < 23)).sum()), "promoter_none": int((regulatory.promoter_bp == 0).sum()),
               "sign_test_pairs": len(pairs_used), "sign_test_agree_needed": crit, **{f"sign_power_{int(q * 100)}": v for q, v in pair_power.items()},
               **{f"share_{k}": v for k, v in share_variants.items()}, "share_set_A": set_a_share["share"], "share_set_A_pairs": set_a_share["pairs"],
               "share_set_A_genes": set_a_share["genes"], "coverage_ge_075": int((usable_between.mean_coverage >= 0.75).sum()),
               "bridge_null_abs_q95": bridge["null_abs_q95"], "disjoint_pairs": disjoint_pairs, "pairs_sharing_a_guide": pairs_sharing_a_guide,
               "separated_overlapping_pairs": int((pair_z.separated & pair_z.intervals_overlap).sum()),
               "separated_overlapping_genes": int(pair_z.loc[pair_z.separated & pair_z.intervals_overlap, "gene"].nunique()),
               "dnase_peak_upstream_genes": int((contrast_table.dnase_peak_offset < 0).sum()),
               "dnase_peak_beyond_window_genes": int((contrast_table.dnase_peak_offset < gc.DESIGN_WINDOW[0]).sum()),
               "dnase_peak_offset_median": float(contrast_table.dnase_peak_offset.median()),
               "guide_dnase_share_min_median": float(contrast_table.guide_share_of_dnase_peak_min.median()),
               "guide_dnase_share_max_median": float(contrast_table.guide_share_of_dnase_peak_max.median())}]).to_csv(out / "integrated_and_bridge.csv", index=False)
for name, figure in [("where", fig_where), ("knockdown", fig_kd), ("association", fig_assoc), ("between", fig_between)]:
    figure.savefig(out / f"{name}.png", dpi=150)
for gene, figure in gene_figures.items():
    figure.savefig(out / f"gene_map_{gene}.png", dpi=150)
print("Results:", out.relative_to(ROOT))
