# %% [setup]
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image as PILImage
from IPython.display import display, Markdown, Image

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config/cohort.yml").exists())
RUNS = ROOT / "results/runs"
NB016 = RUNS / "20260929T215332Z_notebook01_6"       # the locus maps, reused unchanged
PANELS = RUNS / "20261029T190142Z_ct_panels"          # 01.6b's panels for every gene, depth-residualised, all cells
FEATURES = RUNS / "20261029T200642Z_ct_features"      # CTCF support, cohesin, motifs, neighbours
MAPS = RUNS / "20261029T214406Z_ct_maps"              # the CTCF tracks under each 01.6 map
RUN_B = RUNS / "20261029T222601Z_ct_b"   # the corrected run (Amendment 6)
RUN_EA = RUNS / "20261029T205038Z_ct_e"
RUN_EB = RUNS / "20261029T205654Z_ct_eb"
RUN_EC = RUNS / "20261029T211736Z_ct_ec"
RUN_D = RUNS / "20261029T205926Z_ct_d"
RUN_DA = RUNS / "20261029T211204Z_ct_d_audit"
RUN_F = RUNS / "20261029T205243Z_ct_f"
LABELS = ["g1", "g2", "g3", "g4"]
EXPERIMENTS = ["AKO", "BPJ", "EGM", "DWE", "DMA"]
MAP_RANGE = (-500, 700)        # the x range of the 01.6 map, bp from the design TSS
Q = 0.05

# One meaning, one colour, in every figure.
GUIDE_COLORS = {"g1": "tab:blue", "g2": "tab:red", "g3": "tab:green", "g4": "tab:purple"}   # as in 01.6
EXPERIMENT_COLORS = {"AKO": "#4c72b0", "BPJ": "#dd8452", "EGM": "#55a868", "DWE": "#c44e52", "DMA": "#8172b3"}
GUIDE_KIND = "#2b5c8a"      # a guide
PLACEBO_KIND = "#b0b0b0"    # a placebo group of control cells, same size and depth as the guide
SUPPORT1 = "#c6dbef"        # bases covered by a peak of at least one experiment
SUPPORT2 = "#2b5c8a"        # bases covered by peaks of at least two experiments (the primary definition)
INK = "#111111"

plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 3)
pd.set_option("display.width", 200)


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def rank_rho(x, y):
    """Spearman of two columns, or NaN when either is constant (no ranking exists)."""
    return stats.spearmanr(x, y).statistic if pd.Series(x).nunique() > 1 and pd.Series(y).nunique() > 1 else np.nan


read_files = {}


def checked(path):
    """Every file is read only after its sha256 sibling matches, so every number below comes from a manifested run."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.with_name(path.name + ".sha256").read_text().split()[0] == digest, path
    read_files[str(path.relative_to(ROOT))] = digest
    return path


def csv(run, name, **kwargs):
    return pd.read_csv(checked(run / name), **kwargs)


def shown(path, width=990):
    """A run's figure for display: quantised to 128 colours so the notebook stays small; the file itself is unchanged."""
    picture = PILImage.open(checked(path)).convert("RGB").quantize(
        colors=128, method=PILImage.Quantize.MEDIANCUT, dither=PILImage.Dither.NONE)
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", optimize=True)
    return Image(data=buffer.getvalue(), width=width)

# %% [load]
guides = csv(NB016, "guide_features.csv").loc[:, lambda d: ~d.columns.duplicated()]
heterogeneity = csv(NB016, "heterogeneity.csv")
features = csv(FEATURES, "guide_ctcf_features.csv")
gene_features = csv(FEATURES, "gene_ctcf_features.csv").set_index("gene")
neighbours = csv(FEATURES, "neighbour_ctcf.csv")
regions1 = csv(FEATURES, "consensus_ctcf_regions.csv.gz")
regions2 = csv(FEATURES, "consensus_ctcf_regions_ge2.csv.gz")
feature_summary = json.loads(checked(FEATURES / "summary.json").read_text())
map_summary = csv(MAPS, "map_summary.csv").set_index("gene")
gate = csv(PANELS, "gate_against_01_6b.csv")
panels_readme = json.loads(checked(PANELS / "readme.json").read_text())
tested = set(csv(PANELS, "gene_covariates.csv.gz").gene)
b_guides = csv(RUN_B, "b_guide_level.csv")
b_signal = csv(RUN_B, "b1_signal.csv")
b_family = csv(RUN_B, "b_family.csv")
b_power = csv(RUN_B, "b_power.csv")
b_offset = csv(RUN_B, "b1_offset_adjusted.csv")
b_experiment = csv(RUN_B, "b1_per_experiment_post_hoc.csv")
b_agreement = csv(RUN_B, "b_experiment_agreement.csv")
b_result = json.loads(checked(RUN_B / "b_result.json").read_text())
ea = csv(RUN_EA, "ea_ctcf_mrna.csv")
ea_placebo = csv(RUN_EA, "ea_placebo.csv")
ea_power = csv(RUN_EA, "ea_power_thinning.csv")
ea_result = json.loads(checked(RUN_EA / "e_result.json").read_text())
eb = csv(RUN_EB, "eb_regulon.csv")
eb_summary = csv(RUN_EB, "eb_summary.csv")
ec = csv(RUN_EC, "ec_similarity.csv")
ec_result = json.loads(checked(RUN_EC / "ec_result.json").read_text())
eb_result = json.loads(checked(RUN_EB / "eb_result.json").read_text())
d_caliper = csv(RUN_D, "d_caliper_diagnostic.csv")
d_audit = csv(RUN_DA, "d_audit.csv")
d_audit_summary = csv(RUN_DA, "d_audit_summary.csv")
f_pairs = csv(RUN_F, "f_pairs.csv.gz")
f_rates = csv(RUN_F, "f_rates.csv")

P_FLOOR_EC = 1 / (ec_result["matched_references"] + 1)
GENES = sorted(guides.gene.unique())
SET_A = sorted(heterogeneity.loc[heterogeneity.heterogeneous, "gene"])
assert len(GENES) == 16 and len(guides) == 64 and len(features) == 64 and len(b_guides) == 64
guide_table = (guides[["gene", "guide", "guide_id", "offset", "cells", "kd"]]
               .merge(features.drop(columns=["gene", "guide", "offset", "kd"]), on="guide_id")
               .merge(b_guides[["guide_id", "kd_depth_matched"]], on="guide_id"))
print(f"{len(read_files)} files read, each checked against its sha256 sibling; 16 genes, 64 guides; "
      f"set A (01.6's heterogeneous genes): {', '.join(SET_A)}.")

# %% [support_table]
support = pd.DataFrame({
    "regions": [feature_summary[f"regions_support_ge{k}"] for k in (1, 2, 3)],
    "Mb": [feature_summary[f"bases_support_ge{k}"] / 1e6 for k in (1, 2, 3)]},
    index=["covered by >= 1 experiment", "covered by >= 2 experiments (primary)", "covered by >= 3 experiments"])
display(support)
display(Markdown(
    f"Median length of a region at support ≥ 2: {feature_summary['median_region_bp_ge2']:.0f} bp; share with a cohesin "
    f"peak: {feature_summary['cohesin_share_support_ge2']:.1%}. CTCF motif hits at p ≤ 1e-4 in the scanned regions: "
    f"{feature_summary['motif_hits']}; after BH separately over "
    f"{feature_summary['motif_tested_positions']['jaspar2026_vertebrates']:,} JASPAR and "
    f"{feature_summary['motif_tested_positions']['hocomoco14_core']:,} HOCOMOCO tested positions none remains "
    f"(smallest collection-specific q {feature_summary['motif_min_q']:.2f}). Promoters with a support ≥ 2 region "
    f"within ±1 kb: "
    f"{feature_summary['ctcf_bound_ge2_share']:.1%} of the {feature_summary['promoters']:,} promoters."))

# %% [controls]
control_rows = []
targets_identical = int(((gate.hits == gate.hits_01_6b) & (gate.down == gate.down_01_6b)
                         & (gate.hits_all == gate.hits_all_01_6b)).sum())
control_rows.append((f"01.6b's {len(gate)} panels rebuilt on {panels_readme['genes_tested']:,} genes",
                     "hits, decreases and target rows equal to 01.6b",
                     f"{targets_identical} panels of {len(gate)} identical; largest target z difference "
                     f"{gate.target_z_diff.abs().max():.1e}"))
ctrl = gate.loc[gate.panel == "controls"]
control_rows.append(("controls against controls, 16 panels", "genes at q < 0.05",
                     f"0 in {int((ctrl.hits == 0).sum())} panels, at most {int(ctrl.hits.max())}"))
placebo_ea = ea_placebo.loc[(ea_placebo.q_bh < Q) & (ea_placebo.CTCF_z < 0)]
control_rows.append(("E(a): CTCF mRNA in 64 placebo groups", "decrease at q < 0.05",
                     f"{len(placebo_ea)} groups of {len(ea_placebo)}"))
for reading, row in eb_summary.set_index("reading").iterrows():
    control_rows.append((f"E(b): CTCF regulon in 64 placebo groups, {reading}", "candidate at q < 0.05",
                         f"{int(row.placebo_candidate)} of 64"))
size = ec_result["empirical_size"]
control_rows.append(("E(c): Replogle CTCF profile in 64 placebo groups", "share called at q < 0.05 (the admission gate)",
                     f"raw {size['raw']:.3f}, axis-removed {size['axis_removed']:.3f}; limit {size['limit']}"))
for r in b_offset.itertuples():
    control_rows.append((f"B1, offset-adjusted null, set {r.set}", "size on worlds where only position acts",
                         f"{r.size_on_position_only_worlds:.3f} at nominal 0.05"))
controls = pd.DataFrame(control_rows, columns=["check", "what is counted", "result"])
display(controls)

# %% [overview]
def to_offsets(positions, tss, strand):
    """Genome positions (0-based) to offsets from the design TSS, downstream positive (the 01.6 map's axis)."""
    return (positions - (tss - 1)) if strand == "+" else ((tss - 1) - positions)


def window_experiments(gene):
    """Experiments whose called peaks cover any base inside the 01.6 map window."""
    g = gene_features.loc[gene]
    anchor = g.design_tss - 1
    start, end = ((anchor + MAP_RANGE[0], anchor + MAP_RANGE[1] + 1) if g.strand == "+"
                  else (anchor - MAP_RANGE[1], anchor - MAP_RANGE[0] + 1))
    inside = regions1.loc[(regions1.chrom == g.chrom) & (regions1.start < end) & (regions1.end > start)]
    return sorted({e for text in inside.experiments for e in text.split(";")}, key=EXPERIMENTS.index)


overview_rows = []
for gene in GENES:
    g, m = gene_features.loc[gene], map_summary.loc[gene]
    own = guide_table.loc[guide_table.gene == gene]
    strongest = max(EXPERIMENTS, key=lambda e: m[f"max_fc_{e}"])
    overview_rows.append({
        "gene": gene, "set A": gene in SET_A,
        "peaks in map window": int(m.peaks_in_map),
        "experiments calling there": ", ".join(window_experiments(gene)) or "none",
        "guides with spacer in a peak": int((own.n_experiments_over_spacer > 0).sum()),
        "strongest CTCF FC in window": f"{m[f'max_fc_{strongest}']:.1f} ({strongest}, {int(m[f'max_offset_{strongest}']):+d} bp)",
        "RAD21 max FC in window": f"{m.max_fc_RAD21:.1f} ({int(m.max_offset_RAD21):+d} bp)",
        "promoter CTCF log2FC (±1 kb)": g.ctcf_tss_log2fc_consensus_1k,
        "footprint CTCF log2FC span": own.ctcf_log2fc_consensus_fp.max() - own.ctcf_log2fc_consensus_fp.min(),
        "KD span": own.kd.max() - own.kd.min(),
        "regions within ±100 kb": int(m.consensus_regions_wide),
        "median TSS from design TSS (kb)": m.median_tss_offset_bp / 1000,
        "tested neighbours": int(m.tested_neighbours)})
overview = pd.DataFrame(overview_rows).set_index("gene")
display(overview)

# %% [where_figure]
fig_where, ax = plt.subplots(figsize=(10.5, 6.6), layout="constrained")
for row, gene in enumerate(GENES):
    g = gene_features.loc[gene]
    y = len(GENES) - 1 - row
    for table, colour, height in [(regions1, SUPPORT1, 0.62), (regions2, SUPPORT2, 0.36)]:
        own = table.loc[table.chrom == g.chrom]
        a = to_offsets(own.start.to_numpy(), g.design_tss, g.strand)
        b = to_offsets(own.end.to_numpy() - 1, g.design_tss, g.strand)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keep = (hi >= MAP_RANGE[0]) & (lo <= MAP_RANGE[1])
        for s, e in zip(lo[keep], hi[keep]):
            ax.add_patch(plt.Rectangle((max(s, MAP_RANGE[0]), y - height / 2),
                                       min(e, MAP_RANGE[1]) - max(s, MAP_RANGE[0]), height, color=colour, lw=0, zorder=2))
    for r in guide_table.loc[guide_table.gene == gene].itertuples():
        ax.plot([r.offset], [y], marker="v", ms=6, color=GUIDE_COLORS[r.guide], markeredgecolor="white",
                markeredgewidth=0.5, zorder=4)
    m = map_summary.loc[gene]
    ax.plot([m.max_offset_RAD21], [y], marker="|", ms=13, mew=1.6, color="#e6730b", zorder=3)
ax.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
ax.set_yticks(range(len(GENES)))
ax.set_yticklabels([f"{g}{' (A)' if g in SET_A else ''}" for g in GENES][::-1], fontsize=8)
ax.set(xlim=MAP_RANGE, ylim=(-0.7, len(GENES) - 0.3), xlabel="offset from the design TSS (bp, downstream +)",
       title="Where CTCF is called in the 01.6 map window of each gene, and where the guides cut")
ax.legend(handles=[Line2D([], [], color=SUPPORT1, lw=7, label="peak of >= 1 experiment"),
                   Line2D([], [], color=SUPPORT2, lw=4, label="peaks of >= 2 experiments (primary)"),
                   Line2D([], [], color="0.4", marker="v", ls="", label="cut site, g1-g4 in the 01.6 colours"),
                   Line2D([], [], color="#e6730b", marker="|", ls="", ms=8, label="RAD21 maximum in the window")],
          fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
plt.show()

# %% [experiments_figure]
order = guide_table.sort_values(["gene", "guide"])
matrix = np.log2(order[[f"ctcf_fc_{e}_fp" for e in EXPERIMENTS]].where(lambda d: d > 0).to_numpy(dtype=float))
cohesin = np.log2(order[["rad21_fc_fp", "smc3_fc_fp"]].where(lambda d: d > 0).to_numpy(dtype=float))
fig_experiments, axes = plt.subplots(1, 2, figsize=(7.4, 11.5), width_ratios=[5, 2], layout="constrained")
limit = 3.0                    # colours saturate beyond 8-fold either way
for ax, values, names, title in [(axes[0], matrix, EXPERIMENTS, "CTCF, five experiments"),
                                 (axes[1], cohesin, ["RAD21", "SMC3"], "cohesin")]:
    shown_values = np.ma.masked_invalid(values)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#dddddd")
    image = ax.imshow(shown_values, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7)
    ax.set_title(title, fontsize=9)
    for k in range(4, len(order), 4):
        ax.axhline(k - 0.5, color="white", lw=1.2)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([f"{r.gene} {r.guide}" for r in order.itertuples()], fontsize=5.5)
axes[1].set_yticks([])
fig_experiments.colorbar(image, ax=axes, shrink=0.35, extend="both", label="log2 fold change over control at the guide footprint "
                                                           "(grey: no signal)")
fig_experiments.suptitle("Each guide's footprint, read in each ChIP-seq experiment", fontsize=10)
plt.show()
agreement_a = b_result["within_gene_experiment_agreement"]["A: Q significant"]
display(Markdown(
    f"Spearman between two experiments over the 64 footprints: from "
    f"{b_result['cross_experiment_agreement']['min']:.2f} up to "
    f"{b_result['cross_experiment_agreement']['max']:.2f}. Within a gene of set A (the ranking that question B uses), "
    f"the mean agreement of a pair of experiments runs from {signed(agreement_a['low'])} as far as "
    f"{signed(agreement_a['high'])}."))

# %% [gene_page]
def gene_rows(gene):
    """The four guides of a gene: position, depth of knockdown, CTCF and cohesin at the footprint, and the E endpoints."""
    own = guide_table.loc[guide_table.gene == gene].set_index("guide").loc[LABELS]
    e_a = ea.loc[ea.target == gene].set_index("guide")
    e_b = eb.loc[(eb.target == gene) & (eb.kind == "guide") & (eb.reading == "depth-matched")].set_index("guide")
    e_c = ec.loc[(ec.target == gene) & (ec.kind == "guide")].set_index("guide")
    return pd.DataFrame({
        "offset": own.offset, "cells": own.cells, "KD (01.6, the B outcome)": own.kd,
        "KD depth-matched (sensitivity)": own.kd_depth_matched,
        "CTCF log2FC footprint": own.ctcf_log2fc_consensus_fp, "experiments over spacer": own.n_experiments_over_spacer,
        "RAD21 FC footprint": own.rad21_fc_fp, "cCRE": own.ccre_class, "E(a) CTCF z": e_a.z,
        "E(b) regulon t": e_b.ulm_t, "E(c) r axis-removed": e_c.r_axis, "E(c) p": e_c.p_axis})


def gene_text(gene):
    """The checklist and a short reading, both computed from the tables above."""
    m, g, table = map_summary.loc[gene], gene_features.loc[gene], gene_rows(gene)
    callers = window_experiments(gene)
    maxima = sorted(EXPERIMENTS, key=lambda e: -m[f"max_fc_{e}"])
    rho = rank_rho(table["CTCF log2FC footprint"], table["KD (01.6, the B outcome)"])
    pairs = f_pairs.loc[(f_pairs.target == gene) & (f_pairs.site_class.astype(str) != "4")]
    lowered = list(ea.loc[(ea.target == gene) & ea.candidate, "guide"])
    at_floor = table.index[np.isclose(table["E(c) p"], P_FLOOR_EC)]
    near = neighbours.loc[(neighbours.target == gene) & neighbours.neighbour.isin(tested)]
    checklist = [
        f"- **A called CTCF peak in the 01.6 window:** " + (f"yes, by {', '.join(callers)}" if callers else "none called"),
        f"- **Guides whose spacer lies in a peak:** {int((table['experiments over spacer'] > 0).sum())} of 4",
        f"- **Strongest CTCF signal in the window:** {m[f'max_fc_{maxima[0]}']:.1f}-fold ({maxima[0]} at "
        f"{signed(m[f'max_offset_{maxima[0]}'], 0)} bp); RAD21 {m.max_fc_RAD21:.1f}-fold at "
        f"{signed(m.max_offset_RAD21, 0)} bp",
        f"- **CTCF at the footprint ranked with KD (descriptive):** "
        + (f"ρ = {signed(rho)}" if np.isfinite(rho) else "no ranking (the footprint values are tied)")
        + f"; footprint span {table['CTCF log2FC footprint'].max() - table['CTCF log2FC footprint'].min():.2f}, "
          f"KD span {table['KD (01.6, the B outcome)'].max() - table['KD (01.6, the B outcome)'].min():.2f}",
        f"- **Median TSS (the neighbour rule) from the design TSS:** {signed(m.median_tss_offset_bp / 1000 + 0.0, 1)} kb; "
        f"tested neighbours {len(near)}, with CTCF between {int((near.ctcf_between > 0).sum())}",
        f"- **CTCF mRNA lowered, E(a):** " + (", ".join(lowered) if len(lowered) else "in none of them")
        + f" (z from {signed(table['E(a) CTCF z'].min())} upward to {signed(table['E(a) CTCF z'].max())})",
        f"- **Replogle CTCF profile, E(c), at the p floor:** " + (", ".join(at_floor) if len(at_floor) else "none at the floor"),
        f"- **Predicted off-target promoters with ≤ 3 mismatches, F:** {len(pairs)} pairs, decreased {int(pairs.decreased.sum())}"]
    reading = (f"**Reading.** Peaks called in the window: {int(m.peaks_in_map)}; the largest fold change per experiment is "
               + ", ".join(f"{e} {m[f'max_fc_{e}']:.1f} peaking at {signed(m[f'max_offset_{e}'], 0)}" for e in maxima)
               + f" bp. Promoter CTCF (±1 kb, consensus log2FC) {signed(g.ctcf_tss_log2fc_consensus_1k)}; "
               f"{int(m.consensus_regions_wide)} support ≥ 2 regions lie within ±100 kb.")
    return "\n".join(checklist) + "\n\n" + reading


def show_gene(gene):
    display(shown(NB016 / f"gene_map_{gene}.png"))
    display(shown(MAPS / f"ctcf_tracks_{gene}.png"))
    display(shown(MAPS / f"ctcf_wide_{gene}.png"))
    display(gene_rows(gene).round(3))
    display(Markdown(gene_text(gene)))

# %% [b_figure]
fig_b, axes = plt.subplots(4, 4, figsize=(10.5, 9.5), layout="constrained")
for ax, gene in zip(axes.ravel(), GENES):
    own = guide_table.loc[guide_table.gene == gene].sort_values("guide")
    for r in own.itertuples():
        ax.scatter(r.ctcf_log2fc_consensus_fp, r.kd, s=34, color=GUIDE_COLORS[r.guide], zorder=3)
    rho = rank_rho(own.ctcf_log2fc_consensus_fp, own.kd)
    ax.set_title(f"{gene}{' (A)' if gene in SET_A else ''}  ρ {signed(rho) if np.isfinite(rho) else 'n/a'}", fontsize=8)
    ax.tick_params(labelsize=6)
    span = own.ctcf_log2fc_consensus_fp.max() - own.ctcf_log2fc_consensus_fp.min()
    centre = own.ctcf_log2fc_consensus_fp.mean()
    ax.set_xlim(centre - max(span, 0.4) * 0.8, centre + max(span, 0.4) * 0.8)
fig_b.supxlabel("CTCF at the guide footprint (consensus log2 fold change over the five experiments)")
fig_b.supylabel("knockdown of the target (01.6 KD, log2)")
fig_b.legend(handles=[Line2D([], [], color=c, marker="o", ls="", label=g) for g, c in GUIDE_COLORS.items()],
             loc="outside right upper", fontsize=7, frameon=False)
fig_b.suptitle("Question B: within each gene, the four guides' CTCF signal against their knockdown, B's own "
               "outcome (x ranges differ; a narrow range is a small span)", fontsize=9)
plt.show()

# %% [b_table]
b_view = b_signal.loc[b_signal.outcome == "kd", ["set", "genes", "mean_rho", "p", "same_sign"]].copy()
b_view["Holm (family of two)"] = b_view.set.map({"A: Q significant": b_family.p_holm.iloc[0]})
display(b_view.set_index("set"))
# The position adjustment is withdrawn (decision 300, Amendment 6): shown only as a diagnostic, with its gene count.
b_adjusted = b_offset[["set", "genes_used", "genes_degenerate", "degenerate", "comparable_to_primary", "mean_rho", "p"]]
display(b_adjusted.set_index("set"))
display(b_experiment[["experiment", "mean_rho", "p", "q_bh_over_five", "genes"]].set_index("experiment"))
display(b_power.set_index(["set", "planted_rho"]))
b2 = b_result["b2"]
display(Markdown(
    f"B2 (promoter CTCF against the gene's mean knockdown, partial on expression, 16 genes): partial ρ "
    f"{signed(b2['partial_spearman'])}, p {b2['p']:.3f}, bootstrap interval running from {signed(b2['bootstrap_ci'][0])} "
    f"to {signed(b2['bootstrap_ci'][1])}."))

# %% [c_figure]
fig_c, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharey=True)
pairs_c = neighbours.assign(tested=neighbours.neighbour.isin(tested))
for ax, x, y, title in [(axes[0], "distance_kb", "ctcf_between", "from the median TSS (01.6b's rule)"),
                        (axes[1], "distance_from_design_tss_kb", "ctcf_between_design_tss", "from the design TSS")]:
    for flag, colour, label in [(False, PLACEBO_KIND, "not in the tested universe"), (True, GUIDE_KIND, "tested neighbour")]:
        sub = pairs_c.loc[pairs_c.tested == flag]
        ax.scatter(sub[x], sub[y] + np.where(flag, 0.12, -0.12), s=14, color=colour, label=label, alpha=0.85)
    rho = stats.spearmanr(pairs_c[x], pairs_c[y]).statistic
    ax.set(xlabel="distance to the neighbour's TSS (kb)", title=f"{title}: Spearman {signed(rho)}")
axes[0].set_ylabel("CTCF regions (support >= 2) between")
axes[0].legend(fontsize=7, frameon=False)
fig_c.suptitle("Question C: how many CTCF regions lie between a target and a neighbour is mostly a matter of distance",
               fontsize=9)
plt.show()
c_table = pd.DataFrame({
    "pairs": [len(pairs_c), int(pairs_c.tested.sum())],
    "with CTCF between (median TSS)": [int((pairs_c.ctcf_between > 0).sum()), int((pairs_c.loc[pairs_c.tested].ctcf_between > 0).sum())],
    "with CTCF between (design TSS)": [int((pairs_c.ctcf_between_design_tss > 0).sum()),
                                       int((pairs_c.loc[pairs_c.tested].ctcf_between_design_tss > 0).sum())],
    "counts differ between the two rules": [int((pairs_c.ctcf_between != pairs_c.ctcf_between_design_tss).sum()),
                                            int((pairs_c.loc[pairs_c.tested].ctcf_between
                                                 != pairs_c.loc[pairs_c.tested].ctcf_between_design_tss).sum())]},
    index=["all neighbours within 100 kb", "neighbours in the tested universe"])
display(c_table)

# %% [d_figure]
fig_d, axes = plt.subplots(1, 2, figsize=(12, 4.0), layout="constrained", sharey=True)
for ax, kind in zip(axes, ["D1", "D2"]):
    units = d_audit.loc[d_audit.kind == kind]
    for caliper, sub in units.groupby("caliper"):
        ax.scatter(sub.retention, sub.worst_balance.abs(), s=12, alpha=0.6,
                   color=plt.cm.viridis((np.log2(caliper) + 2) / 3), label=f"{caliper:g} SD")
    summary_d = d_audit_summary.loc[d_audit_summary.kind == kind]
    ax.plot(summary_d.min_retention, summary_d.worst_balance, color=INK, lw=0.9, marker="o", ms=3,
            label="per width: min retention,\nmax imbalance (across units)")
    ax.axvline(0.80, color="#d62728", lw=0.8, ls="--")
    ax.axhline(0.10, color="#d62728", lw=0.8, ls="--")
    ax.fill_between([0.80, 1.02], 0, 0.10, color="#d62728", alpha=0.08)
    ax.set(xlim=(-0.02, 1.02), title=f"{kind}: {units.unit.nunique()} units; admissible corner shaded")
axes[0].set_ylabel("worst |standardised mean difference|")
fig_d.supxlabel("retention: share of responding genes with a matched control", fontsize=9)
handles, labels = axes[1].get_legend_handles_labels()
fig_d.legend(handles, labels, fontsize=6.5, frameon=False, title="caliper", title_fontsize=7,
             loc="outside right center")
fig_d.suptitle("Question D: the masked design audit (no CTCF value read) — no caliper passes both gates in every unit",
               fontsize=9)
plt.show()

# %% [e_figure]
fig_e, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
jitter = np.random.default_rng(20260908).uniform(-0.18, 0.18, 64)
for ax, guide_values, placebo_values, label in [
        (axes[0], ea.z.to_numpy(), ea_placebo.CTCF_z.to_numpy(), "E(a): CTCF mRNA, rank-sum z"),
        (axes[1], eb.loc[(eb.reading == "depth-matched") & (eb.kind == "guide")].ulm_t.to_numpy(),
         eb.loc[(eb.reading == "depth-matched") & (eb.kind == "placebo")].ulm_t.to_numpy(), "E(b): CTCF regulon, ULM t"),
        (axes[2], ec.loc[ec.kind == "guide"].r_axis.to_numpy(), ec.loc[ec.kind == "placebo"].r_axis.to_numpy(),
         "E(c): Replogle CTCF profile, r after the common axis")]:
    ax.scatter(np.zeros(64) + jitter, guide_values, s=12, color=GUIDE_KIND, label="64 guides")
    ax.scatter(np.ones(64) + jitter, placebo_values, s=12, color=PLACEBO_KIND, label="64 placebo groups")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["guides", "placebos"])
    ax.set_title(label, fontsize=8.5)
axes[0].legend(fontsize=7, frameon=False)
fig_e.suptitle("Question E: no guide meets its endpoint's candidate rule on any of the three CTCF-loss readings "
               "(direction of interest: down for E(a) and E(b), up for E(c))", fontsize=9)
plt.show()
display(ea_power.set_index("kept_fraction"))

# %% [f_table]
display(f_rates.set_index(["site_class", "stratum"]))
by_class = f_pairs.assign(site_class=f_pairs.site_class.astype(str)).groupby("site_class").decreased.agg(["sum", "size"])
display(Markdown("All pairs by mismatch class, decreased: " + "; ".join(
    f"{k} mismatches {int(r['sum'])} pairs of {int(r['size'])} ({r['sum'] / r['size']:.1%})"
    for k, r in by_class.iterrows()) + "."))

# %% [depth]
depth = panels_readme["depth_control"]
variant = b_result["depth_variant"]
display(Markdown(
    f"Controls split by depth: the shallowest {depth['shallow_cells']:,} against the deepest {depth['deep_cells']:,} "
    f"evaluation controls differ at q < 0.05 in {depth['genes_at_q005']:,} genes of {panels_readme['genes_tested']:,}. "
    f"The depth-matched knockdown, question B's sensitivity, agrees with the 01.6 KD at Spearman {variant['spearman_with_01_6_kd']:.4f} "
    f"(largest difference {variant['largest_abs_difference_log2']:.2f} log2)."))

# %% [summary]
power_a = b_power.loc[b_power.set == "A: Q significant"].set_index("planted_rho").power_at_family_0p025
detected_ea = ea_power.set_index("kept_fraction").detected
spacer_genes = sorted(guide_table.loc[guide_table.n_experiments_over_spacer > 0, "gene"].unique())
summary_rows = [
    ("A", "where CTCF is", f"called in the 01.6 window for {int((overview['peaks in map window'] > 0).sum())} of 16 genes; "
                           f"over a guide spacer in {', '.join(spacer_genes)}", "annotation, no test"),
    ("B1-motif", "motif under the guide", "no motif instance survives the tested-position FDR", "untestable"),
    ("B1-signal", "CTCF at the footprint vs KD, set A",
     f"mean ρ {signed(b_signal.loc[(b_signal.outcome == 'kd') & (b_signal.set == 'A: Q significant')].mean_rho.iloc[0])}, "
     f"Holm p {b_family.p_holm.iloc[0]:.3f}; position-adjusted sensitivity withdrawn, full primary gene set unavailable",
     "power at the family threshold " + " / ".join(f"{v:.2f}" for v in power_a)
     + " at generator settings r " + " / ".join(f"{r:g}" for r in power_a.index)
     + ", conditional on the fixed measured CTCF feature"),
    ("B2", "promoter CTCF vs mean KD", f"partial ρ {signed(b2['partial_spearman'])}, p {b2['p']:.3f}",
     f"16 genes; bootstrap interval {signed(b2['bootstrap_ci'][0])} to {signed(b2['bootstrap_ci'][1])}; "
     "power not simulated"),
    ("C1", "repression across CTCF", "no admissible test: the specified design lacked adequate exposure-distance "
     "overlap", "design"),
    ("D", "responders at CTCF promoters", "no caliper passes retention and balance together in every eligible unit",
     "design"),
    ("E(a)", "CTCF mRNA lowered", f"{ea_result['candidates']} of 64 guides, {ea_result['placebo_candidates']} of 64 placebos",
     f"a simulated loss of 50 % found in {detected_ea.loc[0.5]} of 40, of 30 % in {detected_ea.loc[0.7]} of 40"),
    ("E(b)", "CTCF regulon", f"0 of 64 in both readings; smallest q {eb_summary.smallest_q.min():.3f}",
     f"{eb_result['activating']} targets of {eb_result['regulon_targets_measured']} activating; power not quantified"),
    ("E(c)", "Replogle CTCF profile", f"descriptive comparison; {ec_result['guides_at_q05']['axis_removed']} of 64 "
     "guides at the operational q threshold; CTCF-specific calibration unavailable",
     f"p floor 1/{ec_result['matched_references'] + 1}: one guide alone can never be called"),
    ("F", "CTCF at off-target promoters", "CTCF-bound promoters higher in all three mismatch classes; site overlap "
     "0/4 at 0-2 mismatches with a degenerate [0, 0] interval", "descriptive; no test"),
    ("G", "replication", "nothing to replicate", "—")]
summary = pd.DataFrame(summary_rows, columns=["endpoint", "question", "result", "power or limit"]).set_index("endpoint")
display(summary)

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_ct_nb01_11")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
support.to_csv(out / "ctcf_support_levels.csv")
controls.to_csv(out / "control_checks.csv", index=False)
overview.to_csv(out / "gene_overview.csv")
pd.concat({gene: gene_rows(gene) for gene in GENES}, names=["gene", "guide"]).to_csv(out / "guide_pages.csv")
b_view.to_csv(out / "b_endpoints.csv", index=False)
c_table.to_csv(out / "c_between_rules.csv")
summary.to_csv(out / "endpoint_summary.csv")
for name, figure in [("where_ctcf_is", fig_where), ("footprint_by_experiment", fig_experiments), ("b_within_gene", fig_b),
                     ("c_between_vs_distance", fig_c), ("d_design_audit", fig_d), ("e_ctcf_loss", fig_e)]:
    figure.savefig(out / f"{name}.png", dpi=150)
parameters = {"q": Q, "map_range": list(MAP_RANGE), "set_a": SET_A, "files_read": read_files,
              "kernel_python": sys.executable,
              "kernel_versions": {name: importlib.metadata.version(name)
                                  for name in ["numpy", "pandas", "scipy", "matplotlib", "pillow"]}}
(out / "parameters.json").write_text(json.dumps(parameters, indent=2, ensure_ascii=False) + "\n")
print("Results:", out.relative_to(ROOT), f"({len(list(out.iterdir()))} files)")
