"""Static, source-backed figures for the exploratory TF context notebook."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

COLORS = {"JASPAR": "#356b91", "HOCOMOCO": "#ad7032", "raw": "#356b91",
          "depth_adjusted": "#ad7032", "neutral": "#7a7a7a"}


def coverage_figure(counts):
    fig, axs = plt.subplots(1, 2, figsize=(11, 8), constrained_layout=True)
    top = counts.loc[counts.tier == "screen"]
    vmax = max(1, top.n_motif_instances.max())
    for ax, db in zip(axs, ["JASPAR", "HOCOMOCO"]):
        sub = top.loc[top.database == db]
        values = sub.pivot(index="gene", columns="guide", values="n_motif_instances").sort_index()
        chip = sub.pivot(index="gene", columns="guide", values="n_chip_supported_instances").reindex(values.index)
        im = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        ax.set(xticks=range(4), xticklabels=values.columns, yticks=range(len(values)),
               yticklabels=values.index, title=db, xlabel="Guide within target")
        for i in range(len(values)):
            for j in range(4):
                val = values.iloc[i, j]
                ax.text(j, i, f"{val} / {chip.iloc[i,j]}", ha="center", va="center",
                        fontsize=9, color="white" if val > .6*vmax else "#202020")
    fig.colorbar(im, ax=axs, label="Candidate motif instances (models, not independent TFs)", shrink=.75)
    fig.suptitle("64 guides: motif candidates / candidates with a K562 peak for at least one listed TF\n"
                 "p ≤ 10⁻⁴ screen; spacer + PAM overlap; for a composite model one component suffices\n"
                 "ChIP evidence from reference cultures", fontsize=12)
    return fig


def pair_figure(pairs, raw_column, adjusted_column):
    """Show all pairs while keeping the already selected reliable examples visible."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    sub = pairs.loc[(pairs.database == "HOCOMOCO") & (pairs.tier == "screen")]
    focus = sub.gene.isin(["CTBP1", "PDHA1"])
    for mask, color, label, zorder in [(~focus, "#b3b3b3", "Other 14 targets", 1),
                                       (focus, "#356b91", "CTBP1 / PDHA1 (post hoc)", 2)]:
        s = sub.loc[mask]
        axs[0].scatter(s.cut_distance_bp, s.instance_jaccard_distance, c=color, s=30, label=label, zorder=zorder)
        for ax, col in zip(axs[1:], [raw_column, adjusted_column]):
            ax.scatter(s.instance_jaccard_distance, s[col], c=color, s=30, label=label, zorder=zorder)
    axs[0].set(xlabel="Guide positional separation (bp)", ylabel="Motif-instance Jaccard distance",
               title="Spatial separation changes overlap sets")
    axs[1].set(xlabel="Motif-instance Jaccard distance", ylabel="Hallmark50 cosine distance (full means)",
               title="Original representation")
    axs[2].set(xlabel="Motif-instance Jaccard distance", ylabel="Hallmark50 cosine distance (full means)",
               title="Control-fitted UMI sensitivity")
    for ax in axs[1:]:
        ax.set_ylim(-.04, 2.04)
    for ax in axs:
        ax.grid(alpha=.15)
    axs[0].legend(fontsize=8, loc="best")
    fig.suptitle("HOCOMOCO: six dependent pairs per target; no causal fit\n"
                 "Empty motif unions omitted; weak response directions can be noise-dominated", fontsize=11)
    return fig


def locus_figure(gene, guides, overlaps, candidates):
    """A readable locus map of sequence candidates, not a ChIP-resolution footprint."""
    gs = guides.loc[guides.gene == gene].sort_values("guide")
    tss = int(gs.crispick_tss.iloc[0])
    sub = candidates.loc[candidates.gene == gene].copy() if len(candidates) else candidates
    if len(sub):
        sub["abs_delta"] = sub.overlap_fraction_delta.abs()
        sub = sub.sort_values(["chip_supported", "abs_delta", "p_value"], ascending=[False, False, True])
        sub = sub.drop_duplicates(["database", "motif_id", "start", "end", "strand"]).head(10)
        subtitle = "Changing overlap, ranked by ChIP support and overlap difference; at most 10 shown"
    else:
        sub = overlaps.loc[overlaps.gene == gene].sort_values(["chip_supported", "p_value"], ascending=[False, True])
        sub = sub.drop_duplicates(["database", "motif_id", "start", "end", "strand"]).head(10)
        subtitle = "No changing candidate overlap; strongest shared candidates shown"
    fig, ax = plt.subplots(figsize=(11, max(4.8, 2.8+.3*len(sub))), constrained_layout=True)
    labels = []
    for i, r in enumerate(gs.itertuples()):
        start, end = min(r.spacer_start, r.pam_start), max(r.spacer_end, r.pam_end)
        ax.add_patch(Rectangle((start-tss-.5, i-.24), end-start+1, .48,
                               facecolor="#4d4d4d", edgecolor="black", lw=.7))
        ax.add_patch(Rectangle((r.pam_start-tss-.5, i-.24), r.pam_end-r.pam_start+1, .48,
                               facecolor="#e8c66a", edgecolor="black", lw=.5))
        labels.append(f"{r.guide}  strand {r.strand}")
    for i, r in enumerate(sub.itertuples(), start=5):
        color = COLORS[r.database]
        ax.add_patch(Rectangle((r.start-tss-.5, i-.24), r.end-r.start+1, .48,
                               facecolor=color if r.chip_supported else "white", edgecolor=color, lw=1.4))
        labels.append((r.database[:3] + " · " + str(r.tf_symbols) + f" ({r.strand})" + (" *" if r.chip_supported else ""))[:62])
    positions = [0, 1, 2, 3] + list(range(5, 5+len(sub)))
    bounds = [*gs.spacer_start, *gs.spacer_end, *gs.pam_start, *gs.pam_end]
    if len(sub):
        bounds += [*sub.start, *sub.end]
    ax.set_xlim(min(bounds)-tss-12, max(bounds)-tss+12)
    ax.set_ylim(5+len(sub), -1)
    ax.set_yticks(positions, labels)
    ax.set_xlabel(f"hg38 {gs.chrom.iloc[0]}: genomic offset from design TSS {tss:,} (bp; coordinates increase →)")
    ax.set_title(f"{gene}: guides and candidate TF motifs\n{subtitle}", fontsize=11)
    ax.grid(axis="x", alpha=.18)
    ax.text(0, -.19, "Yellow = PAM. Filled motif / * = exact K562 ChIP peak of at least one listed TF intersects motif\n"
            "(for a composite model one component suffices; see chip_matching_tfs in the table).\n"
            "Empty motif = no such positive evidence in downloaded files; not proof of absent binding.",
            transform=ax.transAxes, fontsize=8, va="top")
    return fig


def programme_figure(table, gene, programme_col, effect_col, se_col, variant_col="variant"):
    """Top programs chosen by absolute ORIGINAL contrast, same order for sensitivity."""
    sub = table.loc[table.gene == gene].copy()
    variants = list(sub[variant_col].unique())
    raw = "original" if "original" in variants else ("raw" if "raw" in variants else variants[0])
    base = sub.loc[sub[variant_col] == raw].copy()
    base["size"] = base[effect_col].abs()
    names = base.nlargest(8, "size")[programme_col].tolist()
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    for k, variant in enumerate(variants):
        vals = sub.loc[sub[variant_col] == variant].set_index(programme_col).reindex(names)
        ypos = np.arange(len(names)) + (k-(len(variants)-1)/2)*.22
        ax.errorbar(vals[effect_col], ypos, xerr=1.96*vals[se_col], fmt="o" if k == 0 else "s",
                    color=["#356b91", "#ad7032"][k%2], label=variant, ms=4, lw=1, capsize=2)
    ax.axvline(0, color="#555555", lw=.8)
    ax.set_yticks(range(len(names)), [p.removeprefix("HALLMARK_").replace("_", " ") for p in names])
    ax.invert_yaxis()
    contrast = {"CTBP1": "g4 − mean(g1, g2, g3)", "PDHA1": "g3 − g4",
                "COTL1": "g2 − mean(g1, g3, g4)"}.get(gene, "Focal − comparator")
    ax.set(xlabel=f"{contrast} (calibration-control SD of original program)",
           title=f"{gene}: eight largest original program contrasts\n±1.96 cell-sampling SE; one capture, fixed calibration model")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=.15)
    return fig
