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
from matplotlib.lines import Line2D
from IPython.display import display, Markdown

from ogfg import guide_sequence as gq
from ogfg.sequence_scan import read_2bit, gencode_tss, PromoterWindows, mark_mismatches

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "config/cohort.yml").exists())
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
RAW = ROOT / "data/raw"
NB015 = ROOT / "results/runs/20260927T202534Z_notebook01_5"
NB016 = ROOT / "results/runs/20260929T215332Z_notebook01_6"
NB016B = ROOT / "results/runs/20261021T161329Z_notebook01_6b"
SEED = 20260908
LABELS = ["g1", "g2", "g3", "g4"]
CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
SEED_LENGTH = 12       # PAM-proximal bases of the spacer; a mismatch here usually prevents binding
HALF_WIDTH = 500       # promoter window around a TSS, the same as in notebook 01.5
MAX_MISMATCHES = 3     # near-match search in promoters, the same as in notebook 01.5
MIN_DETECTION = 0.05   # a gene was testable in notebook 01.6b if detected in this share of calibration controls
SHUFFLES = 20          # shuffled copies of each spacer: the null that keeps base composition
Q = 0.05               # the threshold at which notebook 01.6b called a gene moved

GUIDE_COLORS = {"g1": "tab:blue", "g2": "tab:red", "g3": "tab:green", "g4": "tab:purple"}
NS_COLOR = "#cfcfcf"        # a guide with nothing remarkable in this view
MARK_COLOR = "#e6730b"      # a guide the text follows
SITE_COLOR = "#d62728"      # a site, or a gene moved at a site
NULL_COLOR = "#7b3294"      # the shuffled-spacer null
INK = "#111111"

plt.style.use("default")
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 3)
pd.set_option("display.width", 200)


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")

# %% [guides]
guides = pd.read_csv(NB016 / "guide_features.csv").loc[:, lambda d: ~d.columns.duplicated()]
guides = guides[["gene", "guide", "guide_id", "author_id", "spacer", "pam", "chrom", "strand", "target_strand",
                 "spacer_start", "spacer_end", "crispick_cut_position", "offset", "on_target", "cells", "kd"]]
GENES = sorted(guides.gene.unique())
assert len(guides) == 64 and len(GENES) == 16 and guides.spacer.str.len().eq(20).all()
guides["seed"] = [gq.seed_of(s, SEED_LENGTH) for s in guides.spacer]
guides = pd.concat([guides, pd.DataFrame([gq.composition(s, SEED_LENGTH) for s in guides.spacer],
                                         index=guides.index)], axis=1)
view = guides.set_index(["gene", "guide"])[["spacer", "pam", "chrom", "strand", "offset", "gc", "gc_seed",
                                            "cpg", "longest_repeat_3", "distinct_3mers", "on_target", "cells", "kd"]]
display(view.round(3))
print(f"{len(guides)} guides of {len(GENES)} genes; spacers are {guides.spacer.str.len().iloc[0]} nt, "
      f"all with an NGG PAM ({', '.join(sorted(set(guides.pam)))}). "
      f"GC of the spacer: from {guides.gc.min():.0%} to {guides.gc.max():.0%}, median {guides.gc.median():.0%}; "
      f"of the {SEED_LENGTH}-nt seed: from {guides.gc_seed.min():.0%} to {guides.gc_seed.max():.0%}.")

# %% [composition_text]
richest = guides.loc[guides.gc.idxmax()]
repeated = guides.loc[guides.longest_repeat_3.idxmax()]
same_seed = guides.groupby("seed").guide_id.apply(list)
same_seed = {seed: names for seed, names in same_seed.items() if len(names) > 1}
display(Markdown(
    f"**The two extremes of the panel.** The most GC-rich spacer is **{richest.gene} {richest.guide}**, "
    f"`{richest.spacer}` ({richest.gc:.0%} GC, {richest.cpg} CpG). The most repetitive is **{repeated.gene} "
    f"{repeated.guide}**, `{repeated.spacer}`: {repeated.longest_repeat_3} of its 20 bases repeat with period 3 "
    f"(`{repeated.most_repeated_3mer}` {repeated.most_repeated_3mer_count} times), and it holds only "
    f"{repeated.distinct_3mers} distinct 3-mers out of 18 positions.\n\n"
    f"**Guides that share a seed:** {len(same_seed)} pairs — "
    + ("; ".join(f"{' and '.join(n.split('_')[0] + ' ' + guides.set_index('guide_id').loc[n, 'guide'] for n in names)}"
                for names in same_seed.values()) if same_seed else "none")
    + ". Such guides cannot be told apart by the search below: wherever one can sit, so can the other."))

# %% [universe]
meta = pd.read_csv(DATA / "cells.csv")
gene_names = pd.read_csv(DATA / "genes_all.csv")["gene"]
pool = pd.Series("perturbation", index=meta.index)          # the control split of notebooks 01-01.6b
for k, (_, group) in enumerate(meta.loc[meta.is_control].groupby("Guide", sort=True)):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
    for name, indices in zip(["calibration", "construction", "evaluation"],
                             np.array_split(rng.permutation(group.index), 3)):
        pool.loc[indices] = name
calibration = np.flatnonzero(pool == "calibration")
counts_matrix = sparse.csr_matrix(
    (np.fromfile(DATA / "counts_csc_x.int32.bin", dtype="<i4"),
     np.fromfile(DATA / "counts_csc_i.int32.bin", dtype="<i4"),
     np.fromfile(DATA / "counts_csc_p.float64.bin", dtype="<f8").astype(np.int64)),
    shape=(len(meta), len(gene_names)))
detection = counts_matrix[calibration].getnnz(axis=0) / len(calibration)
del counts_matrix
tested_genes = set(gene_names[(detection >= MIN_DETECTION) | gene_names.isin(GENES)])
detection_of = dict(zip(gene_names, detection))
expected_tested = json.loads((NB016B / "parameters.json").read_text())["genes_tested"]
assert len(tested_genes) == expected_tested
print(f"Genes notebook 01.6b could test: {len(tested_genes):,} (detected in at least {MIN_DETECTION:.0%} of the "
      f"{len(calibration):,} calibration control cells, plus the 16 targets). A gene outside this set has no "
      f"measured answer here, whatever the sequence search finds.")

# %% [genome]
genome = read_2bit(RAW / "genome_hg38/hg38.2bit", CHROMS)
tss = gencode_tss(RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz")
tss = tss.loc[tss.chrom.isin(CHROMS)].replace({"gene": {"HSPB11": "IFT25"}})
promoters = gq.PromoterIntervals(tss, half_width=HALF_WIDTH)
bases = sum(len(s) for s in genome.values())
promoter_bases = sum(int((e - s + 1).sum()) for s, e, _ in (promoters.by_chrom[c] for c in promoters.by_chrom))
print(f"hg38: {bases / 1e9:.2f} Gb in {len(genome)} chromosomes. Promoter windows (±{HALF_WIDTH} bp around every "
      f"GENCODE v32 TSS): {promoter_bases / 1e6:.0f} Mb, {promoter_bases / bases:.1%} of the genome, "
      f"{tss.gene.nunique():,} genes.")

# %% [seed_sites]
spacers = dict(zip(guides.guide_id, guides.spacer))
counts, sites = gq.scan_genome(genome, spacers, promoters, SEED_LENGTH)
guides = guides.merge(counts, on="guide_id")
guides["promoter_share"] = guides.sites_in_promoters / guides.sites_genome
own = dict(zip(guides.guide_id, guides.gene))
sites["genes"] = sites.promoter_genes.str.split(";")
sites = sites.explode("genes").rename(columns={"genes": "promoter_gene"}).reset_index(drop=True)
sites["own_target"] = [g == own[i] for i, g in zip(sites.guide_id, sites.promoter_gene)]
display(guides.set_index(["gene", "guide"])[["gc", "gc_seed", "sites_plus", "sites_minus", "sites_genome",
                                             "sites_in_promoters", "promoter_share"]].round(3))
print(f"Sites in the genome whose {SEED_LENGTH}-nt seed matches a guide exactly: from {guides.sites_genome.min()} "
      f"to {guides.sites_genome.max()} per guide (median {guides.sites_genome.median():.0f}); "
      f"{int(guides.sites_in_promoters.sum())} of them lie in a promoter window; after writing out every gene whose "
      f"promoter holds the site, that makes {int((~sites.own_target).sum())} (guide, gene) pairs outside the "
      f"guide's own target.")

# %% [seed_sites_text]
rho_gc = stats.spearmanr(guides.gc, guides.sites_genome)
rho_share = stats.spearmanr(guides.gc_seed, guides.promoter_share)
expected_share = promoter_bases / bases
display(Markdown(
    f"**More GC, fewer places — but better places.** The number of exact-seed sites falls with GC "
    f"(Spearman {signed(rho_gc.statistic)}, p = {rho_gc.pvalue:.3f}): a GC-rich 12-mer is simply rarer in the "
    f"genome. What rises with GC is the *share* of those sites that sit in a promoter "
    f"(Spearman with the seed's GC {signed(rho_share.statistic)}, p = {rho_share.pvalue:.1e}), because promoters "
    f"are the GC-rich part of the genome. By chance a site would land in a promoter window "
    f"{expected_share:.1%} of the time; across the panel the share runs from "
    f"{guides.promoter_share.min():.0%} to {guides.promoter_share.max():.0%}.\n\n"
    f"This is the first thing the sequence decides: not how often a guide can bind somewhere, but how often it "
    f"can bind somewhere **where dCas9-KRAB can switch a gene off**."))

# %% [null]
rng = np.random.default_rng(np.random.SeedSequence([SEED, 1707]))
shuffled = {f"{r.guide_id}#{k}": "".join(rng.permutation(list(r.spacer)))
            for r in guides.itertuples() for k in range(SHUFFLES)}
null_counts, _ = gq.scan_genome(genome, shuffled, promoters, SEED_LENGTH)
null_counts["guide_id"] = null_counts.guide_id.str.split("#").str[0]
null = null_counts.groupby("guide_id").agg(
    null_genome_median=("sites_genome", "median"), null_promoter_median=("sites_in_promoters", "median"),
    null_promoter_p95=("sites_in_promoters", lambda v: float(np.quantile(v, 0.95))),
    null_promoter_max=("sites_in_promoters", "max"))
guides = guides.merge(null, on="guide_id")
guides["above_null"] = guides.sites_in_promoters > guides.null_promoter_p95
display(guides.loc[guides.above_null].set_index(["gene", "guide"])[
    ["gc", "gc_seed", "longest_repeat_3", "sites_genome", "null_genome_median", "sites_in_promoters",
     "null_promoter_median", "null_promoter_p95"]].sort_values("sites_in_promoters", ascending=False).round(2))
print(f"{SHUFFLES} shuffles of each spacer: same bases, same GC, order destroyed. "
      f"{int(guides.above_null.sum())} of {len(guides)} guides have more promoter sites than 95% of their own "
      f"shuffles; {int((guides.sites_in_promoters > guides.null_promoter_max).sum())} have more than all "
      f"{SHUFFLES} of them.")

# %% [landscape_figure]
fig_landscape, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
ax = axes[0]
for guide in LABELS:
    sub = guides.loc[guides.guide == guide]
    ax.scatter(sub.gc, sub.sites_genome, s=22, color=GUIDE_COLORS[guide], linewidths=0, label=guide)
ax.set(yscale="log", xlabel="GC of the spacer", ylabel="sites with an exact seed match (genome)",
       title=f"Spearman {signed(rho_gc.statistic)}")
ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center")
ax = axes[1]
ax.scatter(guides.gc_seed, guides.promoter_share, s=22, color=[GUIDE_COLORS[g] for g in guides.guide], linewidths=0)
ax.axhline(expected_share, color=INK, linewidth=0.8, linestyle="--")
ax.text(guides.gc_seed.min(), expected_share * 1.3, "share expected by chance", fontsize=7)
ax.set(yscale="log", xlabel=f"GC of the {SEED_LENGTH}-nt seed", ylabel="share of the sites inside a promoter",
       title=f"Spearman {signed(rho_share.statistic)}")
ax = axes[2]
limit = max(guides.sites_in_promoters.max(), guides.null_promoter_p95.max()) * 1.15
ax.plot([0.5, limit], [0.5, limit], color=INK, linewidth=0.8)
ax.scatter(np.maximum(guides.null_promoter_median, 0.5), np.maximum(guides.sites_in_promoters, 0.5), s=22,
           color=[SITE_COLOR if a else NS_COLOR for a in guides.above_null], linewidths=0)
for r in guides.loc[guides.above_null].nlargest(3, "sites_in_promoters").itertuples():
    ax.annotate(f"{r.gene} {r.guide}", (max(r.null_promoter_median, 0.5), r.sites_in_promoters),
                xytext=(6, -2), textcoords="offset points", fontsize=7, color=SITE_COLOR)
ax.set(xscale="log", yscale="log", xlabel="median of the guide's own shuffles",
       ylabel="promoter sites of the real spacer", title=f"Observed against the shuffled null ({SHUFFLES} shuffles)")
fig_landscape.suptitle("Where each of the 64 guides could sit: exact matches of the PAM-proximal seed", fontsize=10)
plt.show()

# %% [near_matches]
windows = PromoterWindows(tss, genome, half_width=HALF_WIDTH)
rows = []
for r in guides.itertuples():
    found = windows.scan(r.spacer, max_mismatches=MAX_MISMATCHES)
    split = [gq.mismatch_split(r.spacer, p, SEED_LENGTH) for p in found.protospacer]
    rows.append(found.assign(guide_id=r.guide_id, target=r.gene, guide=r.guide,
                             seed_mm=[s for s, _ in split], distal_mm=[d for _, d in split],
                             alignment=[mark_mismatches(r.spacer, p) for p in found.protospacer]))
near = pd.concat(rows, ignore_index=True)
assert ((near.mismatches == 0) & (near.gene == near.target)).sum() == len(guides)   # every guide finds its target
off = near.loc[near.gene != near.target].copy()
table = off.pivot_table(index="seed_mm", columns="mismatches", values="gene", aggfunc="size", fill_value=0)
display(table)
print(f"Promoter sites with at most {MAX_MISMATCHES} mismatches, outside the guide's own target: {len(off)} "
      f"(in the promoters of {off.gene.nunique()} genes). Of these {int((off.seed_mm == 0).sum())} keep the seed "
      f"intact; {int((off.seed_mm == off.mismatches).sum())} have every mismatch inside the seed.")

# %% [response]
measured = pd.read_csv(NB016B / "genes_at_q005_and_targets.csv")
measured = measured.loc[measured.panel != "controls"]
by_guide = dict(zip(zip(guides.gene, guides.guide), guides.guide_id))
measured["guide_id"] = [by_guide[(t, p)] for t, p in zip(measured.target, measured.panel)]
moved = {(g, n): (q < np.log10(Q), fc) for g, n, q, fc in
         zip(measured.guide_id, measured.gene, measured.log10q, measured.log2fc)}
panel = pd.read_csv(NB016B / "panel_summary.csv")
panel = panel.loc[panel.panel != "controls"].rename(columns={"gene": "target", "panel": "guide"})
guides = guides.merge(panel[["target", "guide", "N", "hits", "private"]].rename(columns={"target": "gene"}),
                      on=["gene", "guide"], how="left")

# One row per (guide, gene whose promoter it can sit in), from both searches: the exact-seed one finds sites with
# any number of mismatches away from the PAM, the near-match one finds up to three mismatches anywhere.
exact_pairs = sites.loc[~sites.own_target].assign(seed_mm=0).rename(columns={"promoter_gene": "gene"})
exact_pairs["total_mm"] = exact_pairs.mismatches_outside_seed
near_pairs = off.assign(total_mm=off.mismatches)
pairs = pd.concat([exact_pairs[["guide_id", "gene", "seed_mm", "total_mm"]],
                   near_pairs[["guide_id", "gene", "seed_mm", "total_mm"]]], ignore_index=True)
pairs = pairs.sort_values(["seed_mm", "total_mm"]).drop_duplicates(["guide_id", "gene"]).reset_index(drop=True)
pairs["tested"] = pairs.gene.isin(tested_genes)
pairs["moved"] = [moved.get((g, n), (False, np.nan))[0] for g, n in zip(pairs.guide_id, pairs.gene)]
pairs["log2fc"] = [moved.get((g, n), (False, np.nan))[1] for g, n in zip(pairs.guide_id, pairs.gene)]
pairs["site"] = np.where(pairs.seed_mm > 0, pairs.seed_mm.astype(str) + " in the seed",
                         np.where(pairs.total_mm <= MAX_MISMATCHES, "seed intact, ≤ 3 in total",
                                  "seed intact, more outside it"))
ORDER = ["seed intact, ≤ 3 in total", "seed intact, more outside it", "1 in the seed", "2 in the seed",
         "3 in the seed"]
classes = (pairs.loc[pairs.tested].groupby("site").moved.agg(pairs="size", moved="sum", share="mean")
           .reindex([c for c in ORDER if c in set(pairs.site)]))
hits_everywhere = int(((measured.log10q < np.log10(Q)) & (measured.gene != measured.target)).sum())
baseline = hits_everywhere / (len(guides) * len(tested_genes))
display(classes.round(3))
print(f"Baseline: of the {len(guides)} × {len(tested_genes):,} guide × gene pairs of notebook 01.6b, "
      f"{hits_everywhere:,} pass q < {Q}, that is {baseline:.2%}. "
      f"{int((~pairs.tested).sum())} of the {len(pairs)} pairs found here are genes 01.6b could not test.")

# %% [response_text]
intact = classes.loc[[c for c in classes.index if c.startswith("seed intact")]].sum()
in_seed = classes.loc[[c for c in classes.index if "in the seed" in c]].sum()
down = pairs.loc[pairs.tested & pairs.moved]
display(Markdown(
    f"**A place to sit is not an effect, but an intact seed makes one likely.** Of the {int(classes.pairs.sum())} "
    f"(guide, gene) pairs whose promoter can hold the guide and whose gene 01.6b could test, "
    f"{int(classes.moved.sum())} moved at q < {Q}. With the seed intact that is "
    f"{int(intact.moved)} of {int(intact.pairs)} ({intact.moved / intact.pairs:.0%}); with one or more mismatches "
    f"inside the seed, {int(in_seed.moved)} of {int(in_seed.pairs)} ({in_seed.moved / in_seed.pairs:.0%}); for an "
    f"arbitrary gene, {baseline:.2%}. {int((down.log2fc < 0).sum())} of the {len(down)} moved genes go **down**, "
    f"the direction CRISPRi can cause directly.\n\n"
    f"So the 12 bases next to the PAM decide. A guide whose seed matches somewhere inside a promoter is a "
    f"candidate to silence that gene; the same guide with two mismatches in the seed usually is not, even when "
    f"the rest of the spacer fits."))

# %% [seed_figure]
fig_seed, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")
ax = axes[0]
labels = list(classes.index)
position = np.arange(len(labels))
ax.bar(position, classes.share, color=[SITE_COLOR if l.startswith("seed intact") else NS_COLOR for l in labels],
       width=0.62)
for x, (_, r) in zip(position, classes.iterrows()):
    ax.text(x, r.share + 0.02, f"{int(r.moved)}/{int(r.pairs)}", ha="center", fontsize=8)
ax.axhline(baseline, color=INK, linewidth=0.9, linestyle="--")
ax.text(position[-1], baseline + 0.02, f"any gene: {baseline:.2%}", ha="right", fontsize=7.5)
ax.set_xticks(position, [l.replace(", ", ",\n") for l in labels], fontsize=7.5)
ax.set(ylabel=f"share of the genes moved at q < {Q}", title="Where the guide could sit, and what happened there")
ax = axes[1]
shown = pairs.loc[pairs.tested].copy()
jitter = np.random.default_rng(np.random.SeedSequence([SEED, 11])).uniform(-0.18, 0.18, len(shown))
index = {label: k for k, label in enumerate(labels)}
ax.scatter([index[s] for s in shown.site] + jitter, shown.log2fc.fillna(0), s=26,
           color=[SITE_COLOR if m else NS_COLOR for m in shown.moved], linewidths=0)
ax.axhline(0, color=INK, linewidth=0.7)
for r in shown.loc[shown.moved].nsmallest(6, "log2fc").itertuples():
    ax.annotate(r.gene, (index[r.site], r.log2fc), xytext=(5, -3), textcoords="offset points", fontsize=7)
ax.set_xticks(position, [l.replace(", ", ",\n") for l in labels], fontsize=7.5)
ax.set(ylabel="log2 fold change of that gene (01.6b)", title="Red: passes the threshold; grey: does not")
fig_seed.suptitle("Does a guide do anything where it could sit?", fontsize=10)
plt.show()

# %% [cases]
def case(gene, guide, max_rows=10):
    """One guide: its sequence, every promoter it could sit in, and what the cells did at those genes."""
    row = guides.loc[(guides.gene == gene) & (guides.guide == guide)].iloc[0]
    display(Markdown(f"#### {gene} {guide} · `{row.spacer}` · seed `{row.seed}` · GC {row.gc:.0%} "
                     f"(seed {row.gc_seed:.0%}) · knockdown {signed(row.kd)} · {int(row.hits)} genes moved in 01.6b"))
    own = pairs.loc[pairs.guide_id == row.guide_id].merge(
        off.loc[off.guide_id == row.guide_id, ["gene", "chrom", "strand", "alignment"]], on="gene", how="left")
    own = own.sort_values(["seed_mm", "total_mm", "gene"])
    if len(own):
        display(own.head(max_rows)[["gene", "chrom", "strand", "seed_mm", "total_mm", "alignment",
                                    "tested", "moved", "log2fc"]].set_index("gene").round(2))
    untested = sorted(set(own.loc[~own.tested, "gene"]))
    if untested:
        print(f"Not testable (detected in under {MIN_DETECTION:.0%} of control cells): "
              + ", ".join(f"{g} ({detection_of.get(g, 0):.1%})" for g in untested[:8])
              + (f" and {len(untested) - 8} more" if len(untested) > 8 else "") + ".")
    print(f"Exact-seed sites: {int(row.sites_genome)} in the genome, {int(row.sites_in_promoters)} in promoters "
          f"(shuffles of the same bases: median {row.null_promoter_median:.0f}, 95% {row.null_promoter_p95:.1f}). "
          f"Promoters of other genes it could sit in: {len(own)}; of those tested in 01.6b, "
          f"{int(own.moved.sum())} moved.")
    return own

# %% [case_cotl1]
cotl1_sites = case("COTL1", "g2")

# %% [case_stk24]
stk24_sites = case("STK24", "g2")

# %% [case_quiet]
quiet = guides.loc[guides.hits == guides.hits.min()].iloc[0]
quiet_sites = case(quiet.gene, quiet.guide)

# %% [crispick]
design = pd.read_csv(RAW / "authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt", sep="\t")
design = design.dropna(subset=["Target Gene Symbol"])
design["guide_id"] = design["Target Gene Symbol"] + "_" + design["sgRNA Sequence"]
bins = [c for c in design.columns if c.startswith("# Off-Target") and "Match Bin" in c]
design["crispick_offtarget_matches"] = design[bins].sum(axis=1)
guides = guides.merge(design.set_index("guide_id")[["crispick_offtarget_matches"]], left_on="guide_id",
                      right_index=True, how="left")
comparisons = [("crispick_offtarget_matches", "sites_genome"), ("crispick_offtarget_matches", "sites_in_promoters"),
               ("crispick_offtarget_matches", "hits"), ("sites_in_promoters", "hits"), ("gc", "hits"),
               ("sites_in_promoters", "private"), ("gc_seed", "private"), ("gc_seed", "promoter_share")]
agreement = pd.DataFrame([{"a": a, "b": b, "Spearman": stats.spearmanr(guides[a], guides[b]).statistic,
                           "p": stats.spearmanr(guides[a], guides[b]).pvalue} for a, b in comparisons])
display(agreement.round(3))
print(f"CRISPick counted off-target matches for every guide when the library was designed (all tiers and bins of "
      f"the authors' table): from {int(guides.crispick_offtarget_matches.min())} to "
      f"{int(guides.crispick_offtarget_matches.max())} per guide.")

# %% [summary]
summary = guides.set_index(["gene", "guide"])[
    ["spacer", "gc", "gc_seed", "sites_genome", "sites_in_promoters", "null_promoter_p95", "above_null",
     "crispick_offtarget_matches", "N", "hits", "private"]]
per_guide = pairs.merge(guides[["guide_id", "gene", "guide"]].rename(columns={"gene": "target"}), on="guide_id")
per_guide = per_guide.groupby(["target", "guide"]).agg(promoters_it_could_sit_in=("gene", "size"),
                                                       of_those_moved=("moved", "sum"))
summary = summary.join(per_guide.rename_axis(["gene", "guide"]))
display(summary.fillna(0).round(2))

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_notebook01_7")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
guides.to_csv(out / "guides_sequences_and_sites.csv", index=False)
sites.to_csv(out / "exact_seed_sites_in_promoters.csv", index=False)
off.to_csv(out / "promoter_near_matches.csv", index=False)
pairs.to_csv(out / "guide_gene_pairs_with_a_site.csv", index=False)
near.loc[near.gene == near.target].to_csv(out / "own_target_sites.csv", index=False)
classes.to_csv(out / "moved_by_site_class.csv")
null_counts.to_csv(out / "shuffled_spacer_null.csv", index=False)
agreement.to_csv(out / "rank_correlations.csv", index=False)
summary.to_csv(out / "summary.csv")
parameters = {"seed": SEED, "seed_length": SEED_LENGTH, "promoter_half_width": HALF_WIDTH,
              "max_mismatches": MAX_MISMATCHES, "shuffles_per_spacer": SHUFFLES, "q": Q,
              "genome": "UCSC hg38 (GRCh38) .2bit", "annotation": "GENCODE v32",
              "notebook_01_6_run": NB016.name, "notebook_01_6b_run": NB016B.name, "notebook_01_5_run": NB015.name,
              "promoter_bases": int(promoter_bases), "genome_bases": int(bases),
              "baseline_share_moved": baseline, "kernel_python": sys.executable, "module": gq.__file__,
              "kernel_versions": {name: importlib.metadata.version(name)
                                  for name in ["numpy", "pandas", "scipy", "matplotlib"]}}
(out / "parameters.json").write_text(json.dumps(parameters, indent=2, ensure_ascii=False) + "\n")
for name, figure in [("sequence_landscape", fig_landscape), ("seed_and_response", fig_seed)]:
    figure.savefig(out / f"{name}.png", dpi=150)
print("Results:", out.relative_to(ROOT), f"({len(list(out.iterdir()))} files)")
