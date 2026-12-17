"""Measure guide strength and test associations with the reported genomic features."""

from study import DATA, RAW, TABLE, CHECKS, PAPER

import numpy as np
import pandas as pd
from scipy import stats

from ogfg import guide_context as gc
from ogfg.bigwig import BigFile
from ogfg.sequence_scan import gencode_tss

REG = RAW / "regulatory_k562"
SEED, N_BOOT, N_PERMUTATIONS, N_LOGO, N_POWER = 20260908, 2000, 200_000, 2000, 4000
MIN_DETECTION = (
    0.10  # genes whose target is detected in fewer control cells are "not resolvable"
)
Q_THRESHOLD = (
    0.05 / 16
)  # Cochran Q: a gene is "heterogeneous" below this p (Bonferroni over 16 genes)
SITE_DISTANCE = 3  # breaks this close (bp), same strand: the same site
FLOOR = (
    -4.32
)  # log2 knockdown reached if 5% of the cells carry a wrong guide (Jost et al., 2020)
CO_LOCATED = 20  # all four breaks within this many bp: "context constant"
guides = pd.read_csv(TABLE / "coordinates.csv")
design = pd.read_csv(
    RAW / "authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt", sep="\t"
)
design = design.dropna(subset=["Target Gene Symbol"])
design["guide_id"] = design["Target Gene Symbol"] + "_" + design["sgRNA Sequence"]
guides = guides.merge(
    design.set_index("guide_id")[
        ["Orientation", "On-Target Efficacy Score", "DHS Score", "Picking Round"]
    ],
    left_on="guide_id",
    right_index=True,
    validate="one_to_one",
)
guides = guides.rename(
    columns={
        "On-Target Efficacy Score": "on_target",
        "DHS Score": "dhs",
        "Picking Round": "picking_round",
    }
)
assert len(guides) == 64 and guides.gene.nunique() == 16
guides["offset"] = [
    int(
        gc.offset_from_tss(
            int(r.crispick_cut_position), r.target_strand, int(r.crispick_tss)
        )
    )
    for r in guides.itertuples()
]
assert (guides.offset == guides.cut_tss_offset).all()
guides["zone_distance"] = gc.distance_from_zone(guides.offset)
guides["gc"] = guides.spacer.map(lambda s: (s.count("G") + s.count("C")) / 20)
guides["antisense"] = (guides.Orientation == "antisense").astype(int)
authors = pd.read_csv(
    RAW / "authors_reference/CRISPRko-CRISPRi-perturbseq-benchmark-guides.csv"
)
authors = (
    authors.loc[authors.modality == "CRISPRi"].set_index("guide_id_long").guide_id_short
)
guides["author_id"] = (
    guides.gene
    + "_"
    + design.set_index("guide_id")
    .loc[guides.guide_id, "Pick Order"]
    .astype(int)
    .astype(str)
    .to_numpy()
)
listed = authors.reindex(guides.guide_id)
assert (
    listed.dropna().to_numpy() == guides.author_id[listed.notna().to_numpy()].to_numpy()
).all()  # 62 of 64 are listed as CRISPRi
guides = guides.set_index("guide_id", drop=False)
GENES = sorted(guides.gene.unique())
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

counts = gc.gene_counts_per_cell(
    DATA, pd.Index(gene_names).get_indexer(GENES), len(gene_names)
)
cp10k = pd.DataFrame(
    1e4 * counts / meta.total_counts.to_numpy()[:, None], columns=GENES
)
guide_of_cell = meta.Guide.to_numpy()
rows = []
for gene_number, gene in enumerate(GENES):
    baseline_cells = cp10k[gene].to_numpy()[calibration]
    baseline_raw = counts[calibration, gene_number].mean()
    for guide in guides.loc[guides.gene == gene].itertuples():
        mask = guide_of_cell == guide.guide_id
        seed = np.random.SeedSequence([SEED, gene_number, int(guide.guide[1:]), 1601])
        boot = gc.knockdown_bootstrap(
            cp10k[gene].to_numpy()[mask],
            baseline_cells,
            N_BOOT,
            np.random.default_rng(seed),
        )
        raw_mean = counts[mask, gene_number].mean()
        rows.append(
            {
                "guide_id": guide.guide_id,
                "cells": int(mask.sum()),
                "detected": float((counts[mask, gene_number] > 0).mean()),
                "detected_ctrl": float((counts[calibration, gene_number] > 0).mean()),
                "kd": boot["log2"],
                "kd_low": boot["ci_low"],
                "kd_high": boot["ci_high"],
                "se_guide": boot["se_guide"],
                "kd_raw": float(np.log2(raw_mean / baseline_raw))
                if raw_mean > 0
                else -8.0,
            }
        )
knockdown = pd.DataFrame(rows).set_index("guide_id")
guides = guides.join(knockdown)
guides["depth"] = -guides.kd  # knockdown depth: larger = deeper repression
guides["floored"] = guides.kd <= FLOOR
# %% [sites]
pairs = gc.matched_pairs(guides, SITE_DISTANCE)
pairs_any_strand = gc.matched_pairs(guides, SITE_DISTANCE, same_strand_only=False)
# %% [tss]
tss_annotation = gencode_tss(
    RAW / "annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
).replace({"gene": {"HSPB11": "IFT25"}})
TSS_TRACKS = {
    "+": {
        "RAMPAGE": ["ENCFF434CDZ", "ENCFF058ICP"],
        "CAGE": ["ENCFF984SIR", "ENCFF213LMH"],
    },
    "-": {
        "RAMPAGE": ["ENCFF211HCL", "ENCFF669JOT"],
        "CAGE": ["ENCFF034IZI", "ENCFF602FWY"],
    },
}
tss_rows, profiles, start_rows = [], {}, []
for gene, r in guides.drop_duplicates("gene").set_index("gene").iterrows():
    design_tss = int(r.crispick_tss)
    per_assay, everything = {}, []
    for assay, accessions in TSS_TRACKS[r.target_strand].items():
        tracks = [BigFile(REG / f"{a}.bigWig") for a in accessions]
        per_assay[assay] = gc.resolve_tss(
            gc.tss_signal(tracks, r.chrom, design_tss), r.target_strand, design_tss
        )
        everything += tracks
    profiles[gene] = gc.tss_signal(everything, r.chrom, design_tss)
    found = gc.resolve_tss(profiles[gene], r.target_strand, design_tss)
    own = tss_annotation.loc[
        (tss_annotation.gene == gene) & (tss_annotation.chrom == r.chrom), "tss"
    ].to_numpy()
    start_rows += [
        {
            "gene": gene,
            "offset": int((1 if r.target_strand == "+" else -1) * (x - design_tss)),
        }
        for x in own
        if abs(x - design_tss) <= 3000
    ]
    tss_rows.append(
        {
            "gene": gene,
            "chrom": r.chrom,
            "strand": r.target_strand,
            "design_tss": design_tss,
            "signal_total": found["signal_total"],
            "peak_position": found["peak_position"],
            "peak_offset": found["peak_offset"],
            "peak_signal": found["peak_signal"],
            "rampage_peak_offset": per_assay["RAMPAGE"]["peak_offset"],
            "cage_peak_offset": per_assay["CAGE"]["peak_offset"],
            "status": gc.tss_status(
                found["signal_total"],
                per_assay["RAMPAGE"]["peak_offset"],
                per_assay["CAGE"]["peak_offset"],
            ),
            "gencode_starts_1kb": int(
                (np.abs(own - design_tss) <= gc.TSS_HALF_WIDTH).sum()
            ),
            "nearest_gencode_bp": int(np.abs(own - design_tss).min()),
        }
    )
tss_info = pd.DataFrame(tss_rows).set_index("gene")
tss_info["resolved"] = tss_info.status == "resolved"
gencode_starts = pd.DataFrame(start_rows).sort_values(["gene", "offset"])
# %% [tracks]
dnase, h3k4me3, h3k27ac = [
    BigFile(REG / f"{a}.bigWig") for a in ("ENCFF414OGC", "ENCFF806YEZ", "ENCFF849TDM")
]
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
    coverage = (
        gc.design_window_coverage(
            profiles[r.gene], int(r.crispick_cut_position), r.target_strand
        )
        if status != "weak"
        else np.nan
    )
    rows.append(
        {
            "guide_id": r.guide_id,
            "dnase": d_mean,
            "h3k4me3": k4_mean,
            "h3k27ac": k27_mean,
            "signal_covered": min(d_cover, k4_cover, k27_cover),
            "promoter_bp": gc.ccre_overlap_bp(entries, *foot),
            "ccre_class": gc.ccre_class_at(entries, base),
            "coverage": coverage,
            "k562_offset": (
                int(
                    gc.offset_from_tss(
                        int(r.crispick_cut_position),
                        r.target_strand,
                        int(tss_info.loc[r.gene, "peak_position"]),
                    )
                )
                if status == "resolved"
                else np.nan
            ),
        }
    )
regulatory = pd.DataFrame(rows).set_index("guide_id")
assert regulatory.signal_covered.min() == 1.0
features = guides.join(regulatory)
features["log2_cells"] = np.log2(features.cells)
features["kd_bound"] = np.log2(
    np.maximum(1 - features.coverage, 2.0**-8)
)  # deepest knockdown if only initiation inside the window were silenced
features["beyond_bound"] = features.kd < features.kd_bound - 2 * features.se_guide
# %% [features]
FEATURES = {
    "offset": "offset from the design TSS (bp, downstream +)",
    "on_target": "CRISPick RS3seq on-target score",
    "dnase": "K562 DNase, 23-nt footprint",
    "h3k4me3": "K562 H3K4me3, 201 bp",
    "h3k27ac": "K562 H3K27ac, 201 bp",
    "gc": "GC fraction of the spacer",
    "antisense": "guide antisense to the gene",
    "dhs": "CRISPick DHS flag",
    "picking_round": "CRISPick picking round",
    "zone_distance": "distance from the preferred zone [25, 75] (bp)",
}
PRIMARY = ["offset", "on_target"]
DESCRIPTIVE = {
    "promoter_bp": "footprint bases in a K562 promoter cCRE",
    "log2_cells": "log2 cells of the guide (reverse-causation diagnostic)",
    "coverage": "share of K562 TSS signal for which the break lies in the design window (post hoc)",
}
# %% [heterogeneity]
het_rows = []
for gene in GENES:
    sub = features.loc[features.gene == gene]
    y, se = sub.kd.to_numpy(), sub.se_guide.to_numpy()
    q, p = gc.cochran_q(y, se)
    outlier, z = gc.leave_one_out_outlier(y, se)
    rest = np.arange(4) != outlier
    _, p_rest = gc.cochran_q(y[rest], se[rest])
    het_rows.append(
        {
            "gene": gene,
            "detected_ctrl": sub.detected_ctrl.iloc[0],
            "min_kd": y.min(),
            "max_kd": y.max(),
            "spread": y.max() - y.min(),
            "Q": q,
            "p": p,
            "outlier": sub.guide.iloc[outlier],
            "outlier_z": z,
            "outlier_is": "weaker" if y[outlier] > np.mean(y[rest]) else "stronger",
            "p_rest": p_rest,
            "pairs_separated": gc.pairs_separated(y, se),
            "offset_range": int(sub.offset.max() - sub.offset.min()),
            "floored_guides": int(sub.floored.sum()),
        }
    )
het = pd.DataFrame(het_rows).set_index("gene")
het["informative"] = het.detected_ctrl >= MIN_DETECTION
het["heterogeneous"] = het.p < Q_THRESHOLD
het["co_located"] = het.offset_range <= CO_LOCATED
het["verdict"] = np.select(
    [
        ~het.informative | (het.pairs_separated == 0),
        het.p >= 0.05,
        ~het.heterogeneous,
        het.co_located,
        het.p_rest >= 0.01,
    ],
    [
        "not resolvable",
        "uniform",
        "suggestive",
        "context constant, knockdown not",
        "one guide deviates",
    ],
    default="several guides differ",
)
SET_A = het.index[het.heterogeneous].tolist()
SET_DETECTION = het.index[het.informative].tolist()


def within_gene_lists(feature, genes):
    genes = [
        g for g in genes if features.loc[features.gene == g, feature].notna().all()
    ]
    xs = [
        features.loc[features.gene == g, feature].to_numpy(dtype=float) for g in genes
    ]
    ys = [
        features.loc[features.gene == g, "depth"].to_numpy(dtype=float) for g in genes
    ]
    return genes, xs, ys


# %% [association]
FAMILY = list(FEATURES)


def association_table(genes, label):
    rows = []
    for k, feature in enumerate([*FAMILY, *DESCRIPTIVE]):
        genes_f, xs, ys = within_gene_lists(feature, genes)
        table, usable = gc.within_gene_rho_table(xs, ys)
        result = gc.within_gene_permutation_test(
            table, usable, N_PERMUTATIONS, np.random.SeedSequence([SEED, 1602, k])
        )
        rows.append(
            {
                "feature": feature,
                "kind": "primary"
                if feature in PRIMARY
                else "secondary"
                if feature in FAMILY
                else "descriptive",
                "genes": result["genes"],
                "mean_rho": result["mean_rho"],
                "same_sign_genes": result["same_sign"],
                "null_sd": result["null_sd"],
                "null_abs_q95": result["null_abs_q95"],
                "p": result["p"],
                "min_attainable_p": gc.minimum_attainable_p(table, usable),
            }
        )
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
    return {
        "pairs": result["pairs"],
        "agree": result["agree"],
        "p": result["p"],
        "spearman_delta_score_delta_depth": rho.statistic,
        "spearman_p": rho.pvalue,
    }


assoc_a = association_table(SET_A, f"A: Q significant ({len(SET_A)} genes)")
assoc_detection = association_table(
    SET_DETECTION, f"detection >= 10% ({len(SET_DETECTION)} genes)"
)
assoc_all = association_table(GENES, "all 16 genes")
pair_result = pair_test()
holm_p = gc.holm(
    np.array(
        [assoc_a.loc["offset", "p"], assoc_a.loc["on_target", "p"], pair_result["p"]]
    )
)
(
    assoc_a.loc["offset", "p_holm"],
    assoc_a.loc["on_target", "p_holm"],
    pair_result["p_holm"],
) = holm_p

signal = pd.read_csv(TABLE / "guide_signal.csv").set_index("Guide").signal
features["signal"] = features.guide_id.map(signal)
features["private_decreases"] = features.guide_id.map(
    pd.read_csv(TABLE / "private.csv").set_index("guide_id").private_decreases
)
features.to_csv(TABLE / "guide_features.csv", index=False)
het.to_csv(TABLE / "heterogeneity.csv")
het.to_csv(PAPER / "strength.csv")
verdicts = het[
    [
        "detected_ctrl",
        "spread",
        "p",
        "pairs_separated",
        "outlier",
        "outlier_z",
        "verdict",
    ]
].copy()
verdicts["same_site_pairs"] = (
    pairs.groupby("gene").size().reindex(verdicts.index).fillna(0).astype(int)
)
verdicts.to_csv(TABLE / "knockdown_verdicts.csv")
partner = {}
for r in pairs_any_strand.itertuples():
    for a, b in [(r.guide_a, r.guide_b), (r.guide_b, r.guide_a)]:
        suffix = "" if r.same_strand else ", opposite strand"
        partner.setdefault((r.gene, a), []).append(f"{b} ({r.cut_distance} bp{suffix})")
gt = (
    features[
        [
            "gene",
            "guide",
            "spacer",
            "guide_id",
            "cells",
            "kd",
            "kd_low",
            "kd_high",
            "se_guide",
            "detected_ctrl",
            "author_id",
            "floored",
        ]
    ]
    .rename(columns={"guide_id": "Guide"})
    .copy()
)
log_depth = np.log2(meta.total_counts)
gt["log2_UMI_vs_control"] = [
    log_depth[meta.Guide == g].median() - log_depth[meta.is_control].median()
    for g in gt.Guide
]
gt["same_site_partner"] = [
    ", ".join(partner.get((x.gene, x.guide), [])) for x in gt.itertuples()
]
gt.to_csv(TABLE / "guide_table.csv", index=False)
gt.to_csv(PAPER / "guides.csv", index=False)
c = gt.query("gene=='COTL1'").set_index("guide")
difference = c.at["g4", "kd"] - c.at["g2", "kd"]
se = np.hypot(c.at["g4", "se_guide"], c.at["g2", "se_guide"])
pd.DataFrame(
    [
        dict(
            sample="all assigned cells",
            contrast="g4 minus g2",
            estimate_log2=difference,
            se=se,
            low95=difference - 1.96 * se,
            high95=difference + 1.96 * se,
        )
    ]
).to_csv(CHECKS / "cotl1_contrast.csv", index=False)
assoc_a.to_csv(TABLE / "association_A.csv")
assoc_a.loc[PRIMARY, ["genes", "mean_rho", "p", "p_holm"]].to_csv(
    PAPER / "strength_correlations.csv"
)
tests = [
    (label, *assoc_a.loc[key, ["mean_rho", "p", "p_holm"]])
    for label, key in zip(
        [
            "offset (distance from TSS): mean within-gene rho",
            "RS3seq on-target score: mean within-gene rho",
        ],
        PRIMARY,
    )
]
tests.append(
    (
        f"RS3seq in same-site pairs: pairs where the higher score is deeper (of {pair_result['pairs']})",
        pair_result["agree"],
        pair_result["p"],
        pair_result["p_holm"],
    )
)
genes_b, xs, _ = within_gene_lists("depth", SET_A)
ys = [features.loc[features.gene == g, "signal"].to_numpy(dtype=float) for g in genes_b]
table, usable = gc.within_gene_rho_table(xs, ys)
bridge = gc.within_gene_permutation_test(
    table, usable, N_PERMUTATIONS, np.random.SeedSequence([SEED, 1604])
)
tests.append(
    (
        "knockdown depth vs response length: mean within-gene rho",
        bridge["mean_rho"],
        bridge["p"],
        np.nan,
    )
)
pd.DataFrame(tests, columns=["test", "statistic", "p", "p_holm"]).to_csv(
    TABLE / "knockdown_tests.csv", index=False
)
