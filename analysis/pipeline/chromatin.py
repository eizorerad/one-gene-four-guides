"""Align five CTCF experiments and K562 chromatin tracks to the design TSS."""

from study import ROOT, TABLE, PAPER, RAW, DATA
from ogfg import ctcf_features as cf, guide_context as gc, ctcf_relations as cr
from ogfg.bigwig import BigFile
import numpy as np
import pandas as pd
from scipy import stats
import warnings

REG = RAW / "regulatory_k562"
CHROMATIN = {"dnase": "ENCFF414OGC", "h3k4me3": "ENCFF806YEZ", "h3k27ac": "ENCFF849TDM"}
tracks = {k: BigFile(REG / (v + ".bigWig")) for k, v in CHROMATIN.items()}
tracks["ccre"] = BigFile(REG / "encodeCcreK562.bb")
features = pd.read_csv(TABLE / "guide_features.csv")
GENES = sorted(features.gene.unique())
GUIDE_ORDER = ("g1", "g2", "g3", "g4")
X_RANGE = MAP_RANGE = (-500, 700)
VIEW = (-350, 450)
SEED, DRAWS_B1, DRAWS_B2 = 20260908, 200_000, 100_000


def to_offset(strand, tss, genomic):
    """Genomic coordinate -> offset from the design TSS in gene orientation (downstream +)."""
    genomic = np.asarray(genomic)
    return genomic - tss if strand == "+" else tss - genomic


def along_gene(track, chrom, strand, tss):
    x = np.arange(X_RANGE[0], X_RANGE[1] + 1)
    genomic = tss + x if strand == "+" else tss - x
    values = track.values(chrom, int(genomic.min()) - 1, int(genomic.max()))
    return x, values if strand == "+" else values[::-1]


def gene_place(gene):
    """The four guides of a gene with its chromosome, strand and design TSS, as cell 40 takes them."""
    sub = features.loc[features.gene == gene].sort_values("guide")
    assert list(sub.guide) == list(GUIDE_ORDER), (gene, list(sub.guide))
    assert (
        sub.chrom.nunique() == 1
        and sub.target_strand.nunique() == 1
        and sub.crispick_tss.nunique() == 1
    )
    chrom, strand, tss = (
        sub.chrom.iloc[0],
        sub.target_strand.iloc[0],
        int(sub.crispick_tss.iloc[0]),
    )
    return sub, chrom, strand, tss


x_map = np.arange(MAP_RANGE[0], MAP_RANGE[1] + 1)
lane_frames, guide_rows, element_rows, place_rows = [], [], [], []
for gene in GENES:
    sub, chrom, strand, tss = gene_place(gene)
    place_rows.append(
        {"gene": gene, "chrom": chrom, "strand": strand, "design_tss": tss}
    )
    frame = pd.DataFrame({"gene": gene, "offset": x_map})
    for name in CHROMATIN:
        x, values = along_gene(tracks[name], chrom, strand, tss)
        assert len(values) == len(x_map) and (x == x_map).all(), (gene, name)
        frame[name] = values
    lane_frames.append(frame)
    for g in sub.itertuples():
        foot = gc.footprint(
            g.spacer_start, g.spacer_end, g.pam_start, g.pam_end
        )  # 23 nt, 1-based inclusive
        s0, s1 = sorted(
            int(v) for v in to_offset(strand, tss, [g.spacer_start, g.spacer_end])
        )
        p0, p1 = sorted(
            int(v) for v in to_offset(strand, tss, [g.pam_start, g.pam_end])
        )
        f0, f1 = sorted(int(v) for v in to_offset(strand, tss, list(foot)))
        guide_rows.append(
            {
                "gene": gene,
                "guide": g.guide,
                "guide_id": g.guide_id,
                "offset": int(g.offset),
                "kd": float(g.kd),
                "kd_low": float(g.kd_low),
                "kd_high": float(g.kd_high),
                "cells": int(g.cells),
                "spacer_from": s0,
                "spacer_to": s1,
                "pam_from": p0,
                "pam_to": p1,
                "footprint_from": f0,
                "footprint_to": f1,
            }
        )
    lo, hi = (
        (tss + MAP_RANGE[0], tss + MAP_RANGE[1])
        if strand == "+"
        else (tss - MAP_RANGE[1], tss - MAP_RANGE[0])
    )
    for e in (
        tracks["ccre"].entries(chrom, lo - 1, hi).itertuples()
    ):  # as cell 40 reads them
        x0, x1 = sorted(
            int(v) for v in to_offset(strand, tss, [e.chromStart + 1, e.chromEnd])
        )
        element_rows.append(
            {
                "gene": gene,
                "start_offset": x0,
                "end_offset": x1,
                "ccre_class": e.cCRE_class,
            }
        )

places = pd.DataFrame(place_rows).set_index("gene")
map_lanes = pd.concat(lane_frames, ignore_index=True)
guide_table = pd.DataFrame(guide_rows)
elements = pd.DataFrame(element_rows)
CTCF_DIR = "data/raw/ctcf_k562"
CTCF = {  # the project's short names (the last letters of the ENCODE experiment), in the project's order
    "AKO": {
        "experiment": "ENCSR000AKO",
        "signal": "ENCFF979PWH",
        "peaks": "ENCFF769AUF",
    },
    "BPJ": {
        "experiment": "ENCSR000BPJ",
        "signal": "ENCFF736UDR",
        "peaks": "ENCFF792OOT",
    },
    "EGM": {
        "experiment": "ENCSR000EGM",
        "signal": "ENCFF682MFJ",
        "peaks": "ENCFF901CBP",
    },
    "DWE": {
        "experiment": "ENCSR000DWE",
        "signal": "ENCFF534ITO",
        "peaks": "ENCFF778KEG",
    },
    "DMA": {
        "experiment": "ENCSR000DMA",
        "signal": "ENCFF110AJS",
        "peaks": "ENCFF871HJT",
    },
}
EXPERIMENTS = list(CTCF)
PRIMARY_SUPPORT = (
    2  # decision 300: a primary CTCF site has peaks of at least two experiments
)
ctcf_signal = {
    name: BigFile(ROOT / CTCF_DIR / (row["signal"] + ".bigWig"))
    for name, row in CTCF.items()
}
ctcf_called = {
    name: cf.read_narrowpeak(ROOT / CTCF_DIR / (row["peaks"] + ".bed.gz"))
    for name, row in CTCF.items()
}

any_regions = cf.coverage_regions(
    ctcf_called, min_support=1
)  # runs of bases under a peak of any experiment
primary_regions = cf.coverage_regions(ctcf_called, min_support=PRIMARY_SUPPORT)


def window0(tss, strand, lo, hi):
    """The genomic window (counted from 0, end not included) that holds the offsets lo to hi."""
    return (tss - 1 + lo, tss + hi) if strand == "+" else (tss - 1 - hi, tss - lo)


# ---- check 1: the 64 guides against guide_ctcf_features.csv ----------------------------------
rows = []
for r in features.itertuples():
    foot = cf.zero_based(min(r.spacer_start, r.pam_start), max(r.spacer_end, r.pam_end))
    spacer = cf.zero_based(r.spacer_start, r.spacer_end)
    cut0 = int(r.crispick_cut_position) - 1
    means = {
        name: cf.window_mean_0(track, r.chrom, *foot)
        for name, track in ctcf_signal.items()
    }
    row = {"guide_id": r.guide_id, "gene": r.gene, "guide": r.guide}
    row.update({"ctcf_fc_%s_fp" % name: value for name, value in means.items()})
    row["ctcf_log2fc_consensus_fp"] = cf.consensus_log2(list(means.values()))
    for name, table in ctcf_called.items():
        row["spacer_bp_%s" % name] = cf.overlap_bp(table, r.chrom, *spacer)
        row["footprint_bp_%s" % name] = cf.overlap_bp(table, r.chrom, *foot)
    row["n_experiments_over_spacer"] = sum(
        row["spacer_bp_%s" % name] > 0 for name in ctcf_called
    )
    row["nearest_consensus_distance"] = cf.nearest_interval(
        primary_regions, r.chrom, cut0, r.target_strand
    )["distance"]
    row["nearest_any_distance"] = cf.nearest_interval(
        any_regions, r.chrom, cut0, r.target_strand
    )["distance"]
    rows.append(row)
guide_ctcf = pd.DataFrame(rows).set_index("guide_id")
# ---- the map range of every gene: signal with along_gene, consensus, peaks, support ----------
ctcf_frames, peak_rows, summary_rows = [], [], []
for gene in GENES:
    sub, chrom, strand, tss = gene_place(gene)
    start, end = window0(tss, strand, *MAP_RANGE)
    frame = pd.DataFrame({"gene": gene, "offset": x_map})
    summary = {"gene": gene}
    for name, track in ctcf_signal.items():
        x, values = along_gene(
            track, chrom, strand, tss
        )  # one value per base, in gene orientation
        assert len(values) == len(x_map) and (x == x_map).all(), (gene, name)
        frame[name] = values
        # The project's script looks for the largest value in genomic order; a tie goes to the first base there.
        in_genome = values if strand == "+" else values[::-1]
        at = int(np.nanargmax(in_genome))
        summary["max_fc_%s" % name] = float(in_genome[at])
        summary["max_offset_%s" % name] = int(
            (x_map if strand == "+" else x_map[::-1])[at]
        )
    stack = np.vstack(
        [
            np.log2(np.where(frame[name] > 0, frame[name], np.nan))
            for name in EXPERIMENTS
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore", RuntimeWarning
        )  # a base where no experiment has a value
        frame["ctcf"] = np.power(
            2.0, np.nanmedian(stack, axis=0)
        )  # the consensus, back on the fold-change scale
    support = cf.support_profile(ctcf_called, chrom, start, end)
    frame["support"] = support if strand == "+" else support[::-1]
    ctcf_frames.append(frame)
    for name, table in ctcf_called.items():
        hit = table.loc[
            (table.chrom == chrom) & (table.start < end) & (table.end > start)
        ]
        for p in hit.itertuples():
            a, b = sorted(int(v) for v in to_offset(strand, tss, [p.start + 1, p.end]))
            peak_rows.append(
                {
                    "gene": gene,
                    "experiment": name,
                    "start_offset": a,
                    "end_offset": b,
                    "summit_offset": int(to_offset(strand, tss, p.summit + 1)),
                    "signal_value": float(p.signal),
                    "q_log10": float(p.q_log10),
                }
            )
    summary["peaks_in_map"] = int(sum(row["gene"] == gene for row in peak_rows))
    summary["max_support_in_map"] = int(support.max())
    summary_rows.append(summary)

ctcf_lanes = pd.concat(ctcf_frames, ignore_index=True)
ctcf_peaks = pd.DataFrame(
    peak_rows,
    columns=[
        "gene",
        "experiment",
        "start_offset",
        "end_offset",
        "summit_offset",
        "signal_value",
        "q_log10",
    ],
)
map_summary = pd.DataFrame(summary_rows).set_index("gene")

g = guide_table.merge(guide_ctcf.reset_index(), on=["gene", "guide", "guide_id"])
g.to_csv(TABLE / "ctcf_guides.csv", index=False)
feature = "ctcf_log2fc_consensus_fp"
g[["gene", "guide", "guide_id", "kd", feature]].to_csv(
    TABLE / "ctcf_guide_level.csv", index=False
)
g = g.merge(features[["guide_id", "dnase", "h3k4me3", "detected_ctrl"]], on="guide_id")
het = pd.read_csv(TABLE / "heterogeneity.csv")
set_a = sorted(het.loc[het.heterogeneous, "gene"])
sets = {
    "A: Q significant": set_a,
    "detection >= 10%": sorted(g.loc[g.detected_ctrl >= 0.10, "gene"].unique()),
    "all 16": GENES,
}
overview, near, promoter = [], [], {}
for gene, p in places.iterrows():
    tss = int(p.design_tss)
    t0 = tss - 1
    loc = cf.nearest_interval(any_regions, p.chrom, t0, p.strand)
    r = any_regions.loc[loc["index"]]
    left, right = sorted(to_offset(p.strand, tss, [r.start + 1, r.end]))
    guides = int(((g.gene == gene) & (g.n_experiments_over_spacer > 0)).sum())
    peaks = ctcf_peaks.loc[
        (ctcf_peaks.gene == gene)
        & (ctcf_peaks.start_offset <= VIEW[1])
        & (ctcf_peaks.end_offset >= VIEW[0])
    ]
    wide = primary_regions.loc[
        (primary_regions.chrom == p.chrom)
        & (primary_regions.start <= t0 + 100000)
        & (primary_regions.end > t0 - 100000)
    ]
    promoter[gene] = cf.consensus_log2(
        [
            cf.window_mean_0(track, p.chrom, t0 - 1000, t0 + 1001)
            for track in ctcf_signal.values()
        ]
    )
    near.append(
        dict(
            gene=gene,
            peak_in_window="yes" if len(peaks) else "no",
            nearest_peak_bp=loc["distance"],
            nearest_peak_from=left,
            nearest_peak_to=right,
            guides_under_a_peak=guides,
        )
    )
    overview.append(
        {
            "gene": gene,
            "set A": gene in set_a,
            "peaks in map window": len(peaks),
            "guides with spacer in a peak": guides,
            "regions within ±100 kb": len(wide),
            "promoter CTCF log2FC (±1 kb)": promoter[gene],
        }
    )
pd.DataFrame(overview).to_csv(TABLE / "ctcf_gene_overview.csv", index=False)
pd.DataFrame(near).to_csv(TABLE / "ctcf_near_tss.csv", index=False)
lanes = map_lanes.merge(ctcf_lanes, on=["gene", "offset"])
lanes.query("gene=='COTL1'").to_csv(TABLE / "cotl1_locator_lanes.csv", index=False)
elements.query("gene=='COTL1'").to_csv(
    TABLE / "cotl1_locator_elements.csv", index=False
)
ctcf_peaks.to_csv(TABLE / "cotl1_locator_ctcf_peaks.csv", index=False)


def per_gene(table: pd.DataFrame, column: str, genes: list[str]) -> list[np.ndarray]:
    return [
        table.loc[table.gene == g].sort_values("guide")[column].to_numpy(dtype=float)
        for g in genes
    ]


collinear_rows = []
for other in ["offset", "dnase", "h3k4me3"]:
    for gene, x in g.groupby("gene"):
        if x[feature].nunique() > 1 and x[other].nunique() > 1:
            collinear_rows.append(
                dict(
                    gene=gene,
                    against=other,
                    rho=float(stats.spearmanr(x[feature], x[other]).statistic),
                )
            )
pd.DataFrame(collinear_rows).to_csv(TABLE / "ctcf_collinearity.csv", index=False)
b1_rows = []
for outcome in ("kd",):
    for label, genes in sets.items():
        features = per_gene(g, feature, genes)
        table, usable = gc.within_gene_rho_table(features, per_gene(g, outcome, genes))
        out = gc.within_gene_permutation_test(
            table, usable, DRAWS_B1, np.random.SeedSequence([SEED, 300, 3])
        )
        b1_rows.append(
            dict(
                outcome=outcome,
                set=label,
                **out,
                min_attainable_p=gc.minimum_attainable_p(table, usable),
            )
        )
b1 = pd.DataFrame(b1_rows)
per_exp_rows = []
for e in EXPERIMENTS:
    col = f"ctcf_fc_{e}_fp"
    feats = per_gene(g, col, set_a)
    table, usable = gc.within_gene_rho_table(feats, per_gene(g, "kd", set_a))
    out = gc.within_gene_permutation_test(
        table, usable, 20_000, np.random.SeedSequence([SEED, 300, 7])
    )
    per_exp_rows.append(dict(experiment=e, set="A: Q significant", **out))
per_experiment = pd.DataFrame(per_exp_rows)
per_experiment["q_bh_over_five"] = gc.benjamini_hochberg(per_experiment.p.to_numpy())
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

b2 = cr.freedman_lane_p(
    pd.Series(promoter).sort_index().to_numpy(),
    g.groupby("gene").kd.mean().to_numpy(),
    np.log2(cp10k.iloc[calibration].mean().to_numpy()),
    DRAWS_B2,
    np.random.SeedSequence([SEED, 300, 4]),
)
pvalues = np.array([b1.iloc[0].p, b2["p"]])
adjusted = gc.holm(pvalues)
pd.DataFrame(
    dict(
        endpoint=["B1-signal (set A)", "B2 (partial, 16 genes)"],
        p=pvalues,
        p_holm=adjusted,
    )
).to_csv(PAPER / "ctcf_tests.csv", index=False)
per_experiment.to_csv(TABLE / "ctcf_per_experiment.csv", index=False)
b1.to_csv(TABLE / "ctcf_signal_tests.csv", index=False)
endpoints = b1[["set", "genes", "mean_rho", "p", "same_sign"]].copy()
endpoints.loc[0, "Holm (family of two)"] = adjusted[0]
endpoints.to_csv(TABLE / "ctcf_endpoints.csv", index=False)
print(pvalues, adjusted, flush=True)
WGBS_DIR = "data/raw/nb01_10_resources/encode_k562"
WGBS = [
    (1, "ENCFF660IHA.bed.gz"),
    (2, "ENCFF328NMN.bed.gz"),
]  # replicates 1 and 2, the project's order
PROJECT_ROWS = {
    1: 51_719_517,
    2: 52_544_467,
}  # rows the project's reader counted on 22 Oct
CHUNK = 500_000
HALF_WINDOW = 800
MIN_COVERAGE = 10
READ = VIEW  # offsets kept, the range of the picture
windows = places.reset_index()
windows = windows.assign(
    start=windows.design_tss - HALF_WINDOW, end=windows.design_tss + HALF_WINDOW
)
assert len(windows) == 16 and windows.gene.is_unique
GENE_STRAND = dict(zip(windows.gene, windows.strand))
DESIGN_TSS = dict(zip(windows.gene, windows.design_tss.astype(int)))
GENE_ORDER = {gene: i for i, gene in enumerate(GENES)}


def read_calls(path, replicate):
    """Rows of one file inside a window; also the rows read and the values of the strand column."""
    rows_read, kept, strand_values = 0, [], {}
    reader = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=[0, 1, 5, 9, 10],
        chunksize=CHUNK,
        dtype={0: "category", 1: np.int64, 5: "category", 9: np.int64, 10: np.float64},
    )
    for chunk in reader:
        chunk.columns = ["chrom", "start", "strand", "coverage", "pct_methylated"]
        rows_read += len(chunk)
        for value, count in chunk.strand.value_counts().items():
            if count:
                strand_values[str(value)] = strand_values.get(str(value), 0) + int(
                    count
                )
        start = chunk.start.to_numpy()
        for w in windows.itertuples():
            rows = np.flatnonzero((start >= w.start) & (start <= w.end))
            if len(rows) == 0:
                continue
            part = chunk.iloc[rows]
            part = part.loc[(part.chrom.astype(str) == w.chrom) & (part.coverage > 0)]
            if len(part):
                kept.append(
                    pd.DataFrame(
                        {
                            "gene": w.gene,
                            "chrom": part.chrom.astype(str).to_numpy(),
                            "start": part.start.to_numpy(),
                            "strand": part.strand.astype(str).to_numpy(),
                            "replicate": replicate,
                            "coverage": part.coverage.to_numpy(),
                            "pct_methylated": part.pct_methylated.to_numpy(),
                        }
                    )
                )
    columns = [
        "gene",
        "chrom",
        "start",
        "strand",
        "replicate",
        "coverage",
        "pct_methylated",
    ]
    table = (
        pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=columns)
    )
    return table[columns], rows_read, strand_values


def site_table(table, minus_shift):
    """One row per CpG inside the range that was read, pooled over strands and replicates."""
    on_minus = (table.strand == "-").to_numpy()
    work = table.assign(
        site=np.where(on_minus, table.start - minus_shift, table.start),
        meth_reads=table.coverage * table.pct_methylated / 100.0,
    )
    pooled = (
        work.groupby(["gene", "chrom", "site"])[["coverage", "meth_reads"]]
        .sum()
        .reset_index()
    )
    pooled = pooled.assign(pct=(100.0 * pooled.meth_reads / pooled.coverage).round(4))
    tss, position = pooled.gene.map(DESIGN_TSS), pooled.site + 1
    offset = np.where(
        pooled.gene.map(GENE_STRAND) == "+", position - tss, tss - position
    )
    pooled = pooled.assign(
        offset=offset.astype(np.int64), order=pooled.gene.map(GENE_ORDER)
    )
    pooled = (
        pooled.loc[pooled.offset.between(*READ)]
        .sort_values(["order", "offset"])
        .reset_index(drop=True)
    )
    return pooled.astype({"site": np.int64, "coverage": np.int64})[
        ["gene", "chrom", "site", "offset", "coverage", "pct"]
    ]


calls = []
for replicate, name in WGBS:
    table, n, _ = read_calls(ROOT / WGBS_DIR / name, replicate)
    if n != PROJECT_ROWS[replicate]:
        raise ValueError(name)
    calls.append(table)
sites = site_table(pd.concat(calls), minus_shift=1)
sites.query("gene=='COTL1' and coverage>=@MIN_COVERAGE").to_csv(
    TABLE / "cotl1_locator_cpg.csv", index=False
)
