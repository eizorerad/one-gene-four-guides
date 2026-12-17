#!/usr/bin/env python3
"""CTCF task, question A: the CTCF tracks that go under notebook 01.6's locus map, in the map's own coordinates.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/map_tracks.py        # inside a Slurm job (map_tracks.sbatch)

One figure per gene, `ctcf_tracks_<gene>.png`, drawn on the x range of the 01.6 map (offset -500 .. +700 bp from the
design TSS, downstream positive) so it can be shown directly beneath `gene_map_<gene>.png` of run
`20260929T215332Z_notebook01_6`, which is reused unchanged. Panels, top to bottom:

1. CTCF fold change over control, the five released K562 experiments as thin lines and their consensus (median of
   log2 FC) as a filled band; missing coverage is a gap, never zero;
2. called peaks per experiment (one row each) and the base-level support profile (how many experiments cover each base);
3. RAD21 and SMC3 fold change;
4. the guides, as in the 01.6 map, with the cCRE CTCF Z-score strip and any CTCF motif instance (BH q < 0.05) as an
   arrow in its own strand.

A second figure per gene, `ctcf_wide_<gene>.png`, over +-100 kb: consensus regions with cohesin and motif orientation,
the tested neighbours with their distance, and the called Hi-C domains and loop anchors. Nothing here reads a response.

Wide view, revised 2026-10-29 after reading the first run (`20261029T201233Z_ct_maps`): regions are drawn above the
TSS marks (the full-height TSS line had hidden EPB41L2's own promoter region), neighbour labels are staggered so they
do not collide, and neighbours are placed by the rule that counts "between" — from the target's **median** GENCODE TSS
(01.6b's rule) — whose position is marked separately from the design TSS on which the view is centred. The median TSS
lies far from the design TSS for several genes (SH3KBP1 +141 kb, EPB41L2 +93 kb, STK24 +28 kb, CTBP1 +11.6 kb), so the
x range widens to hold every tested neighbour, and each label gives the regions between counted from both TSSs.
`map_summary.csv` also records, per experiment, the largest fold change inside the map window and where it lies.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ctcf_features as cf
from ogfg.bigwig import BigFile
from ogfg.run_record import RunRecord, write_json
from ogfg.sequence_scan import gencode_tss

RAW_CT = "data/raw/ctcf_k562"
REG = "data/raw/regulatory_k562"
NB016 = "results/runs/20260929T215332Z_notebook01_6"
GTF = "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
def latest_features() -> str:
    """The newest completed `_ct_features` run that carries the primary (k >= 2) region table."""
    candidates = sorted(p for p in (ROOT / "results/runs").glob("*_ct_features")
                        if (p / "consensus_ctcf_regions_ge2.csv.gz").exists())
    if not candidates:
        raise SystemExit("no _ct_features run with consensus_ctcf_regions_ge2.csv.gz; run scripts/ctcf/features.py first")
    return str(candidates[-1].relative_to(ROOT))


FEATURES = latest_features()
PANELS = "results/runs/20261029T190142Z_ct_panels"
CTCF_SIGNAL = {"AKO": "ENCFF979PWH", "BPJ": "ENCFF736UDR", "EGM": "ENCFF682MFJ", "DWE": "ENCFF534ITO", "DMA": "ENCFF110AJS"}
CTCF_PEAKS = {"AKO": "ENCFF769AUF", "BPJ": "ENCFF792OOT", "EGM": "ENCFF901CBP", "DWE": "ENCFF778KEG", "DMA": "ENCFF871HJT"}
OTHER = {"RAD21": "ENCFF652NKM", "SMC3": "ENCFF469OWD"}
MAP_RANGE = (-500, 700)
WIDE = 100_000
GUIDE_COLORS = {"g1": "tab:blue", "g2": "tab:red", "g3": "tab:green", "g4": "tab:purple"}   # as in 01.6
EXPERIMENT_COLORS = {"AKO": "#4c72b0", "BPJ": "#dd8452", "EGM": "#55a868", "DWE": "#c44e52", "DMA": "#8172b3"}
INK = "#111111"


def offsets_to_genome(tss: int, strand: str, lo: int, hi: int) -> tuple[int, int]:
    """The 0-based half-open genomic window holding map offsets [lo, hi]."""
    if strand == "+":
        return tss - 1 + lo, tss - 1 + hi + 1
    return tss - 1 - hi, tss - 1 - lo + 1


def to_offsets(positions: np.ndarray, tss: int, strand: str) -> np.ndarray:
    return (positions - (tss - 1)) if strand == "+" else ((tss - 1) - positions)


def main():
    inputs = [f"{RAW_CT}/{a}.bigWig" for a in [*CTCF_SIGNAL.values(), *OTHER.values()]]
    inputs += [f"{RAW_CT}/{a}.bed.gz" for a in CTCF_PEAKS.values()]
    inputs += [f"{REG}/encodeCcreK562.bb", f"{NB016}/guide_features.csv",
               f"{FEATURES}/guide_ctcf_features.csv", f"{FEATURES}/neighbour_ctcf.csv",
               f"{FEATURES}/consensus_ctcf_regions_ge2.csv.gz", f"{FEATURES}/motif_hits.csv",
               f"{PANELS}/gene_covariates.csv.gz", GTF]
    sources = ["scripts/ctcf/map_tracks.py", "src/ogfg/ctcf_features.py", "src/ogfg/bigwig.py", "src/ogfg/sequence_scan.py",
               "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    with RunRecord("ct_maps", inputs, sources, dict(map_range=MAP_RANGE, wide_window=WIDE,
                                                    features_run=FEATURES, notebook_01_6_run=NB016,
                                                    decision="docs/decisions/300-ctcf-plan.md"), seconds=3600) as run:
        t0 = time.time()
        guides = pd.read_csv(ROOT / NB016 / "guide_features.csv").loc[:, lambda d: ~d.columns.duplicated()]
        gf = pd.read_csv(ROOT / FEATURES / "guide_ctcf_features.csv")
        cons = pd.read_csv(ROOT / FEATURES / "consensus_ctcf_regions_ge2.csv.gz")   # the primary support level
        motifs = pd.read_csv(ROOT / FEATURES / "motif_hits.csv")
        neighbours = pd.read_csv(ROOT / FEATURES / "neighbour_ctcf.csv")
        tested = set(pd.read_csv(ROOT / PANELS / "gene_covariates.csv.gz").gene)
        peaks = {k: cf.read_narrowpeak(ROOT / RAW_CT / f"{a}.bed.gz") for k, a in CTCF_PEAKS.items()}
        signal = {k: BigFile(ROOT / RAW_CT / f"{a}.bigWig") for k, a in CTCF_SIGNAL.items()}
        other = {k: BigFile(ROOT / RAW_CT / f"{a}.bigWig") for k, a in OTHER.items()}
        ccre = BigFile(ROOT / REG / "encodeCcreK562.bb")
        called = motifs.loc[motifs.q_bh < 0.05]
        tss_table = gencode_tss(ROOT / GTF).replace({"gene": {"HSPB11": "IFT25"}})   # the rule features.py used
        median_tss = tss_table.groupby("gene").tss.median()
        genes = sorted(guides.gene.unique())
        rows = []

        for gene in genes:
            own = guides.loc[guides.gene == gene].sort_values("guide")
            first = own.iloc[0]
            chrom, tss, strand = first.chrom, int(first.crispick_tss), first.target_strand
            start, end = offsets_to_genome(tss, strand, *MAP_RANGE)
            x = to_offsets(np.arange(start, end), tss, strand)
            order = np.argsort(x)

            fig, axes = plt.subplots(4, 1, figsize=(11, 7.2), height_ratios=[2.2, 1.5, 1.2, 1.9],
                                     sharex=True, layout="constrained")
            tracks, maxima = {}, {}
            for name, track in signal.items():
                values = track.values(chrom, start, end) if chrom in track.chroms else np.full(end - start, np.nan)
                tracks[name] = values
                if np.isfinite(values).any():
                    k = int(np.nanargmax(values))
                    maxima[f"max_fc_{name}"], maxima[f"max_offset_{name}"] = float(values[k]), int(x[k])
                axes[0].plot(x[order], values[order], lw=0.8, color=EXPERIMENT_COLORS[name], label=name, alpha=0.85)
            stack = np.vstack([np.log2(np.where(v > 0, v, np.nan)) for v in tracks.values()])
            with np.errstate(all="ignore"):
                consensus = np.nanmedian(stack, axis=0)
            axes[0].fill_between(x[order], 0, np.power(2.0, consensus)[order], color="#999999", alpha=0.35,
                                 label="consensus (median log2 FC)", zorder=0)
            axes[0].set_ylabel("CTCF\nfold change")
            axes[0].legend(fontsize=6, ncol=3, loc="upper right", frameon=False)

            for i, (name, table) in enumerate(peaks.items()):
                sub = table.loc[(table.chrom == chrom) & (table.start < end) & (table.end > start)]
                for s, e in zip(sub.start, sub.end):
                    xs = np.sort(to_offsets(np.array([max(s, start), min(e, end) - 1]), tss, strand))
                    axes[1].plot(xs, [i, i], lw=5, color=EXPERIMENT_COLORS[name], solid_capstyle="butt")
            support = cf.support_profile(peaks, chrom, start, end)
            axes[1].step(x[order], support[order] - 0.5, where="mid", color=INK, lw=0.8)
            axes[1].set_yticks(range(len(peaks)))
            axes[1].set_yticklabels(list(peaks), fontsize=6)
            axes[1].set_ylabel("peaks and\nbase support")
            axes[1].set_ylim(-0.8, len(peaks) - 0.2)

            for name, track in other.items():
                values = track.values(chrom, start, end) if chrom in track.chroms else np.full(end - start, np.nan)
                axes[2].plot(x[order], values[order], lw=0.9, label=name)
                if np.isfinite(values).any():
                    k = int(np.nanargmax(values))
                    maxima[f"max_fc_{name}"], maxima[f"max_offset_{name}"] = float(values[k]), int(x[k])
            axes[2].set_ylabel("cohesin\nfold change")
            axes[2].legend(fontsize=6, ncol=2, loc="upper right", frameon=False)

            entries = ccre.entries(chrom, start, end)
            for e in entries.itertuples():
                xs = np.sort(to_offsets(np.array([max(e.chromStart, start), min(e.chromEnd, end) - 1]), tss, strand))
                z = e.CTCF_Z_score
                axes[3].add_patch(plt.Rectangle((xs[0], 3.75), xs[1] - xs[0], 0.5,
                                                color=plt.cm.Purples(min(max(z, 0) / 4, 1.0)), lw=0))
                axes[3].text(xs.mean(), 4.0, f"{e.cCRE_class} Z{z:.1f}", ha="center", va="center", fontsize=5)
            local_motifs = called.loc[(called.chrom == chrom) & (called.genome_start0 < end)
                                      & (called.genome_end0 > start)].copy()
            local_motifs["mid"] = to_offsets(((local_motifs.genome_start0 + local_motifs.genome_end0) // 2).to_numpy(),
                                             tss, strand)
            used = []                                       # stagger labels so several motifs stay readable
            for m in local_motifs.sort_values("mid").itertuples():
                points_right = (m.strand == "+") == (strand == "+")
                level = 0
                while any(abs(m.mid - u) < 150 and l == level for u, l in used):
                    level += 1
                used.append((m.mid, level))
                y = 2.95 + 0.22 * level
                axes[3].annotate("", xy=(m.mid + (60 if points_right else -60), y), xytext=(m.mid, y),
                                 arrowprops=dict(arrowstyle="-|>", color="#b8860b", lw=1.2))
                axes[3].text(m.mid, y + 0.07, m.motif_id, fontsize=5, ha="center", color="#b8860b")
            for j, r in enumerate(own.itertuples()):
                foot = cf.zero_based(min(r.spacer_start, r.pam_start), max(r.spacer_end, r.pam_end))
                xs = np.sort(to_offsets(np.array([foot[0], foot[1] - 1]), tss, strand))
                y = 2.2 - 0.6 * j
                axes[3].add_patch(plt.Rectangle((xs[0], y - 0.16), xs[1] - xs[0], 0.32,
                                                color=GUIDE_COLORS[r.guide], lw=0))
                row = gf.loc[gf.guide_id == r.guide_id].iloc[0]
                axes[3].text(xs[1] + 18, y, f"{r.guide}  KD {r.kd:+.2f}  CTCF log2FC {row.ctcf_log2fc_consensus_fp:+.2f}"
                             f"  spacer in peak {int(row.n_experiments_over_spacer)}/5", fontsize=6, va="center")
            axes[3].axvline(0, color=INK, lw=0.8, ls="--")
            axes[3].set(ylim=(-0.4, 4.4), yticks=[], xlabel="offset from the design TSS (bp, downstream +)",
                        ylabel="guides, cCRE,\nmotifs")
            axes[3].set_xlim(*MAP_RANGE)
            fig.suptitle(f"{gene} ({chrom}, {strand} strand) — CTCF, cohesin and motif context under the 01.6 map",
                         fontsize=10)
            path = run.dir / f"ctcf_tracks_{gene}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)

            # wide view: regions above the TSS marks; neighbours placed from the median TSS, the rule of "between"
            wstart, wend = offsets_to_genome(tss, strand, -WIDE, WIDE)
            near = cons.loc[(cons.chrom == chrom) & (cons.end > wstart) & (cons.start < wend)]   # the +-100 kb count
            median_kb = float(to_offsets(np.array([int(round(median_tss[gene])) - 1]), tss, strand)[0]) / 1000
            own_n = neighbours.loc[(neighbours.target == gene) & neighbours.neighbour.isin(tested)].sort_values("distance_kb")
            positions = median_kb + np.where(own_n.side == "downstream", 1, -1) * own_n.distance_kb.to_numpy()
            assert np.allclose(np.abs(positions), own_n.distance_from_design_tss_kb, atol=0.01), gene
            reach = max([WIDE / 1000, abs(median_kb) + 2] + [abs(u) + 6 for u in positions])
            fig, ax = plt.subplots(figsize=(11, 3.4), layout="constrained")
            ax.plot([0, 0], [-0.95, 0.62], color=INK, lw=0.9, ls="--", zorder=1)
            if abs(median_kb) >= 0.05:
                ax.plot([median_kb, median_kb], [-0.95, 0.62], color="#7b3294", lw=0.9, ls=":", zorder=1)
            vstart, vend = offsets_to_genome(tss, strand, -int(reach * 1000), int(reach * 1000))
            shown = cons.loc[(cons.chrom == chrom) & (cons.end > vstart) & (cons.start < vend)]
            for r in shown.itertuples():
                xs = np.sort(to_offsets(np.array([r.start, r.end]), tss, strand)) / 1000
                width = max(xs[1] - xs[0], 0.5 * reach / 100)
                ax.add_patch(plt.Rectangle((xs.mean() - width / 2, 0.72), width, 0.36,
                                           color="#2b5c8a" if r.cohesin else "#9ecae1", lw=0, zorder=3))
            placed = []                                     # stagger labels that would collide
            for x_n, r in zip(positions, own_n.itertuples()):
                level = 0
                while any(abs(x_n - u) < 0.11 * reach and l == level for u, l in placed):
                    level += 1
                placed.append((x_n, level))
                ax.plot([x_n], [0.42], "v", color="#7b3294", ms=7, zorder=4)
                ax.text(x_n, 0.25 - 0.36 * level, f"{r.neighbour}\n{r.ctcf_between} / {r.ctcf_between_design_tss}",
                        fontsize=5.5, ha="center", va="top")
            ax.set(xlim=(-reach, reach), ylim=(-0.95, 1.55), yticks=[],
                   xlabel="distance from the design TSS (kb, downstream +); under each neighbour: CTCF regions between, "
                          "counted from the median TSS / from the design TSS")
            ax.legend(handles=[Line2D([], [], color="#2b5c8a", lw=6, label="CTCF region (support >= 2) with cohesin"),
                               Line2D([], [], color="#9ecae1", lw=6, label="CTCF region, no cohesin"),
                               Line2D([], [], color="#7b3294", marker="v", ls="", label="tested neighbour"),
                               Line2D([], [], color=INK, ls="--", lw=0.9, label="design TSS"),
                               Line2D([], [], color="#7b3294", ls=":", lw=0.9,
                                      label="median TSS (\"between\" counted from here)")],
                      fontsize=6, ncol=5, loc="upper right", frameon=False)
            fig.suptitle(f"{gene} — CTCF regions and the tested neighbours (median TSS {median_kb:+.1f} kb from the "
                         f"design TSS; {len(own_n)} tested neighbours within 100 kb of it)", fontsize=9)
            path = run.dir / f"ctcf_wide_{gene}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)

            rows.append(dict(gene=gene, chrom=chrom, design_tss=tss, strand=strand,
                             peaks_in_map=int(sum(len(t.loc[(t.chrom == chrom) & (t.start < end) & (t.end > start)])
                                                  for t in peaks.values())),
                             max_support_in_map=int(support.max()),
                             called_motifs_in_map=int(len(called.loc[(called.chrom == chrom)
                                                                     & (called.genome_start0 < end)
                                                                     & (called.genome_end0 > start)])),
                             median_tss_offset_bp=int(round(median_kb * 1000)), **maxima,
                             consensus_regions_wide=int(len(near)),
                             tested_neighbours=int(len(own_n))))
            print(f"{gene}: peaks in map {rows[-1]['peaks_in_map']}, max support {rows[-1]['max_support_in_map']}, "
                  f"called motifs {rows[-1]['called_motifs_in_map']}, wide regions {rows[-1]['consensus_regions_wide']}; "
                  f"{time.time() - t0:.0f}s", flush=True)

        table = pd.DataFrame(rows)
        table.to_csv(run.dir / "map_summary.csv", index=False)
        write_json(run.dir / "readme.json", dict(
            figures="ctcf_tracks_<gene>.png goes under gene_map_<gene>.png of the 01.6 run, same x range; "
                    "ctcf_wide_<gene>.png is the +-100 kb view",
            genes=len(genes), map_range=MAP_RANGE, wide_window=WIDE))
        run.finish(dict(genes=len(genes)))


if __name__ == "__main__":
    main()
