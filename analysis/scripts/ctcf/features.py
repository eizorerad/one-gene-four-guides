#!/usr/bin/env python3
"""CTCF task, question A (decision 300 §3-§4): where CTCF, cohesin and Hi-C calls lie relative to the guides, the targets,
the targets' neighbours and every gene's promoter. Annotation only: no outcome is read here.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/features.py           # inside a Slurm job (features.sbatch)

Definitions follow **decision 300 as amended by consultation 301**: peak support is counted **per base**
(`ctcf_features.coverage_regions`), never inherited by a merged union; neighbourhood membership and interval endpoints
use the **median transcript TSS** of both genes (01.6b's rule), with the design TSS kept as a named sensitivity; motif
calls require **BH q < 0.05** within the scanned set; missing bigWig coverage is missing, not zero.

Outputs (run `<UTC>_ct_features`):
* `guide_ctcf_features.csv` (64): CTCF fold change per experiment and consensus over the footprint and ±200 bp, ±1 kb,
  ±5 kb of the cut; spacer/PAM overlap per experiment and consensus; nearest consensus peak; RAD21/SMC3 signal and peaks;
  K562 cCRE class, CTCF Z and the CTCF-bound flag; CTCF motif instances over the footprint with orientation.
* `gene_ctcf_features.csv` (16): the same windows around the design TSS; consensus peaks within ±1 / ±5 kb; Hi-C loop
  anchors within ±5 kb; the called domain containing the TSS.
* `neighbour_ctcf.csv`: every gene with its median GENCODE v32 TSS within ±100 kb of a target's (01.6b's rule), with the
  consensus peaks between the target's design TSS and the neighbour's TSS (count, support, cohesin, signal, motif
  orientation), called domain edges between them and whether one domain holds both, in three Hi-C call sets.
* `universe_promoter_ctcf.csv.gz`: for every gene of the count matrix with a GENCODE TSS — CTCF-bound promoter (consensus
  peak over TSS ±1 kb; any / ≥2 / ≥3 / EGM), consensus CTCF signal (TSS ±500), the ChIP-defined set flag (peak within
  ±2 kb), cohesin, promoter GC and CpG o/e (TSS ±500), DNase (TSS ±500), H3K4me3 and H3K27ac (TSS ±1 kb), TSS count,
  gene length — the covariates of D's matching.
* `consensus_ctcf_regions.csv.gz` (genome-wide base-level support regions with min/max support, contributing
  experiments, strongest peak signal and summit, cohesin and motif support), `motif_hits.csv` (FIMO, CTCF models, over
  regions within ±100 kb of each target and the 01.6 map windows, with BH q), `nb10_check.csv` (the gate below).

**Gate:** EPB41L2's four guides overlap the BPJ and EGM peaks with 20/20 spacer and 23/23 footprint bases and no other
experiment; no other guide overlaps a CTCF peak — notebook 10's `k562_guide_peak_overlaps.csv` (CTCF rows), exactly.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ctcf_features as cf
from ogfg import guide_context as gc
from ogfg.guide_context import benjamini_hochberg
from ogfg.bigwig import BigFile
from ogfg.run_record import RunRecord, write_json
from ogfg.sequence_scan import gencode_tss, read_2bit

RAW_CT = "data/raw/ctcf_k562"
REG = "data/raw/regulatory_k562"
NB016 = "results/runs/20260929T215332Z_notebook01_6"
NB10_BINDING = "results/runs/20260930T182440Z_nb10_binding"
NB10_MOTIFS = "results/runs/20260930T182114Z_nb10_motifs"
GTF = "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz"
GENOME = "data/raw/genome_hg38/hg38.2bit"
GENES_ALL = "data/interim/K562_Day14_CRISPRi/genes_all.csv"
CELLS = "data/interim/K562_Day14_CRISPRi/cells.csv"
FIMO = Path(os.environ.get("FIMO_BIN", "fimo"))
JASPAR = "cache/tf_motifs_v1/raw/jaspar2026_vertebrates.meme"
HOCOMOCO = "cache/tf_motifs_v1/raw/hocomoco14_core.meme"
MOTIF_SHA256 = {JASPAR: "ae4f77a17256c7b8b7b73402810c1ecf4fc411e9ad7832cdc87d586dee9a4a15",
                HOCOMOCO: "852c05f10240c510ed49a31fef643e7aeed20b672861fb253ab1815cc2fb0326"}
CTCF_MODELS = {JASPAR: ["MA0139.2", "MA1929.2", "MA1930.2"], HOCOMOCO: ["CTCF.H14CORE.0.P.B"]}
ORIENTATION_MODEL = "MA0139.2"
MOTIF_P = 1e-4
MOTIF_Q = 0.05          # a motif call needs BH q < 0.05 within the scanned set (consultation 301)

CTCF_PEAKS = {"AKO": "ENCFF769AUF", "BPJ": "ENCFF792OOT", "EGM": "ENCFF901CBP", "DWE": "ENCFF778KEG", "DMA": "ENCFF871HJT"}
CTCF_SIGNAL = {"AKO": "ENCFF979PWH", "BPJ": "ENCFF736UDR", "EGM": "ENCFF682MFJ", "DWE": "ENCFF534ITO", "DMA": "ENCFF110AJS"}
RAD21_PEAKS = {"BKV": "ENCFF960TEU", "FAD": "ENCFF872XHJ", "XQI": "ENCFF439DYW", "KXD": "ENCFF057JFH"}
SMC3_PEAKS = {"EGW": "ENCFF289LLT"}
OTHER_SIGNAL = {"RAD21": f"{RAW_CT}/ENCFF652NKM.bigWig", "SMC3": f"{RAW_CT}/ENCFF469OWD.bigWig",
                "DNase": f"{REG}/ENCFF414OGC.bigWig", "H3K4me3": f"{REG}/ENCFF806YEZ.bigWig",
                "H3K27ac": f"{REG}/ENCFF849TDM.bigWig"}
HIC_DOMAINS = {"insitu2022": "ENCFF271SAF", "insitu2021": "ENCFF173VDJ", "intact": "ENCFF126GED"}
HIC_LOOPS = {"insitu2022": "ENCFF693XIL", "insitu2021": "ENCFF134HIZ", "intact": "ENCFF256ZMD"}
GUIDE_WINDOWS = {"fp": None, "200": 200, "1k": 1000, "5k": 5000}
NEIGHBOUR_WINDOW = 100_000
MAP_RANGE = (-500, 700)          # the 01.6 map's x range, offsets from the design TSS (downstream +)
PRIMARY_SUPPORT = 2


def fc_windows(tracks, chrom, centre0, prefix, footprint=None):
    """Per-experiment mean FC and the consensus log2 over windows around a 0-based centre."""
    out = {}
    for label, half in GUIDE_WINDOWS.items():
        if half is None:
            if footprint is None:
                continue
            start, end = footprint
        else:
            start, end = centre0 - half, centre0 + half + 1
        means = {name: cf.window_mean_0(track, chrom, start, end) for name, track in tracks.items()}
        for name, value in means.items():
            out[f"{prefix}_fc_{name}_{label}"] = value
        out[f"{prefix}_log2fc_consensus_{label}"] = cf.consensus_log2(list(means.values()))
    return out


def motif_widths(meme: str, models: list[str]) -> dict:
    """Width of each named motif, from the MEME file's letter-probability header."""
    widths, current = {}, None
    for line in (ROOT / meme).read_text().splitlines():
        if line.startswith("MOTIF "):
            current = line.split()[1]
        elif line.startswith("letter-probability matrix") and current in models:
            tokens = line.replace("=", "= ").split()        # handles both "w=19" and "w= 19"
            widths[current] = int(tokens[tokens.index("w=") + 1])
    return widths


def tested_positions(sequences: dict, widths: dict) -> int:
    """Positions FIMO actually tested: both strands of every window, for every motif."""
    return int(sum(max(len(seq) - w + 1, 0) * 2 for seq in sequences.values() for w in widths.values()))


def bh_over_family(p_values: np.ndarray, n_tested: int) -> np.ndarray:
    """Benjamini-Hochberg q over the whole tested family, from the retained tail alone.

    FIMO's `--text` mode reports only hits at p <= the threshold and computes no q-value, so BH must use the real
    number of tested positions as m: every unreported position has a larger p and therefore a later rank
    (consultation 303). Applying BH to the retained list alone would divide by 45 instead of ~10^5."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranks = np.arange(1, len(p_values) + 1)
    q_sorted = np.minimum.accumulate((p_values[order] * n_tested / ranks)[::-1])[::-1]
    out = np.empty(len(p_values))
    out[order] = np.minimum(q_sorted, 1.0)
    return out


def run_fimo(fasta: Path, meme: str, models: list[str], background: Path) -> pd.DataFrame:
    command = [str(FIMO), "--text", "--thresh", str(MOTIF_P), "--bfile", str(background)]
    for m in models:
        command += ["--motif", m]
    result = subprocess.run(command + [str(ROOT / meme), str(fasta)], capture_output=True, text=True, check=True)
    rows = [line.split("\t") for line in result.stdout.splitlines() if line and not line.startswith(("motif_id", "#"))]
    table = pd.DataFrame(rows, columns=["motif_id", "motif_alt_id", "sequence_name", "start", "stop", "strand", "score",
                                        "p_value", "q_value", "matched_sequence"])
    for c in ["start", "stop"]:
        table[c] = table[c].astype(int)
    for c in ["score", "p_value"]:
        table[c] = table[c].astype(float)
    return table


def main():
    inputs = [f"{RAW_CT}/{a}.bed.gz" for a in [*CTCF_PEAKS.values(), *RAD21_PEAKS.values(), *SMC3_PEAKS.values()]]
    inputs += [f"{RAW_CT}/{a}.bigWig" for a in CTCF_SIGNAL.values()] + list(OTHER_SIGNAL.values())
    inputs += [f"{RAW_CT}/{a}.bedpe.gz" for a in [*HIC_DOMAINS.values(), *HIC_LOOPS.values()]]
    inputs += [f"{REG}/encodeCcreK562.bb", f"{NB016}/guide_features.csv", f"{NB10_BINDING}/k562_guide_peak_overlaps.csv",
               f"{NB10_MOTIFS}/background.txt", GTF, GENOME, GENES_ALL, CELLS, JASPAR, HOCOMOCO]
    sources = ["scripts/ctcf/features.py", "src/ogfg/ctcf_features.py", "src/ogfg/guide_context.py", "src/ogfg/bigwig.py",
               "src/ogfg/sequence_scan.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py", "config/ctcf_sources_v1.json"]
    parameters = dict(primary_support=PRIMARY_SUPPORT, guide_windows=GUIDE_WINDOWS, neighbour_window=NEIGHBOUR_WINDOW,
                      motif_p=MOTIF_P, motif_q=MOTIF_Q, ctcf_models=CTCF_MODELS, orientation_model=ORIENTATION_MODEL, map_range=MAP_RANGE,
                      fimo=str(FIMO), decision="docs/decisions/300-ctcf-plan.md")
    with RunRecord("ct_features", inputs, sources, parameters, seconds=3 * 3600) as run:
        t0 = time.time()
        from ogfg.manifest import sha256_file
        for path, digest in MOTIF_SHA256.items():
            assert sha256_file(ROOT / path) == digest, path

        # ---------------------------------------------------------------- peaks, consensus, cohesin
        ctcf_peaks = {k: cf.read_narrowpeak(ROOT / RAW_CT / f"{a}.bed.gz") for k, a in CTCF_PEAKS.items()}
        rad21 = {k: cf.read_narrowpeak(ROOT / RAW_CT / f"{a}.bed.gz") for k, a in RAD21_PEAKS.items()}
        smc3 = cf.read_narrowpeak(ROOT / RAW_CT / f"{SMC3_PEAKS['EGW']}.bed.gz")
        # Base-level support (decision 300, Amendment 1): a region is a maximal run of bases covered by >= k experiments.
        # Each k is computed separately: a run built at k = 1 has flanks covered by one experiment, so filtering it by
        # its minimum support would not give the k = 2 regions (it gives 6 instead of ~54,000).
        all_peaks = pd.concat(ctcf_peaks.values(), ignore_index=True)

        def annotate(regions):
            regions = regions.sort_values(["chrom", "start"], ignore_index=True)
            strongest = np.full(len(regions), -np.inf)
            summits = ((regions.start + regions.end) // 2).to_numpy().astype(np.int64)   # fallback: the midpoint
            for chrom, region_group in regions.groupby("chrom", sort=False):
                sub = all_peaks.loc[all_peaks.chrom == chrom]
                if sub.empty:
                    continue
                r_start, r_end = region_group.start.to_numpy(), region_group.end.to_numpy()
                base = region_group.index.to_numpy()
                # regions are disjoint and sorted: each peak covers a contiguous block of them
                first = np.searchsorted(r_end, sub.start.to_numpy(), side="right")
                last = np.searchsorted(r_start, sub.end.to_numpy(), side="left")
                for lo, hi, signal, summit in zip(first, last, sub.signal.to_numpy(), sub.summit.to_numpy()):
                    for k in range(lo, hi):
                        if signal > strongest[base[k]]:
                            strongest[base[k]] = signal
                            if r_start[k] <= summit < r_end[k]:
                                summits[base[k]] = summit
            regions = regions.assign(max_signal=strongest, summit=summits)
            rad21_hits = np.zeros(len(regions), dtype=int)
            for table in rad21.values():
                rad21_hits += cf.any_overlap(regions.chrom, regions.start, regions.end, table)
            smc3_hit = cf.any_overlap(regions.chrom, regions.start, regions.end, smc3)
            return regions.assign(rad21_sets=rad21_hits, smc3=smc3_hit, cohesin=(rad21_hits >= 2) | smc3_hit,
                                  support=regions.min_support)

        cons = annotate(cf.coverage_regions(ctcf_peaks, min_support=1))            # any experiment
        primary = annotate(cf.coverage_regions(ctcf_peaks, min_support=PRIMARY_SUPPORT))
        support3 = annotate(cf.coverage_regions(ctcf_peaks, min_support=3))
        egm_only = annotate(cf.merge_own(ctcf_peaks["EGM"]).assign(min_support=1, max_support=1, experiments="EGM"))
        print(f"support>=1 regions: {len(cons):,}; support>=2: {len(primary):,}; support>=3: {len(support3):,}; "
              f"EGM-only: {len(egm_only):,}; {time.time() - t0:.0f}s", flush=True)

        ctcf_tracks = {k: BigFile(ROOT / RAW_CT / f"{a}.bigWig") for k, a in CTCF_SIGNAL.items()}
        other = {k: BigFile(ROOT / p) for k, p in OTHER_SIGNAL.items()}
        ccre = BigFile(ROOT / REG / "encodeCcreK562.bb")
        domains = {k: cf.read_bedpe(ROOT / RAW_CT / f"{a}.bedpe.gz") for k, a in HIC_DOMAINS.items()}
        loops = {k: cf.read_bedpe(ROOT / RAW_CT / f"{a}.bedpe.gz") for k, a in HIC_LOOPS.items()}

        # ---------------------------------------------------------------- guides and targets
        guides = pd.read_csv(ROOT / NB016 / "guide_features.csv")
        guides = guides.loc[:, ~guides.columns.duplicated()]
        for r in guides.itertuples():
            assert gc.offset_from_tss(r.crispick_cut_position, r.target_strand, r.crispick_tss) == r.offset, r.guide_id
        tss = gencode_tss(ROOT / GTF).replace({"gene": {"HSPB11": "IFT25"}})
        tss_by_gene = tss.groupby("gene").agg(chrom=("chrom", "first"), tss=("tss", "median"), strand=("strand", "first"),
                                              n_tss=("tss", "nunique"))
        chroms = sorted(set(tss_by_gene.chrom) | set(guides.chrom))
        genome = read_2bit(ROOT / GENOME, [c for c in chroms if c.startswith("chr") and "_" not in c])

        # FIMO over consensus peaks (any support) within ±100 kb of each target and over the 01.6 map windows.
        targets = guides.groupby("gene").agg(chrom=("chrom", "first"), tss=("crispick_tss", "first"),
                                             strand=("target_strand", "first")).sort_index()
        regions = []
        for gene, t in targets.iterrows():
            near = cons.loc[(cons.chrom == t.chrom) & (cons.end > t.tss - NEIGHBOUR_WINDOW)
                            & (cons.start < t.tss + NEIGHBOUR_WINDOW)]
            regions += [(f"peak|{c}|{s}|{e}", c, s, e) for c, s, e in zip(near.chrom, near.start, near.end)]
            lo, hi = (t.tss - 1 + MAP_RANGE[0], t.tss - 1 + MAP_RANGE[1]) if t.strand == "+" else \
                     (t.tss - 1 - MAP_RANGE[1], t.tss - 1 - MAP_RANGE[0])
            regions.append((f"map|{gene}|{lo}|{hi + 1}", t.chrom, lo, hi + 1))
        regions = list(dict.fromkeys(regions))
        letters = np.array(list("ACGTN"))
        with tempfile.TemporaryDirectory() as tmp:
            fasta, background = Path(tmp) / "regions.fa", Path(tmp) / "background.txt"
            seqs = {name: "".join(letters[genome[c][s:e]]) for name, c, s, e in regions}
            fasta.write_text("".join(f">{n}\n{q}\n" for n, q in seqs.items()))
            joined = "".join(seqs.values())
            counts = {b: joined.count(b) for b in "ACGT"}
            at = (counts["A"] + counts["T"]) / 2 / sum(counts.values())
            gcf = (counts["C"] + counts["G"]) / 2 / sum(counts.values())
            background.write_text(f"# order-0, strand-symmetric, from the scanned regions\nA {at:.6f}\nC {gcf:.6f}\nG {gcf:.6f}\nT {at:.6f}\n")
            hits = pd.concat([run_fimo(fasta, meme, models, background).assign(collection=Path(meme).stem)
                              for meme, models in CTCF_MODELS.items()], ignore_index=True)
        # BH over the positions FIMO actually tested, not over the retained hits (consultation 303).
        hits["q_bh"] = np.nan
        tested = {}
        for meme, models in CTCF_MODELS.items():
            collection = Path(meme).stem
            tested[collection] = tested_positions(seqs, motif_widths(meme, models))
            group = hits.loc[hits.collection == collection]
            if len(group):
                hits.loc[group.index, "q_bh"] = bh_over_family(group.p_value.to_numpy(), tested[collection])
        print(f"motif family sizes (tested positions): {tested}", flush=True)
        parts = hits.sequence_name.str.split("|", expand=True)
        hits = hits.assign(kind=parts[0], region_chrom=np.where(parts[0] == "peak", parts[1], None),
                           region_start=parts[2].astype(int))
        region_chrom = {name: c for name, c, s, e in regions}
        hits["chrom"] = hits.sequence_name.map(region_chrom)
        hits["genome_start0"] = hits.region_start + hits.start - 1
        hits["genome_end0"] = hits.region_start + hits.stop
        hits = hits.drop(columns=["region_chrom"])
        print(f"FIMO: {len(hits):,} CTCF-model hits (q<0.05: {int((hits.q_bh < 0.05).sum()):,}) at p <= {MOTIF_P} in {len(regions)} regions; {time.time() - t0:.0f}s", flush=True)

        def best_orientation(chrom, start, end):
            """Strand of the best MA0139.2 instance with BH q < 0.05 inside a region (None if there is none)."""
            sub = hits.loc[(hits.chrom == chrom) & (hits.motif_id == ORIENTATION_MODEL) & (hits.q_bh < MOTIF_Q)
                           & (hits.genome_start0 >= start) & (hits.genome_end0 <= end)]
            if sub.empty:
                return None, np.nan
            best = sub.loc[sub.p_value.idxmin()]
            return best.strand, float(best.p_value)

        guide_rows = []
        for r in guides.itertuples():
            foot = cf.zero_based(min(r.spacer_start, r.pam_start), max(r.spacer_end, r.pam_end))
            spacer = cf.zero_based(r.spacer_start, r.spacer_end)
            pam = cf.zero_based(r.pam_start, r.pam_end)
            cut0 = int(r.crispick_cut_position) - 1
            row = {"gene": r.gene, "guide": r.guide, "guide_id": r.guide_id, "chrom": r.chrom, "cut_position": r.crispick_cut_position,
                   "offset": r.offset, "protospacer_strand": r.strand, "gene_strand": r.target_strand, "kd": r.kd}
            row.update(fc_windows(ctcf_tracks, r.chrom, cut0, "ctcf", foot))
            for name in ("RAD21", "SMC3"):
                row[f"{name.lower()}_fc_fp"] = cf.window_mean_0(other[name], r.chrom, *foot)
                row[f"{name.lower()}_fc_200"] = cf.window_mean_0(other[name], r.chrom, cut0 - 200, cut0 + 201)
            for name, table in ctcf_peaks.items():
                row[f"spacer_bp_{name}"] = cf.overlap_bp(table, r.chrom, *spacer)
                row[f"footprint_bp_{name}"] = cf.overlap_bp(table, r.chrom, *foot)
            row["spacer_bp_consensus"] = cf.overlap_bp(primary, r.chrom, *spacer)
            row["pam_bp_consensus"] = cf.overlap_bp(primary, r.chrom, *pam)
            row["n_experiments_over_spacer"] = sum(row[f"spacer_bp_{n}"] > 0 for n in ctcf_peaks)
            for label, table in [("consensus", primary), ("any", cons)]:
                near = cf.nearest_interval(table, r.chrom, cut0, r.target_strand)
                row[f"nearest_{label}_distance"] = near["distance"]
                if near["index"] is not None:
                    p = table.loc[near["index"]]
                    row[f"nearest_{label}_support"], row[f"nearest_{label}_signal"] = int(p.support), float(p.max_signal)
                    row[f"nearest_{label}_cohesin"] = bool(p.cohesin)
            row["rad21_peak_sets_over_footprint"] = sum(cf.overlap_bp(t, r.chrom, *foot) > 0 for t in rad21.values())
            row["smc3_peak_over_footprint"] = cf.overlap_bp(smc3, r.chrom, *foot) > 0
            entries = ccre.entries(r.chrom, cut0, cut0 + 1)
            row["ccre_class"] = entries.cCRE_class.iloc[0] if len(entries) else "none"
            row["ccre_ctcf_z"] = float(entries.CTCF_Z_score.iloc[0]) if len(entries) else np.nan
            row["ccre_ctcf_bound"] = bool(len(entries) and entries.CTCF_Z_score.iloc[0] > 1.64)
            local = hits.loc[(hits.chrom == r.chrom) & (hits.genome_start0 < foot[1] + 5000)
                             & (hits.genome_end0 > foot[0] - 5000)]
            over = local.loc[(local.genome_start0 < foot[1]) & (local.genome_end0 > foot[0])]
            called = over.loc[over.q_bh < MOTIF_Q]
            row["motif_hits_over_footprint"] = len(over)                      # p <= 1e-4 screen
            row["motif_called_over_footprint"] = len(called)                  # BH q < 0.05: the B1-motif feature
            row["motif_best_p_over_footprint"] = float(over.p_value.min()) if len(over) else np.nan
            row["motif_best_q_over_footprint"] = float(over.q_bh.min()) if len(over) else np.nan
            row["motif_models_over_footprint"] = ";".join(sorted(set(over.motif_id))) if len(over) else ""
            near_called = local.loc[local.q_bh < MOTIF_Q]
            if len(near_called):                                              # signed distance to the nearest called motif
                mid = ((near_called.genome_start0 + near_called.genome_end0) // 2).to_numpy()
                j = int(np.argmin(np.abs(mid - cut0)))
                row["motif_distance_to_cut"] = cf.signed_distance(int(mid[j]), cut0, r.target_strand)
            else:
                row["motif_distance_to_cut"] = np.nan
            if len(called):
                best = called.loc[called.p_value.idxmin()]
                row["motif_strand_vs_gene"] = cf.relative_strand(best.strand, r.target_strand)
                row["motif_strand_vs_protospacer"] = cf.relative_strand(best.strand, r.strand)
            guide_rows.append(row)
        guide_table = pd.DataFrame(guide_rows)

        # Gate against notebook 10.
        nb10 = pd.read_csv(ROOT / NB10_BINDING / "k562_guide_peak_overlaps.csv")
        nb10 = nb10.loc[nb10.tf_symbol == "CTCF"]
        name_of = {v: k for k, v in CTCF_PEAKS.items()}
        expected = {(g, name_of[f]): (s, p) for g, f, s, p in zip(nb10.guide_id, nb10.file_accession,
                                                                     nb10.overlap_spacer_bp, nb10.overlap_pam_inclusive_bp)}
        check = []
        for r in guide_table.itertuples():
            for name in CTCF_PEAKS:
                s, p = getattr(r, f"spacer_bp_{name}"), getattr(r, f"footprint_bp_{name}")
                want = expected.get((r.guide_id, name), (0, 0))
                check.append(dict(guide_id=r.guide_id, experiment=name, spacer_bp=s, footprint_bp=p,
                                  nb10_spacer_bp=want[0], nb10_footprint_bp=want[1], equal=(s, p) == tuple(want)))
        check = pd.DataFrame(check)
        check.to_csv(run.dir / "nb10_check.csv", index=False)
        epb = guide_table.loc[guide_table.gene == "EPB41L2"]
        gate = bool(check.equal.all() and (epb.spacer_bp_BPJ == 20).all() and (epb.spacer_bp_EGM == 20).all()
                    and (epb.footprint_bp_BPJ == 23).all() and (epb.footprint_bp_EGM == 23).all()
                    and (guide_table.loc[guide_table.gene != "EPB41L2", [f"spacer_bp_{n}" for n in CTCF_PEAKS]] == 0).all().all())
        print(f"gate against notebook 10: {'PASSED' if gate else 'FAILED'}", flush=True)
        if not gate:
            raise AssertionError("CTCF overlaps differ from notebook 10; see nb10_check.csv")

        gene_rows = []
        for gene, t in targets.iterrows():
            t0b = int(t.tss) - 1
            row = {"gene": gene, "chrom": t.chrom, "design_tss": int(t.tss), "strand": t.strand}
            row.update({k.replace("ctcf_", "ctcf_tss_"): v for k, v in fc_windows(ctcf_tracks, t.chrom, t0b, "ctcf").items()})
            for name in ("RAD21", "SMC3", "DNase", "H3K4me3", "H3K27ac"):
                row[f"{name.lower()}_tss_1k"] = cf.window_mean_0(other[name], t.chrom, t0b - 1000, t0b + 1001)
            for half in (1000, 5000):
                win = primary.loc[(primary.chrom == t.chrom) & (primary.end > t0b - half) & (primary.start < t0b + half + 1)]
                row[f"consensus_peaks_tss_{half // 1000}k"] = len(win)
                row[f"consensus_peaks_tss_{half // 1000}k_cohesin"] = int(win.cohesin.sum())
            near = cf.nearest_interval(primary, t.chrom, t0b, t.strand)
            row["nearest_consensus_distance_tss"] = near["distance"]
            for k in HIC_LOOPS:
                row[f"loop_anchors_tss_5k_{k}"] = cf.loop_anchors(loops[k], t.chrom, t0b - 5000, t0b + 5001)
            for k in HIC_DOMAINS:
                d = domains[k].loc[(domains[k].chrom1 == t.chrom) & (domains[k].x1 <= t0b) & (domains[k].x2 > t0b)]
                row[f"domain_size_kb_{k}"] = float((d.x2 - d.x1).min() / 1000) if len(d) else np.nan
            gene_rows.append(row)
        gene_table = pd.DataFrame(gene_rows)

        # ---------------------------------------------------------------- neighbours
        library = set(pd.read_csv(ROOT / CELLS, usecols=["target", "is_control"]).query("~is_control").target)
        neighbour_rows = []
        for gene, t in targets.iterrows():
            chrom, position = tss_by_gene.loc[gene, ["chrom", "tss"]]
            near = tss_by_gene.loc[(tss_by_gene.chrom == chrom) & ((tss_by_gene.tss - position).abs() <= NEIGHBOUR_WINDOW)]
            for u, n in near.drop(index=gene).iterrows():
                # 01.6b's rule: median transcript TSS for BOTH genes (consultation 301); design TSS is a sensitivity.
                a, b = int(round(position)) - 1, int(round(n.tss)) - 1
                a_design = int(t.tss) - 1
                sites = cf.between(primary, chrom, a, b)
                sites_any = cf.between(cons, chrom, a, b)
                toward_target = toward_neighbour = unoriented = 0
                for s in sites.itertuples():
                    strand, _ = best_orientation(chrom, s.start, s.end)
                    if strand is None:
                        unoriented += 1
                    elif cf.motif_points_toward(strand, s.summit, a) == "target":
                        toward_target += 1
                    else:
                        toward_neighbour += 1
                row = {"target": gene, "neighbour": u, "neighbour_strand": n.strand,
                       "distance_kb": abs(n.tss - position) / 1000,
                       "distance_from_design_tss_kb": abs(b - a_design) / 1000,
                       "ctcf_between_design_tss": len(cf.between(primary, chrom, a_design, b)),
                       "side": "downstream" if cf.signed_distance(b, a, t.strand) > 0 else "upstream",
                       "library_target": u in library,
                       "ctcf_between": len(sites), "ctcf_between_any": len(sites_any),
                       "ctcf_between_ge3": len(cf.between(support3, chrom, a, b)), "ctcf_between_egm": len(cf.between(egm_only, chrom, a, b)),
                       "ctcf_cohesin_between": int(sites.cohesin.sum()), "ctcf_between_signal_sum": float(sites.max_signal.sum()),
                       "motif_toward_target": toward_target, "motif_toward_neighbour": toward_neighbour,
                       "motif_unoriented": unoriented, "both_orientations": bool(toward_target and toward_neighbour)}
                for k in HIC_DOMAINS:
                    row[f"domain_edges_between_{k}"] = cf.domain_edges_between(domains[k], chrom, a, b)
                    row[f"same_domain_{k}"] = cf.same_domain(domains[k], chrom, a, b)
                neighbour_rows.append(row)
        neighbour_table = pd.DataFrame(neighbour_rows).sort_values(["target", "distance_kb"], ignore_index=True)
        print(f"neighbour pairs: {len(neighbour_table)}; {time.time() - t0:.0f}s", flush=True)

        # ---------------------------------------------------------------- every promoter of the count matrix
        matrix_genes = set(pd.read_csv(ROOT / GENES_ALL)["gene"])
        gtf_genes = []
        import gzip, re
        with gzip.open(ROOT / GTF, "rt") as handle:
            for line in handle:
                if line.startswith("#"):
                    continue
                f = line.split("\t", 8)
                if f[2] == "gene":
                    gtf_genes.append((re.search(r'gene_name "([^"]+)"', f[8]).group(1), f[0], int(f[3]), int(f[4])))
        spans = pd.DataFrame(gtf_genes, columns=["gene", "chrom", "start", "end"]).replace({"gene": {"HSPB11": "IFT25"}})
        span_table = spans.groupby(["gene", "chrom"]).agg(start=("start", "min"), end=("end", "max"))
        universe = tss_by_gene.loc[tss_by_gene.index.isin(matrix_genes) & tss_by_gene.chrom.isin(list(genome))].copy()
        p0s = universe.tss.round().astype(np.int64).to_numpy() - 1
        flags = {}
        for label, table in [("any", cons), ("ge2", primary), ("ge3", support3), ("egm", egm_only)]:
            flags[f"ctcf_bound_{label}"] = cf.any_overlap(universe.chrom, p0s - 1000, p0s + 1001, table)
        flags["chip_set_2kb"] = cf.any_overlap(universe.chrom, p0s - 2000, p0s + 2001, primary)
        flags["ctcf_cohesin_bound"] = cf.any_overlap(universe.chrom, p0s - 1000, p0s + 1001, primary.loc[primary.cohesin])
        promoter_rows = []
        for i, (gene, t) in enumerate(universe.iterrows()):
            p0 = int(p0s[i])
            length = span_table.loc[(gene, t.chrom)] if (gene, t.chrom) in span_table.index else None
            row = {"gene": gene, "chrom": t.chrom, "tss": p0 + 1, "strand": t.strand, "n_tss": int(t.n_tss),
                   "length_bp": int(length.end - length.start + 1) if length is not None else np.nan}
            row.update({k: bool(v[i]) for k, v in flags.items()})
            row["ctcf_log2fc_consensus_500"] = cf.consensus_log2([cf.window_mean_0(tr, t.chrom, p0 - 500, p0 + 501)
                                                                  for tr in ctcf_tracks.values()])
            seq = genome[t.chrom][p0 - 500:p0 + 501]
            acgt = seq[seq < 4]
            c, g = (acgt == 1).sum(), (acgt == 2).sum()
            row["gc_500"] = float((c + g) / len(acgt)) if len(acgt) else np.nan
            cpg = int(((seq[:-1] == 1) & (seq[1:] == 2)).sum())
            row["cpg_oe_500"] = float(cpg * len(acgt) / (c * g)) if c and g else np.nan
            row["dnase_500"] = cf.window_mean_0(other["DNase"], t.chrom, p0 - 500, p0 + 501)
            row["h3k4me3_1k"] = cf.window_mean_0(other["H3K4me3"], t.chrom, p0 - 1000, p0 + 1001)
            row["h3k27ac_1k"] = cf.window_mean_0(other["H3K27ac"], t.chrom, p0 - 1000, p0 + 1001)
            promoter_rows.append(row)
        promoter_table = pd.DataFrame(promoter_rows)
        print(f"promoters: {len(promoter_table):,}; {time.time() - t0:.0f}s", flush=True)

        guide_table.to_csv(run.dir / "guide_ctcf_features.csv", index=False)
        gene_table.to_csv(run.dir / "gene_ctcf_features.csv", index=False)
        neighbour_table.to_csv(run.dir / "neighbour_ctcf.csv", index=False)
        gz = {"method": "gzip", "mtime": 0}
        promoter_table.to_csv(run.dir / "universe_promoter_ctcf.csv.gz", index=False, compression=gz)
        cons.to_csv(run.dir / "consensus_ctcf_regions.csv.gz", index=False, compression=gz)
        primary.to_csv(run.dir / "consensus_ctcf_regions_ge2.csv.gz", index=False, compression=gz)
        support3.to_csv(run.dir / "consensus_ctcf_regions_ge3.csv.gz", index=False, compression=gz)
        egm_only.to_csv(run.dir / "consensus_ctcf_regions_egm.csv.gz", index=False, compression=gz)
        hits.to_csv(run.dir / "motif_hits.csv", index=False)
        write_json(run.dir / "summary.json", dict(
            definition="base-level support (decision 300, Amendment 1); union-merge support is not used",
            regions_support_ge1=int(len(cons)), regions_support_ge2=int(len(primary)),
            regions_support_ge3=int(len(support3)),
            bases_support_ge1=int((cons.end - cons.start).sum()), bases_support_ge2=int((primary.end - primary.start).sum()),
            bases_support_ge3=int((support3.end - support3.start).sum()),
            median_region_bp_ge2=float((primary.end - primary.start).median()),
            cohesin_share_support_ge2=float(primary.cohesin.mean()),
            motif_hits=int(len(hits)), motif_called_q05=int((hits.q_bh < MOTIF_Q).sum()),
            motif_tested_positions=tested, motif_min_q=float(hits.q_bh.min()) if len(hits) else None,
            guides_with_called_motif_over_footprint=int((guide_table.motif_called_over_footprint > 0).sum()),
            guides_with_ctcf_over_spacer=int((guide_table.spacer_bp_consensus > 0).sum()),
            nb10_gate_passed=gate, neighbour_pairs=int(len(neighbour_table)),
            neighbour_pairs_with_ctcf_between=int((neighbour_table.ctcf_between > 0).sum()),
            promoters=int(len(promoter_table)), ctcf_bound_ge2_share=float(promoter_table.ctcf_bound_ge2.mean())))
        run.finish(dict(nb10_gate_passed=gate))


if __name__ == "__main__":
    main()
