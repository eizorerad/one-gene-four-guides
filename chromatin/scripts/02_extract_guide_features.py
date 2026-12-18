#!/usr/bin/env python3
"""Extract K562 chromatin features at CRISPRi guide binding sites.

Inputs  (all paths relative to the project root on Lustre):
  results/chromatin/guide_coordinates.csv     95 uniquely-mapped spacers (bare Ensembl chrom names)
  data/reference/encode/                      ENCODE K562 bigWig / bed files
  data/reference/Homo_sapiens.GRCh38.dna.primary_assembly.fa   (+ .fai)
  data/reference/Homo_sapiens.GRCh38.113.gtf
  data/reference/cpgIslandExt.txt.gz          UCSC hg38 CpG islands

Outputs:
  results/chromatin/guide_chromatin_features.csv
  results/chromatin/null_tss_chromatin_features.csv
  results/chromatin/extract_guide_features_report.txt

Chromosome naming: guide coordinates and the Ensembl FASTA/GTF use BARE names (1, 2, X, MT).
Every ENCODE and UCSC file uses chr-prefixed names. Conversion applied here is
  ucsc = 'chr' + ensembl, except MT -> chrM.
No other renaming is performed; any contig that fails to resolve is reported, not silently skipped.
"""
import argparse
import gzip
import os
import sys
import numpy as np
import pandas as pd

WINDOWS = (100, 250, 500, 1000)

# accession -> (track label, kind). Locked from encode_k562_manifest.csv.
SIGNAL = {
    "ENCFF413AHU": ("dnase", "bigWig"),
    "ENCFF357GNC": ("atac", "bigWig"),
    "ENCFF405ZDL": ("h3k4me3", "bigWig"),
    "ENCFF465GBD": ("h3k27ac", "bigWig"),
    "ENCFF632NQA": ("h3k9me3", "bigWig"),
    "ENCFF582IMB": ("h3k27me3", "bigWig"),
    "ENCFF336UPT": ("ctcf", "bigWig"),
}
PEAKS = {
    "ENCFF821KDJ": "dnase_peak",
    "ENCFF963GZJ": "h3k9me3_peak",
    "ENCFF616DLO": "h3k4me3_peak",
    "ENCFF038DDS": "h3k27ac_peak",
    "ENCFF049HUP": "h3k27me3_peak",
    "ENCFF396BZQ": "ctcf_peak",
}
CCRE = "ENCFF464BRU"


def to_ucsc(chrom):
    c = str(chrom)
    if c.startswith("chr"):
        return c
    return "chrM" if c == "MT" else "chr" + c


def load_bed(path, ncol_min=3):
    """Read a (possibly gzipped) BED into a dict chrom -> sorted (start, end, extra) arrays."""
    opener = gzip.open if str(path).endswith(".gz") else open
    by_chrom = {}
    with opener(path, "rt") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < ncol_min:
                continue
            try:
                start, end = int(f[1]), int(f[2])
            except ValueError:
                continue
            by_chrom.setdefault(f[0], []).append((start, end, f))
    out = {}
    for c, rows in by_chrom.items():
        rows.sort(key=lambda r: r[0])
        out[c] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), [r[2] for r in rows])
    return out


def overlap_and_distance(bed, chrom, pos):
    """Return (n_overlapping, distance_to_nearest, index_of_nearest) for a point position."""
    if chrom not in bed:
        return 0, np.nan, None
    starts, ends, _ = bed[chrom]
    inside = np.where((starts <= pos) & (ends > pos))[0]
    if len(inside):
        return len(inside), 0, int(inside[0])
    i = int(np.searchsorted(starts, pos))
    cand = [j for j in (i - 1, i) if 0 <= j < len(starts)]
    if not cand:
        return 0, np.nan, None
    d = [min(abs(pos - starts[j]), abs(pos - ends[j])) for j in cand]
    k = int(np.argmin(d))
    return 0, int(d[k]), int(cand[k])


def gc_fraction(fasta, chrom, lo, hi):
    try:
        seq = str(fasta[str(chrom)][max(0, lo):hi]).upper()
    except Exception:
        return np.nan
    if not seq:
        return np.nan
    gc = seq.count("G") + seq.count("C")
    n = gc + seq.count("A") + seq.count("T")
    return gc / n if n else np.nan


def cpg_dinuc_ratio(fasta, chrom, lo, hi):
    """Observed/expected CpG over the window - a sequence feature independent of the UCSC track."""
    try:
        seq = str(fasta[str(chrom)][max(0, lo):hi]).upper()
    except Exception:
        return np.nan
    c, g = seq.count("C"), seq.count("G")
    cg = seq.count("CG")
    if c == 0 or g == 0:
        return np.nan
    return cg * len(seq) / (c * g)


def signal_stats(bw, chrom_ucsc, mid, report):
    """Mean and max of a bigWig over nested windows centred on mid."""
    out = {}
    chroms = bw.chroms()
    if chrom_ucsc not in chroms:
        report.append(f"  MISSING CONTIG {chrom_ucsc} in bigWig")
        for w in WINDOWS:
            out[f"mean_{w}"] = np.nan
            out[f"max_{w}"] = np.nan
        return out
    clen = chroms[chrom_ucsc]
    for w in WINDOWS:
        lo, hi = max(0, int(mid) - w), min(clen, int(mid) + w)
        try:
            mean = bw.stats(chrom_ucsc, lo, hi, type="mean", exact=True)[0]
            mx = bw.stats(chrom_ucsc, lo, hi, type="max", exact=True)[0]
        except Exception as e:  # noqa: BLE001
            report.append(f"  bigWig stats failed {chrom_ucsc}:{lo}-{hi}: {e}")
            mean = mx = None
        out[f"mean_{w}"] = np.nan if mean is None else float(mean)
        out[f"max_{w}"] = np.nan if mx is None else float(mx)
    return out


def build_null_positions(gtf_path, n, seed, report):
    """Random positions within +/-200 bp of protein-coding TSSs, for calibration."""
    tss = []
    with open(gtf_path) as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.split("\t", 9)
            if len(f) < 9 or f[2] != "transcript":
                continue
            if 'gene_biotype "protein_coding"' not in f[8]:
                continue
            chrom, strand = f[0], f[6]
            pos = int(f[3]) if strand == "+" else int(f[4])
            tss.append((chrom, pos))
    report.append(f"null: {len(tss)} protein-coding transcript TSSs parsed from GTF")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tss), size=min(n, len(tss)), replace=False)
    rows = []
    for j in idx:
        chrom, pos = tss[j]
        rows.append({"chrom": chrom,
                     "protospacer_midpoint": pos + int(rng.integers(-200, 201))})
    return pd.DataFrame(rows)


def annotate(df, root, fasta, report):
    import pyBigWig
    enc = os.path.join(root, "data", "reference", "encode")
    df = df.reset_index(drop=True).copy()
    df["chrom_ucsc"] = df["chrom"].map(to_ucsc)

    for acc, (label, _) in SIGNAL.items():
        path = os.path.join(enc, f"{acc}.bigWig")
        if not os.path.exists(path):
            report.append(f"ABSENT bigWig {acc} ({label}) - columns will be NaN")
            for w in WINDOWS:
                df[f"{label}_mean_{w}"] = np.nan
                df[f"{label}_max_{w}"] = np.nan
            continue
        bw = pyBigWig.open(path)
        recs = [signal_stats(bw, c, m, report)
                for c, m in zip(df.chrom_ucsc, df.protospacer_midpoint)]
        bw.close()
        for w in WINDOWS:
            df[f"{label}_mean_{w}"] = [r[f"mean_{w}"] for r in recs]
            df[f"{label}_max_{w}"] = [r[f"max_{w}"] for r in recs]
        report.append(f"signal {label} ({acc}): {df[f'{label}_mean_500'].notna().sum()}/{len(df)} non-NaN at 500 bp")

    for acc, label in PEAKS.items():
        path = os.path.join(enc, f"{acc}.bed.gz")
        if not os.path.exists(path):
            report.append(f"ABSENT peaks {acc} ({label}) - columns will be NaN")
            df[f"{label}_in"] = np.nan
            df[f"{label}_dist"] = np.nan
            continue
        bed = load_bed(path)
        res = [overlap_and_distance(bed, c, int(m))
               for c, m in zip(df.chrom_ucsc, df.protospacer_midpoint)]
        df[f"{label}_in"] = [int(r[0] > 0) for r in res]
        df[f"{label}_dist"] = [r[1] for r in res]
        report.append(f"peaks {label} ({acc}): {int(df[f'{label}_in'].sum())}/{len(df)} guides inside a peak")

    ccre_path = os.path.join(enc, f"{CCRE}.bed.gz")
    if os.path.exists(ccre_path):
        bed = load_bed(ccre_path, ncol_min=10)
        acc_col, cls_col = [], []
        for c, m in zip(df.chrom_ucsc, df.protospacer_midpoint):
            n, _, idx = overlap_and_distance(bed, c, int(m))
            if n and idx is not None:
                f = bed[c][2][idx]
                acc_col.append(f[3])
                cls_col.append(f[9] if len(f) > 9 else "")
            else:
                acc_col.append("")
                cls_col.append("none")
        df["ccre_accession"] = acc_col
        df["ccre_class"] = cls_col
        report.append("cCRE class counts: " + str(df.ccre_class.value_counts().to_dict()))
    else:
        report.append(f"ABSENT cCRE {CCRE}")
        df["ccre_accession"] = ""
        df["ccre_class"] = "unavailable"

    cpg_path = os.path.join(root, "data", "reference", "cpgIslandExt.txt.gz")
    if os.path.exists(cpg_path):
        by_chrom = {}
        with gzip.open(cpg_path, "rt") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                # UCSC cpgIslandExt: bin, chrom, chromStart, chromEnd, name, ...
                if len(f) < 5:
                    continue
                try:
                    by_chrom.setdefault(f[1], []).append((int(f[2]), int(f[3]), f))
                except ValueError:
                    continue
        bed = {}
        for c, rows in by_chrom.items():
            rows.sort(key=lambda r: r[0])
            bed[c] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), [r[2] for r in rows])
        res = [overlap_and_distance(bed, c, int(m))
               for c, m in zip(df.chrom_ucsc, df.protospacer_midpoint)]
        df["cpg_island_in"] = [int(r[0] > 0) for r in res]
        df["cpg_island_dist"] = [r[1] for r in res]
        report.append(f"CpG island: {int(df.cpg_island_in.sum())}/{len(df)} guides inside an island")
    else:
        report.append("ABSENT UCSC cpgIslandExt track")
        df["cpg_island_in"] = np.nan
        df["cpg_island_dist"] = np.nan

    df["gc_500"] = [gc_fraction(fasta, c, int(m) - 250, int(m) + 250)
                    for c, m in zip(df.chrom, df.protospacer_midpoint)]
    df["cpg_oe_500"] = [cpg_dinuc_ratio(fasta, c, int(m) - 250, int(m) + 250)
                        for c, m in zip(df.chrom, df.protospacer_midpoint)]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/l/users/n.adikessavane/projects/crispri_perturbseq")
    ap.add_argument("--n-null", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260930)
    a = ap.parse_args()

    from pyfaidx import Fasta
    report = []
    root = a.root
    gpath = os.path.join(root, "results", "chromatin", "guide_coordinates.csv")
    guides = pd.read_csv(gpath)
    guides = guides[guides.uniquely_mapped.astype(str).str.upper().isin(["TRUE", "1"])].copy()
    report.append(f"guides loaded: {len(guides)} uniquely mapped from {gpath}")

    fasta = Fasta(os.path.join(root, "data", "reference",
                               "Homo_sapiens.GRCh38.dna.primary_assembly.fa"),
                  sequence_always_upper=True, as_raw=True)

    report.append("=== GUIDES ===")
    gfeat = annotate(guides, root, fasta, report)

    report.append("=== NULL (TSS-proximal random positions) ===")
    gtf = os.path.join(root, "data", "reference", "Homo_sapiens.GRCh38.113.gtf")
    null = build_null_positions(gtf, a.n_null, a.seed, report)
    nfeat = annotate(null, root, fasta, report)

    outdir = os.path.join(root, "results", "chromatin")
    gfeat.to_csv(os.path.join(outdir, "guide_chromatin_features.csv"), index=False)
    nfeat.to_csv(os.path.join(outdir, "null_tss_chromatin_features.csv"), index=False)

    # percentile of each guide's DNase signal against the null, for interpretability
    if gfeat.dnase_mean_500.notna().any() and nfeat.dnase_mean_500.notna().any():
        nullvals = nfeat.dnase_mean_500.dropna().values
        pct = [float((nullvals < v).mean() * 100) if pd.notna(v) else np.nan
               for v in gfeat.dnase_mean_500]
        gfeat["dnase_mean_500_null_percentile"] = pct
        gfeat.to_csv(os.path.join(outdir, "guide_chromatin_features.csv"), index=False)
        report.append(f"median guide DNase percentile vs null: "
                      f"{np.nanmedian(pct):.1f}")

    rpath = os.path.join(outdir, "extract_guide_features_report.txt")
    with open(rpath, "w") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nwrote {outdir}/guide_chromatin_features.csv  ({gfeat.shape[0]} x {gfeat.shape[1]})")
    print(f"wrote {outdir}/null_tss_chromatin_features.csv  ({nfeat.shape[0]} x {nfeat.shape[1]})")
    print(f"wrote {rpath}")


if __name__ == "__main__":
    sys.exit(main())
