#!/usr/bin/env python3
"""Per-target enhancer architecture and domain context for the 25 CRISPRi target loci.

Sources (already on the cluster):
  ENCFF976OKL.bed.gz  ENCODE-rE2G thresholded links, K562 (DNase-only model, ENCSR627ANP)
  ENCFF269DKY.bed.gz  ENCODE-rE2G Extended thresholded links, K562 (ENCSR621BIJ)
  ENCFF126GED.bedpe.gz  intact Hi-C contact domains, K562 (ENCSR479XDG)
  ENCFF256ZMD.bedpe.gz  intact Hi-C loops, K562
  results/chromatin/guide_coordinates.csv, guide_tss_annotation.csv

rE2G bed3+ columns (verified from the file header):
  1 chr  2 start  3 end  4 name  5 class  6 TargetGene  7 TargetGeneEnsemblID
  8 TargetGeneTSS  9 isSelfPromoter  10 CellType  ... then model features and a Score column.
The score column is located by name from the header line rather than by index.

Outputs (results/chromatin/):
  target_enhancer_architecture.csv   one row per target gene
  guide_element_links.csv            genes linked to the element containing each guide
  enhancer_architecture_report.txt
"""
import argparse
import gzip
import os
import sys
import numpy as np
import pandas as pd

ROOT_DEFAULT = "/l/users/n.adikessavane/projects/crispri_perturbseq"
RE2G = {"re2g": "ENCFF976OKL.bed.gz", "re2g_ext": "ENCFF269DKY.bed.gz"}

# ENCODE-rE2G is built on an older GENCODE, so two of our target labels are not the
# symbol the links file uses. Without this map their links are silently dropped and
# the gene looks enhancer-free. Verified by locating each TargetGeneTSS within 3 kb
# of the target's own TSS: IFT25 -> HSPB11 (ENSG00000081870), MOSMO -> C16orf52.
GENE_ALIASES = {"IFT25": "HSPB11", "MOSMO": "C16orf52"}
DOMAINS = "ENCFF126GED.bedpe.gz"
LOOPS = "ENCFF256ZMD.bedpe.gz"


def to_ucsc(c):
    c = str(c)
    return c if c.startswith("chr") else ("chrM" if c == "MT" else "chr" + c)


def read_re2g(path, wanted_genes, report, tag):
    """Stream the links file, keeping rows whose TargetGene is in wanted_genes."""
    keep, header, score_idx = [], None, None
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if header is None:
                header = [x.lstrip("#") for x in f]
                cand = [i for i, h in enumerate(header)
                        if h.lower() in ("score", "e2g.score", "encode_re2g.score")]
                if not cand:
                    cand = [i for i, h in enumerate(header) if h.lower().endswith(".score")
                            and "feature" not in h.lower()]
                score_idx = cand[-1] if cand else None
                report.append(f"{tag}: {len(header)} columns; score column = "
                              f"{header[score_idx] if score_idx is not None else 'NOT FOUND'}")
                continue
            if len(f) < 10 or f[5] not in wanted_genes:
                continue
            keep.append(f)
    if not keep:
        report.append(f"{tag}: NO rows matched the target gene list")
        return pd.DataFrame()
    n = len(header)
    rows = [r[:n] + [""] * max(0, n - len(r)) for r in keep]
    df = pd.DataFrame(rows, columns=header)
    for c in ("start", "end", "TargetGeneTSS"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["link_score"] = (pd.to_numeric(df.iloc[:, score_idx], errors="coerce")
                        if score_idx is not None else np.nan)
    df["is_self_promoter"] = df["isSelfPromoter"].astype(str).str.upper().isin(["TRUE", "1"])
    back = {v: k for k, v in GENE_ALIASES.items()}
    df["TargetGene"] = df["TargetGene"].replace(back)
    report.append(f"{tag}: kept {len(df)} links for {df.TargetGene.nunique()} target genes")
    return df


def read_bedpe_intervals(path):
    """Contact domains / loops: return chrom -> list of (start, end)."""
    out = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 6:
                continue
            try:
                x1, y2 = int(f[1]), int(f[5])
            except ValueError:
                continue
            if f[0] != f[3]:
                continue
            out.setdefault(f[0], []).append((min(x1, int(f[4])), max(y2, int(f[2]))))
    return {c: sorted(v) for c, v in out.items()}


def containing(intervals, chrom, pos):
    hits = [(s, e) for s, e in intervals.get(chrom, []) if s <= pos <= e]
    if not hits:
        return None
    return min(hits, key=lambda se: se[1] - se[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    a = ap.parse_args()
    root, report = a.root, []
    enc = os.path.join(root, "data", "reference", "encode")
    chrom_dir = os.path.join(root, "results", "chromatin")

    gc = pd.read_csv(os.path.join(chrom_dir, "guide_coordinates.csv"))
    ts = pd.read_csv(os.path.join(chrom_dir, "guide_tss_annotation.csv"))
    targ = gc[gc.control_status == "not_control_by_label"].copy()
    genes = sorted(targ.target_gene.dropna().unique())
    report.append(f"targets: {len(genes)} -> {genes}")

    wanted = set(genes) | {GENE_ALIASES[g] for g in genes if g in GENE_ALIASES}
    for g in sorted(set(genes) & set(GENE_ALIASES)):
        report.append(f"alias: target {g} is {GENE_ALIASES[g]} in the rE2G links files")
    links = {k: read_re2g(os.path.join(enc, v), wanted, report, k) for k, v in RE2G.items()}
    doms = read_bedpe_intervals(os.path.join(enc, DOMAINS))
    loops = read_bedpe_intervals(os.path.join(enc, LOOPS))
    report.append(f"contact domains on {len(doms)} chroms; loops on {len(loops)} chroms")

    tss_by_gene = (ts[ts.control_status == "not_control_by_label"]
                   .groupby("target_gene_label")
                   .agg(chrom=("chrom", "first"),
                        tss=("nearest_target_tss_pos", "first")).to_dict("index"))

    rows = []
    for g in genes:
        rec = {"target_gene": g}
        info = tss_by_gene.get(g, {})
        chrom_u = to_ucsc(info.get("chrom", ""))
        tss = info.get("tss", np.nan)
        rec["chrom"] = chrom_u
        rec["tss"] = tss
        for k, df in links.items():
            if df.empty:
                rec[f"{k}_n_enhancers"] = np.nan
                continue
            s = df[(df.TargetGene == g) & (~df.is_self_promoter)]
            rec[f"{k}_n_enhancers"] = len(s)
            rec[f"{k}_score_sum"] = float(s.link_score.sum()) if len(s) else 0.0
            rec[f"{k}_score_max"] = float(s.link_score.max()) if len(s) else np.nan
            if len(s) and pd.notna(tss):
                mid = (s.start + s.end) / 2
                rec[f"{k}_nearest_enh_bp"] = float((mid - tss).abs().min())
                rec[f"{k}_median_enh_bp"] = float((mid - tss).abs().median())
                rec[f"{k}_max_enh_bp"] = float((mid - tss).abs().max())
        if pd.notna(tss):
            dm = containing(doms, chrom_u, int(tss))
            rec["domain_start"], rec["domain_end"] = (dm if dm else (np.nan, np.nan))
            rec["domain_size_bp"] = (dm[1] - dm[0]) if dm else np.nan
            rec["in_contact_domain"] = bool(dm)
            lp = [1 for s_, e_ in loops.get(chrom_u, []) if abs(s_ - tss) < 25000 or abs(e_ - tss) < 25000]
            rec["n_loop_anchors_within_25kb"] = len(lp)
        rows.append(rec)
    arch = pd.DataFrame(rows)
    arch.to_csv(os.path.join(chrom_dir, "target_enhancer_architecture.csv"), index=False)

    # which genes does the element containing each guide point at?
    gl = []
    for r in targ.itertuples():
        cu, pos = to_ucsc(r.chrom), int(r.protospacer_midpoint)
        for k, df in links.items():
            if df.empty:
                continue
            s = df[(df["chr"] == cu) & (df.start <= pos) & (df.end > pos)]
            for t in s.itertuples():
                gl.append(dict(guide_id=r.guide_id, target_gene_label=r.target_gene, model=k,
                               element=t.name, element_class=t._5,
                               linked_gene=t.TargetGene, link_score=t.link_score,
                               is_self_promoter=t.is_self_promoter,
                               linked_gene_is_label=(t.TargetGene == r.target_gene)))
    gldf = pd.DataFrame(gl)
    gldf.to_csv(os.path.join(chrom_dir, "guide_element_links.csv"), index=False)
    if len(gldf):
        off = gldf[(~gldf.linked_gene_is_label) & (~gldf.is_self_promoter)]
        report.append(f"guide-containing elements: {gldf.guide_id.nunique()} guides fall in a linked "
                      f"element; {off.guide_id.nunique()} of them are linked to a gene OTHER than "
                      f"their label ({off.linked_gene.nunique()} distinct other genes)")
    else:
        report.append("no guide fell inside an rE2G element")

    rp = os.path.join(chrom_dir, "enhancer_architecture_report.txt")
    with open(rp, "w") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nwrote target_enhancer_architecture.csv ({arch.shape[0]} x {arch.shape[1]})")
    print(f"wrote guide_element_links.csv ({gldf.shape[0]} rows)")


if __name__ == "__main__":
    sys.exit(main())
