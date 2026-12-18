#!/usr/bin/env python
"""Annotate mapped guide positions against Ensembl 113 transcription units.

Sign convention: offset > 0 means the guide protospacer midpoint lies DOWNSTREAM
of the TSS in the direction of transcription of the gene being measured against.
Protospacer midpoint is the half-integer centre of the 20 nt protospacer.
"""
import argparse, collections, itertools
import numpy as np
import pandas as pd

# Label aliases needed to reach an Ensembl 113 gene_name. Curated, documented.
ALIAS = {"IFT25": "HSPB11"}


def parse_attrs(s):
    d = {}
    for f in s.rstrip(";").split(";"):
        f = f.strip()
        if not f:
            continue
        k, _, v = f.partition(" ")
        d[k] = v.strip('"')
    return d


def load_gtf(path):
    tx, gn = [], {}
    with open(path, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            p = line.split("\t")
            feat = p[2]
            if feat not in ("transcript", "gene"):
                continue
            at = parse_attrs(p[8])
            if feat == "gene":
                gn[at["gene_id"]] = dict(
                    gene_id=at["gene_id"],
                    gene_name=at.get("gene_name", at["gene_id"]),
                    gene_biotype=at.get("gene_biotype", ""),
                    chrom=p[0], strand=p[6],
                    gene_start=int(p[3]), gene_end=int(p[4]))
            else:
                start, end, strand = int(p[3]), int(p[4]), p[6]
                tx.append((p[0], strand, start if strand == "+" else end,
                           at["gene_id"], at.get("gene_name", at["gene_id"]),
                           at.get("gene_biotype", ""), at["transcript_id"],
                           at.get("transcript_biotype", "")))
    t = pd.DataFrame(tx, columns=["chrom", "strand", "tss", "gene_id", "gene_name",
                                  "gene_biotype", "transcript_id", "transcript_biotype"])
    return t, pd.DataFrame(gn.values())


def signed_offset(mid, tss, strand):
    return (mid - tss) if strand == "+" else (tss - mid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guides", required=True)
    ap.add_argument("--gtf", required=True)
    ap.add_argument("--out-tss", required=True)
    ap.add_argument("--out-promoters", required=True)
    a = ap.parse_args()

    tx, genes = load_gtf(a.gtf)
    print(f"GTF: {len(tx)} transcripts, {len(genes)} genes", flush=True)
    name2ids = collections.defaultdict(set)
    for gid, nm in zip(genes.gene_id, genes.gene_name):
        name2ids[nm].add(gid)

    g = pd.read_csv(a.guides)
    targets = sorted(set(g.loc[g.control_status != "intergenic_control", "target_gene"]
                         .dropna()))
    resolved = {}
    for t in targets:
        if t in name2ids:
            resolved[t] = (t, "exact_gene_name")
        elif ALIAS.get(t) in name2ids:
            resolved[t] = (ALIAS[t], "curated_alias")
        else:
            resolved[t] = (None, "unresolved")
    print("=== TARGET LABEL -> ENSEMBL gene_name ===")
    for t, (r, how) in resolved.items():
        print(f"  {t}\t->\t{r}\t({how})")

    by_chrom = {}
    for ch, sub in tx.groupby("chrom", sort=False):
        s = sub.sort_values("tss")
        by_chrom[ch] = (s.tss.to_numpy(), s.reset_index(drop=True))

    rows = []
    for r0 in g.itertuples():
        rec = dict(guide_id=r0.guide_id, Guide=r0.Guide,
                   target_gene_label=r0.target_gene,
                   control_status=r0.control_status,
                   uniquely_mapped=r0.uniquely_mapped,
                   chrom=r0.chrom, start=r0.start, end=r0.end,
                   guide_strand=r0.strand,
                   protospacer_midpoint=r0.protospacer_midpoint)
        if not isinstance(r0.chrom, str) or pd.isna(r0.protospacer_midpoint):
            rec["annotation_note"] = "not annotated: guide has no usable genomic coordinate"
            rows.append(rec)
            continue
        mid = float(r0.protospacer_midpoint)
        ch = r0.chrom

        # ---- labelled target gene ----
        lbl = r0.target_gene if isinstance(r0.target_gene, str) else None
        rname, how = resolved.get(lbl, (None, "not_applicable"))
        rec["target_gene_ensembl_name"] = rname
        rec["target_label_resolution"] = how
        if rname:
            sub = tx[(tx.gene_name == rname)]
            same = sub[sub.chrom == ch]
            rec["n_annotated_tss_target_gene"] = len(sub)
            rec["target_gene_chrom"] = ";".join(sorted(set(sub.chrom)))
            rec["target_gene_strand"] = ";".join(sorted(set(sub.strand)))
            if len(same):
                offs = [(signed_offset(mid, t, s), t, ti, s)
                        for t, ti, s in zip(same.tss, same.transcript_id, same.strand)]
                rec["offsets_to_all_target_tss"] = ";".join(
                    f"{ti}:{int(round(o))}" for o, t, ti, s in
                    sorted(offs, key=lambda x: x[1]))
                best = min(offs, key=lambda x: abs(x[0]))
                rec["nearest_target_tss_offset_bp"] = int(round(best[0]))
                rec["nearest_target_tss_abs_distance_bp"] = int(round(abs(best[0])))
                rec["nearest_target_tss_pos"] = int(best[1])
                rec["nearest_target_tss_transcript"] = best[2]
                gs = best[3]
                rec["guide_orientation_vs_target_transcript"] = (
                    "sense" if r0.strand == gs else "antisense")
                rec["n_distinct_target_tss_positions"] = int(same.tss.nunique())
            else:
                rec["annotation_note"] = (
                    f"labelled target {rname} is annotated on "
                    f"{';'.join(sorted(set(sub.chrom)))}, not on guide chromosome {ch}")
        else:
            rec["n_annotated_tss_target_gene"] = 0

        # ---- nearest TSS of ANY gene ----
        pos, meta = by_chrom[ch]
        i = int(np.argmin(np.abs(pos - mid)))
        m = meta.iloc[i]
        rec["nearest_any_tss_gene_name"] = m.gene_name
        rec["nearest_any_tss_gene_id"] = m.gene_id
        rec["nearest_any_tss_gene_biotype"] = m.gene_biotype
        rec["nearest_any_tss_transcript"] = m.transcript_id
        rec["nearest_any_tss_pos"] = int(m.tss)
        rec["nearest_any_tss_gene_strand"] = m.strand
        o = signed_offset(mid, m.tss, m.strand)
        rec["nearest_any_tss_offset_bp"] = int(round(o))
        rec["nearest_any_tss_abs_distance_bp"] = int(round(abs(o)))
        rec["guide_orientation_vs_nearest_any_transcript"] = (
            "sense" if r0.strand == m.strand else "antisense")

        # ---- other genes with a TSS within 1 kb ----
        near = meta[(np.abs(pos - mid) <= 1000)]
        if rname:
            near = near[near.gene_name != rname]
        oth = collections.OrderedDict()
        for x in near.itertuples():
            oo = int(round(signed_offset(mid, x.tss, x.strand)))
            key = x.gene_name
            if key not in oth or abs(oo) < abs(oth[key][0]):
                oth[key] = (oo, x.gene_biotype, x.strand)
        rec["within_1kb_of_other_gene_tss"] = bool(len(oth) > 0)
        rec["n_other_genes_with_tss_within_1kb"] = len(oth)
        rec["other_genes_with_tss_within_1kb"] = ";".join(
            f"{k}({v[1]},{v[2]}){v[0]:+d}" for k, v in
            sorted(oth.items(), key=lambda kv: abs(kv[1][0])))

        # ---- label vs nearest-gene cross-check ----
        if rname:
            dis = (m.gene_name != rname)
            rec["label_vs_nearest_gene_disagreement"] = bool(dis)
            if dis:
                rec["label_vs_nearest_gene_note"] = (
                    f"label={lbl}(->{rname}) but nearest TSS is "
                    f"{m.gene_name} [{m.gene_biotype}] at "
                    f"{rec['nearest_any_tss_offset_bp']:+d} bp; nearest {rname} TSS at "
                    f"{rec.get('nearest_target_tss_offset_bp', 'NA')} bp")
        else:
            rec["label_vs_nearest_gene_disagreement"] = None
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(a.out_tss, index=False)

    # ---- shared / bidirectional promoters around the 25 target loci ----
    tnames = sorted({v[0] for v in resolved.values() if v[0]})
    pairs = {}
    for tn in tnames:
        sub = tx[tx.gene_name == tn]
        for x in sub.itertuples():
            pos, meta = by_chrom[x.chrom]
            cand = meta[(np.abs(pos - x.tss) <= 2000)]
            for y in cand.itertuples():
                if y.gene_id == x.gene_id:
                    continue
                key = tuple(sorted([x.gene_id, y.gene_id]))
                d = int(abs(x.tss - y.tss))
                if key in pairs and pairs[key]["min_tss_distance_bp"] <= d:
                    continue
                if x.strand == y.strand:
                    cls = "tandem_same_strand"
                else:
                    plus_tss = x.tss if x.strand == "+" else y.tss
                    minus_tss = y.tss if x.strand == "+" else x.tss
                    cls = ("divergent_bidirectional" if plus_tss > minus_tss
                           else "convergent")
                pairs[key] = dict(
                    chrom=x.chrom,
                    gene_a=x.gene_name, gene_a_id=x.gene_id, gene_a_strand=x.strand,
                    gene_a_biotype=x.gene_biotype, transcript_a=x.transcript_id,
                    tss_a=int(x.tss),
                    gene_b=y.gene_name, gene_b_id=y.gene_id, gene_b_strand=y.strand,
                    gene_b_biotype=y.gene_biotype, transcript_b=y.transcript_id,
                    tss_b=int(y.tss),
                    min_tss_distance_bp=d, orientation_class=cls,
                    gene_a_is_target=True, gene_b_is_target=(y.gene_name in tnames))
    pr = pd.DataFrame(pairs.values())
    if len(pr):
        pr = pr.sort_values(["min_tss_distance_bp", "chrom"]).reset_index(drop=True)
    pr.to_csv(a.out_promoters, index=False)

    print("\n=== SHARED / BIDIRECTIONAL PROMOTERS (TSS-TSS <= 2 kb) ===")
    print(f"{len(pr)} gene pairs involving a target gene")
    if len(pr):
        print(pr[["chrom", "gene_a", "gene_b", "gene_b_biotype", "gene_a_strand",
                  "gene_b_strand", "min_tss_distance_bp",
                  "orientation_class"]].to_string(index=False))

    print("\n=== OGFOD1 / NUDT21 CONTROL CHECK ===")
    o = tx[tx.gene_name == "OGFOD1"]; n = tx[tx.gene_name == "NUDT21"]
    print(f"OGFOD1 transcripts={len(o)} strand={set(o.strand)} "
          f"TSS={sorted(set(o.tss))}")
    print(f"NUDT21 transcripts={len(n)} strand={set(n.strand)} "
          f"TSS={sorted(set(n.tss))}")
    ds = sorted({abs(int(x) - int(y)) for x in set(o.tss) for y in set(n.tss)})
    print(f"all pairwise TSS-TSS distances: {ds}")
    print(f"min TSS-TSS distance = {ds[0] if ds else 'NA'} bp; "
          f"222 bp present: {222 in ds}")

    print("\n=== LABEL vs NEAREST-GENE DISAGREEMENTS ===")
    d = out[out.label_vs_nearest_gene_disagreement == True]
    print(f"{len(d)} guides")
    for x in d.itertuples():
        print(f"  {x.guide_id}\t{x.Guide}\t{x.label_vs_nearest_gene_note}")

    print("\n=== GUIDES WITHIN 1 kb OF A NON-LABEL GENE TSS ===")
    w = out[out.within_1kb_of_other_gene_tss == True]
    print(f"{len(w)} guides")
    for x in w.itertuples():
        print(f"  {x.guide_id}\t{x.Guide}\t{x.other_genes_with_tss_within_1kb}")

if __name__ == "__main__":
    main()
