#!/usr/bin/env python
"""Exact genome-wide mapping of 20nt CRISPR spacers by Aho-Corasick.

Streams the Ensembl GRCh38 primary assembly one contig at a time, searching a
single automaton built over all guide 20-mers AND their reverse complements.
No approximate / seed-only matching is performed anywhere.
"""
import argparse, sys, collections
import pandas as pd
import ahocorasick

PRIMARY = set([str(i) for i in range(1, 23)] + ["X", "Y", "MT"])
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

def rc(s):
    return s.translate(COMP)[::-1]

def iter_contigs(path):
    name, buf = None, []
    with open(path, "rt") as fh:
        for line in fh:
            if line[0] == ">":
                if name is not None:
                    yield name, "".join(buf)
                name = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.rstrip("\n"))
    if name is not None:
        yield name, "".join(buf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guides", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out-hits", required=True)
    ap.add_argument("--out-per-guide", required=True)
    a = ap.parse_args()

    g = pd.read_csv(a.guides)
    assert g["guide_sequence"].str.len().eq(20).all(), "all spacers must be 20 nt"
    assert g["guide_id"].is_unique

    A = ahocorasick.Automaton()
    pats = collections.defaultdict(list)          # pattern -> [(guide_id, orient)]
    for gid, seq in zip(g.guide_id, g.guide_sequence):
        s = seq.upper()
        pats[s].append((gid, "fwd"))
        pats[rc(s)].append((gid, "rev"))
    for p, owners in pats.items():
        A.add_word(p, (p, owners))
    A.make_automaton()
    print(f"automaton: {len(pats)} distinct patterns from {len(g)} guides", flush=True)

    hits = []
    for name, seq in iter_contigs(a.fasta):
        seq = seq.upper()
        n = len(seq)
        nh = 0
        for end0, (pat, owners) in A.iter(seq):
            start0 = end0 - 19
            start1, end1 = start0 + 1, end0 + 1
            for gid, orient in owners:
                if orient == "fwd":
                    strand = "+"
                    pam = seq[end0 + 1:end0 + 4]
                else:
                    strand = "-"
                    pam = rc(seq[max(0, start0 - 3):start0]) if start0 >= 3 else ""
                hits.append(dict(
                    guide_id=gid, chrom=name,
                    is_primary_chrom=name in PRIMARY,
                    start=start1, end=end1, strand=strand,
                    protospacer_midpoint=(start1 + end1) / 2.0,
                    pam_3prime_3nt=pam,
                    pam_is_ngg=bool(len(pam) == 3 and pam[1:3] == "GG"),
                    matched_pattern=pat, pattern_orientation=orient,
                ))
                nh += 1
        print(f"  {name}\tlen={n}\thits={nh}", flush=True)

    h = pd.DataFrame(hits)
    h = h.sort_values(["guide_id", "chrom", "start"]).reset_index(drop=True)
    h.to_csv(a.out_hits, index=False)

    rows = []
    for _, r0 in g.iterrows():
        gid = r0.guide_id
        sub = h[h.guide_id == gid]
        ngg = sub[sub.pam_is_ngg]
        ngg_prim = ngg[ngg.is_primary_chrom]
        rec = dict(
            guide_id=gid, Guide=r0.Guide, target_gene=r0.target_gene,
            guide_sequence=r0.guide_sequence, control_status=r0.control_status,
            n_exact_matches=len(sub),
            n_exact_matches_ngg=len(ngg),
            n_exact_matches_primary_chrom=int(sub.is_primary_chrom.sum()) if len(sub) else 0,
            n_exact_matches_ngg_primary_chrom=len(ngg_prim),
        )
        rec["uniquely_mapped"] = bool(len(ngg) == 1)
        chosen, note = None, ""
        if len(ngg) == 1:
            chosen = ngg.iloc[0]
        elif len(ngg_prim) == 1:
            chosen = ngg_prim.iloc[0]
            note = (f"{len(ngg)} NGG-adjacent exact matches; the single one on a primary "
                    f"chromosome was used for annotation. Others: "
                    + ";".join(f"{x.chrom}:{x.start}-{x.end}{x.strand}"
                               for x in ngg[~ngg.is_primary_chrom].itertuples()))
        elif len(ngg) > 1:
            note = ("multi-mapped: " + ";".join(
                f"{x.chrom}:{x.start}-{x.end}{x.strand}(PAM={x.pam_3prime_3nt})"
                for x in ngg.itertuples()))
        else:
            note = ("no NGG-adjacent exact match; "
                    + ("no exact match at all" if len(sub) == 0 else
                       "non-NGG exact matches: " + ";".join(
                           f"{x.chrom}:{x.start}-{x.end}{x.strand}(PAM={x.pam_3prime_3nt})"
                           for x in sub.itertuples())))
        for k in ["chrom", "start", "end", "strand", "protospacer_midpoint",
                  "pam_3prime_3nt", "pam_is_ngg", "is_primary_chrom",
                  "pattern_orientation"]:
            rec[k] = (chosen[k] if chosen is not None else None)
        rec["all_ngg_match_loci"] = ";".join(
            f"{x.chrom}:{x.start}-{x.end}{x.strand}" for x in ngg.itertuples())
        rec["mapping_note"] = note
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(a.out_per_guide, index=False)
    print("\n=== MAPPING SUMMARY (NGG-adjacent exact matches) ===")
    vc = out.n_exact_matches_ngg.value_counts().sort_index()
    for k, v in vc.items():
        print(f"  guides with {k} NGG match(es): {v}")
    print(f"  uniquely_mapped: {int(out.uniquely_mapped.sum())} / {len(out)}")
    bad = out[~out.uniquely_mapped]
    print(f"=== {len(bad)} NON-UNIQUE / UNMAPPED GUIDES ===")
    for x in bad.itertuples():
        print(f"  {x.guide_id}\t{x.Guide}\tn_ngg={x.n_exact_matches_ngg}\t{x.mapping_note}")

if __name__ == "__main__":
    main()
