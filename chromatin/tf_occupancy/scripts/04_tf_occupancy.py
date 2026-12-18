#!/usr/bin/env python3
"""04_tf_occupancy.py

Occupancy of every K562 transcription factor with an ENCODE GRCh38 IDR peak call,
at (a) each guide's protospacer and (b) each target gene's promoter.

This extends the chromatin features of 02_extract_guide_features.py beyond accessibility
and histone marks to sequence-specific proteins: the question is whether *which proteins
are bound* varies between the four guides of a gene (guide level), and whether the number
of distinct factors at a promoter tracks between-guide disagreement (gene level).

Each peak file is streamed from ENCODE, intersected with the ~120 small regions of
interest, and discarded; nothing is written to disk but the two occupancy matrices.

Usage: python 04_tf_occupancy.py <targets.json> <coords.csv> <arch.csv> <outdir> [n_threads]
"""
import sys, json, gzip, io, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

TARGETS, COORDS, ARCH, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
NTHREAD = int(sys.argv[5]) if len(sys.argv) > 5 else 8
GUIDE_WIN = 250          # +/- bp around the protospacer midpoint
PROM_WIN = 1000          # +/- bp around the target TSS

tf = json.load(open(TARGETS))
coords = pd.read_csv(COORDS).rename(columns={"guide_sequence": "spacer"})
coords = coords[coords.control_status.eq("not_control_by_label") & coords.uniquely_mapped]
arch = pd.read_csv(ARCH)


def ucsc(c):
    c = str(c)
    return c if c.startswith("chr") else ("chrM" if c == "MT" else "chr" + c)


regions = []   # (key, kind, chrom, start, end)
for r in coords.itertuples():
    m = int(r.protospacer_midpoint)
    regions.append((r.guide_id, "guide", ucsc(r.chrom), m - GUIDE_WIN, m + GUIDE_WIN))
for r in arch.itertuples():
    if pd.notna(r.tss):
        regions.append((r.target_gene, "promoter", ucsc(r.chrom), int(r.tss) - PROM_WIN, int(r.tss) + PROM_WIN))
by_chrom = {}
for i, (k, kind, c, s, e) in enumerate(regions):
    by_chrom.setdefault(c, []).append((s, e, i))
keys = [f"{kind}:{k}" for k, kind, _, _, _ in regions]
print(f"{len(regions)} regions ({sum(k.startswith('guide:') for k in keys)} guides, "
      f"{sum(k.startswith('promoter:') for k in keys)} promoters) x {len(tf)} factors", flush=True)


def one(item):
    name, acc = item
    url = f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz"
    hit = np.zeros(len(regions), bool)
    try:
        with urllib.request.urlopen(url, timeout=300) as fh:
            raw = fh.read()
        with gzip.open(io.BytesIO(raw), "rt") as g:
            for line in g:
                f = line.split("\t", 3)
                tgt = by_chrom.get(f[0])
                if not tgt:
                    continue
                s, e = int(f[1]), int(f[2])
                for rs, re_, i in tgt:
                    if e > rs and s < re_:
                        hit[i] = True
    except Exception as exc:                       # a missing or broken file must not
        print(f"  !! {name} ({acc}): {exc}", flush=True)   # abort the other 500
        return name, None
    return name, hit


res = {}
with ThreadPoolExecutor(max_workers=NTHREAD) as ex:
    for n, (name, hit) in enumerate(ex.map(one, sorted(tf.items())), 1):
        if hit is not None:
            res[name] = hit
        if n % 50 == 0:
            print(f"  {n}/{len(tf)} factors done", flush=True)

M = pd.DataFrame(res, index=keys).sort_index(axis=1)
print(f"{M.shape[1]} factors retrieved; mean occupancy {M.values.mean():.3f}")
g = M[M.index.str.startswith("guide:")].copy()
g.index = [i.split(":", 1)[1] for i in g.index]
p = M[M.index.str.startswith("promoter:")].copy()
p.index = [i.split(":", 1)[1] for i in p.index]
g.to_csv(f"{OUT}/guide_tf_occupancy.csv")
p.to_csv(f"{OUT}/promoter_tf_occupancy.csv")
print(f"wrote {OUT}/guide_tf_occupancy.csv {g.shape} and {OUT}/promoter_tf_occupancy.csv {p.shape}")
print("TF_OCCUPANCY_OK")
