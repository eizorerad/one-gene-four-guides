"""Independent exploratory off-target atlas. See decision 033; no occupancy inference.

Coordinates: genomic 0-based half-open internally; site_start is 1-based left
edge of the full 23-mer; position 1 is spacer-distal, position 20 PAM-proximal.
"""
from __future__ import annotations
from collections import Counter
import ctypes
import hashlib
from pathlib import Path
import struct
import subprocess
import numpy as np
import pandas as pd
from scipy import stats
from ogfg.sequence_scan import CODE, LETTERS, read_2bit, gencode_tss

PAMS = ("NGG", "NAG")
SEED = 20261021


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def chromosome_names(path):
    with Path(path).open("rb") as f:
        signature, version, n, _ = struct.unpack("<IIII", f.read(16))
        if signature != 0x1A412743 or version != 0:
            raise ValueError("expected little-endian version-0 2bit")
        names = []
        for _ in range(n):
            size = f.read(1)[0]
            names.append(f.read(size).decode())
            f.read(4)
    return names


def pack(spacer):
    if len(spacer) != 20 or set(spacer) - set(CODE):
        raise ValueError("expected 20 unambiguous DNA bases")
    word = 0
    for base in spacer:
        word = (word << 2) | CODE[base]
    return word


def unpack(word):
    return "".join(str(LETTERS[(int(word) >> (2 * k)) & 3]) for k in range(19, -1, -1))


def sequence_features(seq):
    runs = [len(s) for s in __import__("re").findall(r"[GC]+", seq)]
    homoruns = [len(s) for s in __import__("re").findall(r"G+|C+", seq)]
    return dict(gc=(seq.count("G") + seq.count("C")) / len(seq),
                longest_gc_run=max(runs, default=0), longest_g_or_c_run=max(homoruns, default=0),
                cpg=sum(seq[i:i+2] == "CG" for i in range(len(seq)-1)),
                seed_gc=sum(c in "GC" for c in seq[-12:]) / 12)


def mismatch_features(query, site):
    positions = [i + 1 for i, (a, b) in enumerate(zip(query, site)) if a != b]
    penalty = sum(1 if p <= 8 else 2 if p <= 12 else 3 for p in positions)
    return dict(mismatch_positions=";".join(map(str, positions)), seed_mismatches=sum(p >= 9 for p in positions),
                proximal8_mismatches=sum(p >= 13 for p in positions), weighted_penalty=penalty,
                position_score=float(np.exp(-penalty)))


def dinucleotide_shuffle(seq, rng):
    """Uniform exact directed-edge shuffle conditional on the original endpoints.

    Randomly order outgoing edges (including labelled duplicate edges), walk from
    the original first base and reject incomplete walks. Every valid nucleotide
    string corresponds to the same product of duplicate-edge factorials, so the
    accepted strings are uniform over the finite conditional sequence set.
    Identity and repeated shuffles remain valid draws; report their frequency.
    """
    adjacency = {b: [] for b in "ACGT"}
    for a, b in zip(seq[:-1], seq[1:]):
        adjacency[a].append(b)
    while True:
        edges = {b: list(rng.permutation(v)) for b, v in adjacency.items()}
        out = [seq[0]]
        for _ in range(len(seq)-1):
            if not edges[out[-1]]:
                break
            out.append(edges[out[-1]].pop())
        if len(out) == len(seq) and out[-1] == seq[-1]:
            return "".join(out)


def make_queries(guides, draws=64):
    rows = [dict(query=i, guide_id=r.guide_id, kind="real", draw=-1, spacer=r.spacer)
            for i, r in enumerate(guides.itertuples())]
    for gi, r in enumerate(guides.itertuples()):
        for tag, kind in enumerate(("mono", "dinuc"), 1):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, gi, tag]))
            for draw in range(draws):
                spacer = ("".join(rng.permutation(list(r.spacer))) if kind == "mono"
                          else dinucleotide_shuffle(r.spacer, rng))
                assert Counter(spacer) == Counter(r.spacer)
                if kind == "dinuc":
                    assert Counter(zip(spacer[:-1], spacer[1:])) == Counter(zip(r.spacer[:-1], r.spacer[1:]))
                rows.append(dict(query=len(rows), guide_id=r.guide_id, kind=kind, draw=draw, spacer=spacer))
    return pd.DataFrame(rows)


def compile_scanner(cache):
    source = Path(__file__).with_name("offtarget_atlas_scan.cpp")
    library = Path(cache) / ("atlas_scan_" + sha256(source)[:16] + ".so")
    if not library.exists():
        subprocess.run(["g++", "-O3", "-march=x86-64-v2", "-mpopcnt", "-std=c++17", "-fopenmp",
                        "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    array = np.ctypeslib.ndpointer
    lib.atlas_scan.argtypes = [array(np.uint8, flags="C_CONTIGUOUS"), ctypes.c_uint32, ctypes.c_uint32,
                              array(np.uint8, flags="C_CONTIGUOUS"), array(np.uint64, flags="C_CONTIGUOUS"),
                              ctypes.c_uint32, ctypes.c_uint32, array(np.uint64, flags="C_CONTIGUOUS"),
                              ctypes.c_char_p, ctypes.c_int]
    lib.atlas_scan.restype = ctypes.c_int
    return lib, library


def promoter_mask(length, positions, half_width=1000):
    mask = np.zeros(length, dtype=np.uint8)
    for tss in positions:
        p = int(tss)-1
        mask[max(0,p-half_width):min(length,p+half_width+1)] = 1
    return mask


def scan_chunk(seq, mask, queries, cache, nstarts=None, threads=4):
    lib, _ = compile_scanner(cache)
    counts = np.zeros((len(queries),2,5,2), dtype=np.uint64)
    words = np.array([pack(s) for s in queries.spacer], dtype=np.uint64)
    hitfile = Path(cache) / "chunk_hits.tsv"
    nreal = int((queries.kind == "real").sum())
    n = lib.atlas_scan(np.ascontiguousarray(seq),len(seq),max(0,len(seq)-22) if nstarts is None else nstarts,
                       np.ascontiguousarray(mask),words,len(words),nreal,counts,str(hitfile).encode(),threads)
    if n < 0:
        raise OSError("could not write scanner hits")
    columns = ["query","position0","word","pam_class_code","strand_code","mismatches","promoter_union"]
    hits = pd.read_csv(hitfile, sep="\t", names=columns) if hitfile.stat().st_size else pd.DataFrame(columns=columns)
    return counts, hits, n


def bootstrap_correlation(frame, x, y, within=False, draws=2000):
    """Percentile gene-cluster bootstrap, conditional on this selected panel."""
    f = frame[["gene",x,y]].dropna().copy()
    if within:
        # Spearman residuals: rank each variable over guides, then remove gene mean.
        f[x] = stats.rankdata(f[x]); f[y] = stats.rankdata(f[y])
        f[[x,y]] -= f.groupby("gene")[[x,y]].transform("mean")
        corr = lambda a: float(np.corrcoef(a[x],a[y])[0,1])
    else:
        corr = lambda a: float(stats.spearmanr(a[x],a[y]).statistic)
    groups = [g for _,g in f.groupby("gene",sort=True)]
    rng = np.random.default_rng(SEED+81)
    boot = [corr(pd.concat([groups[i] for i in rng.integers(len(groups),size=len(groups))])) for _ in range(draws)]
    return dict(feature=x, outcome=y, within_gene=within, estimate=corr(f),
                low=float(np.nanquantile(boot,.025)),high=float(np.nanquantile(boot,.975)),
                gene_clusters=len(groups),guides=len(f),bootstrap_draws=draws)
