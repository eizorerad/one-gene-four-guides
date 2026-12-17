"""Near-match search of CRISPR spacers in promoter windows (UCSC .2bit genome, GENCODE TSS)."""
from __future__ import annotations

import gzip
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd

# .2bit order: T=0, C=1, A=2, G=3; 4 marks N blocks.
CODE = {"T": 0, "C": 1, "A": 2, "G": 3}
LETTERS = np.array(list("TCAGN"))
COMPLEMENT = np.array([2, 3, 0, 1, 4], dtype=np.uint8)


def read_2bit(path: str | Path, chroms: list[str]) -> dict[str, np.ndarray]:
    """Return {chrom: uint8 codes}; soft-masking is ignored, N blocks become 4."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    signature, version, count, _ = struct.unpack("<IIII", bytes(data[:16]))
    if signature != 0x1A412743 or version != 0:
        raise ValueError(f"not a version-0 little-endian .2bit file: {path}")
    offset, index = 16, {}
    for _ in range(count):
        size = int(data[offset])
        name = bytes(data[offset + 1: offset + 1 + size]).decode()
        offset += 1 + size
        index[name] = struct.unpack("<I", bytes(data[offset:offset + 4]))[0]
        offset += 4
    unpack = np.array([[(b >> s) & 3 for s in (6, 4, 2, 0)] for b in range(256)], dtype=np.uint8)
    out = {}
    for chrom in chroms:
        o = index[chrom]
        dna_size, n_blocks = struct.unpack("<II", bytes(data[o:o + 8]))
        o += 8
        starts = np.frombuffer(bytes(data[o:o + 4 * n_blocks]), "<u4")
        sizes = np.frombuffer(bytes(data[o + 4 * n_blocks:o + 8 * n_blocks]), "<u4")
        o += 8 * n_blocks
        mask_blocks, = struct.unpack("<I", bytes(data[o:o + 4]))
        o += 4 + 8 * mask_blocks + 4
        seq = unpack[np.asarray(data[o:o + (dna_size + 3) // 4])].ravel()[:dna_size].copy()
        for s, n in zip(starts, sizes):
            seq[s:s + n] = 4
        out[chrom] = seq
    return out


def gencode_tss(gtf_gz: str | Path) -> pd.DataFrame:
    """One row per distinct transcript TSS: chrom, tss (1-based), strand, gene."""
    rows = []
    with gzip.open(gtf_gz, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] != "transcript":
                continue
            gene = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
            rows.append((f[0], int(f[3]) if f[6] == "+" else int(f[4]), f[6], gene))
    return pd.DataFrame(rows, columns=["chrom", "tss", "strand", "gene"]).drop_duplicates(ignore_index=True)


class PromoterWindows:
    """Merged +-half_width windows around every TSS of each gene, concatenated with N separators."""

    def __init__(self, tss: pd.DataFrame, genome: dict[str, np.ndarray], half_width: int = 500):
        pieces, owners, starts, chroms = [], [], [], []
        for (chrom, gene), group in tss.loc[tss.chrom.isin(list(genome))].groupby(["chrom", "gene"], sort=True):
            intervals = sorted((max(p - half_width, 1), p + half_width) for p in group.tss)
            merged = [list(intervals[0])]
            for s, e in intervals[1:]:
                if s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            for s, e in merged:
                pieces.append(genome[chrom][s - 1:e])
                owners.append(gene); starts.append(s); chroms.append(chrom)
        lengths = np.array([len(p) for p in pieces])
        self.seq = np.concatenate([np.append(p, 4).astype(np.uint8) for p in pieces])
        self.piece = np.repeat(np.arange(len(pieces)), lengths + 1)
        self.piece_start = np.concatenate([[0], np.cumsum(lengths + 1)[:-1]])
        self.owner = np.array(owners); self.start = np.array(starts); self.chrom = np.array(chroms)
        L = len(self.seq)
        # NGG PAM after a 20-nt protospacer on +; CCN before the reverse complement on -.
        self._plus = np.flatnonzero((self.seq[21:L - 2] == 3) & (self.seq[22:L - 1] == 3))
        self._minus = np.flatnonzero((self.seq[:L - 23] == 1) & (self.seq[1:L - 22] == 1))

    def scan(self, spacer: str, max_mismatches: int = 3) -> pd.DataFrame:
        """All NGG sites within max_mismatches of the 20-nt spacer (no bulges, no NAG PAMs).

        site_start is the 1-based genomic start of the 23-nt protospacer+PAM on the + strand."""
        s = np.array([CODE[b] for b in spacer.upper()], dtype=np.uint8)
        if len(s) != 20:
            raise ValueError("expected a 20-nt spacer")
        rows = []
        for cand, pattern, shift, strand in [(self._plus, s, 0, "+"), (self._minus, COMPLEMENT[s[::-1]], 3, "-")]:
            mm = np.zeros(len(cand), dtype=np.int8)
            for k in range(20):
                mm += self.seq[cand + shift + k] != pattern[k]
                if k in (7, 13):
                    keep = mm <= max_mismatches
                    cand, mm = cand[keep], mm[keep]
            keep = mm <= max_mismatches
            for pos, m in zip(cand[keep], mm[keep]):
                piece = self.piece[pos]
                site = self.seq[pos + shift:pos + shift + 20]
                if strand == "-":
                    site = COMPLEMENT[site[::-1]]
                genomic = self.start[piece] + pos - self.piece_start[piece]
                rows.append((self.owner[piece], self.chrom[piece], int(genomic), strand, int(m),
                             "".join(LETTERS[site])))
        return pd.DataFrame(rows, columns=["gene", "chrom", "site_start", "strand", "mismatches", "protospacer"])


def mark_mismatches(spacer: str, protospacer: str) -> str:
    """Spacer letters with mismatched positions in lower case."""
    return "".join(a if a == b else a.lower() for a, b in zip(spacer, protospacer))
