"""Guides as sequences (notebook 01.7): composition, genome-wide seed sites, anatomy of near-matches.

A SpCas9 guide binds a 20-nt protospacer followed by an NGG PAM. The 12 nt next to the PAM are the seed: a
mismatch there usually prevents binding, while mismatches at the far (5') end are often tolerated. So a guide can
sit wherever the seed matches, and a guide whose seed is GC-rich or repetitive has more such places. These
functions measure that from the sequence alone; whether dCas9-KRAB actually represses a gene at such a place is a
separate question, which the notebook answers with the measured response.

`sequence_scan.py` holds the promoter near-match search used by notebooks 01.5 and 01.6b; this module adds the
whole-genome seed search, the composition measures and the seed/distal split of mismatches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# .2bit order, as in sequence_scan: T=0, C=1, A=2, G=3; 4 marks N.
CODE = {"T": 0, "C": 1, "A": 2, "G": 3}
LETTERS = np.array(list("TCAGN"))
COMPLEMENT = np.array([2, 3, 0, 1, 4], dtype=np.uint8)
SEED_LENGTH = 12          # PAM-proximal bases; Hartman et al. 2026 call seed off-targets by the same window
SPACER_LENGTH = 20


def reverse_complement(sequence: str) -> str:
    return sequence.upper()[::-1].translate(str.maketrans("ACGT", "TGCA"))


def seed_of(spacer: str, seed_length: int = SEED_LENGTH) -> str:
    """The PAM-proximal part of the spacer (its 3' end)."""
    if len(spacer) != SPACER_LENGTH:
        raise ValueError("expected a 20-nt spacer")
    return spacer.upper()[-seed_length:]


def longest_period_run(sequence: str, period: int) -> int:
    """Length of the longest stretch that repeats with this period (period 1 is a homopolymer)."""
    best = run = min(period, len(sequence))
    for i in range(period, len(sequence)):
        run = run + 1 if sequence[i] == sequence[i - period] else period
        best = max(best, run)
    return min(best, len(sequence))


def composition(spacer: str, seed_length: int = SEED_LENGTH) -> dict:
    """Sequence measures of one spacer: GC, CpG, repetitiveness, and how many distinct 3-mers it holds."""
    spacer = spacer.upper()
    if len(spacer) != SPACER_LENGTH:
        raise ValueError("expected a 20-nt spacer")
    seed = seed_of(spacer, seed_length)
    three_mers = [spacer[i:i + 3] for i in range(len(spacer) - 2)]
    counts = {m: three_mers.count(m) for m in set(three_mers)}
    top = max(sorted(counts), key=counts.get)
    return {"gc": (spacer.count("G") + spacer.count("C")) / len(spacer),
            "gc_seed": (seed.count("G") + seed.count("C")) / len(seed),
            "cpg": spacer.count("CG"),
            "longest_homopolymer": longest_period_run(spacer, 1),
            "longest_repeat_2": longest_period_run(spacer, 2),
            "longest_repeat_3": longest_period_run(spacer, 3),
            "distinct_3mers": len(counts),
            "most_repeated_3mer": top,
            "most_repeated_3mer_count": counts[top]}


def mismatch_split(spacer: str, protospacer: str, seed_length: int = SEED_LENGTH) -> tuple[int, int]:
    """(mismatches inside the seed, mismatches outside it) between a spacer and a protospacer of equal length."""
    if len(spacer) != len(protospacer):
        raise ValueError("spacer and protospacer must have the same length")
    differ = [a != b for a, b in zip(spacer.upper(), protospacer.upper())]
    return int(sum(differ[-seed_length:])), int(sum(differ[:-seed_length]))


def encode(sequence: str) -> int:
    """2-bit code of a sequence, first base most significant (the coding of the .2bit genome)."""
    code = 0
    for base in sequence.upper():
        code = (code << 2) | CODE[base]
    return code


def _codes_at(sequence: np.ndarray, starts: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """2-bit codes of `length` bases from each start, and a mask of the windows free of N."""
    code = np.zeros(len(starts), dtype=np.uint64)
    usable = np.ones(len(starts), dtype=bool)
    for k in range(length):
        base = sequence[starts + k]
        usable &= base != 4
        code = (code << np.uint64(2)) | np.minimum(base, 3).astype(np.uint64)
    return code, usable


def _reverse_complement_codes(code: np.ndarray, length: int) -> np.ndarray:
    """Reverse-complement 2-bit codes (complement is the code XOR 2; reversal swaps the order of the bases)."""
    out = np.zeros_like(code)
    for _ in range(length):
        out = (out << np.uint64(2)) | ((code & np.uint64(3)) ^ np.uint64(2))
        code = code >> np.uint64(2)
    return out


def pam_windows(sequence: np.ndarray) -> dict[str, np.ndarray]:
    """Starts (0-based, + strand) of every 23-nt protospacer+PAM window with an NGG PAM, per strand.

    On the + strand the window reads protospacer then NGG. A guide on the - strand reads, on the + strand,
    CCN followed by the reverse complement of its protospacer."""
    n = len(sequence)
    plus = np.flatnonzero((sequence[SPACER_LENGTH + 1:n - 1] == 3) & (sequence[SPACER_LENGTH + 2:n] == 3))
    minus = np.flatnonzero((sequence[:n - SPACER_LENGTH - 2] == 1) & (sequence[1:n - SPACER_LENGTH - 1] == 1))
    return {"+": plus, "-": minus}


class PromoterIntervals:
    """Merged ±half_width windows around every TSS of each gene, searchable by genomic position."""

    def __init__(self, tss: pd.DataFrame, half_width: int = 500):
        self.half_width = half_width
        self.by_chrom: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.depth = 1
        for chrom, group in tss.groupby("chrom", sort=True):
            intervals = []
            for gene, positions in group.groupby("gene").tss:
                spans = sorted((max(int(p) - half_width, 1), int(p) + half_width) for p in positions)
                merged = [list(spans[0])]
                for start, end in spans[1:]:
                    if start <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], end)
                    else:
                        merged.append([start, end])
                intervals += [(start, end, gene) for start, end in merged]
            intervals.sort()
            starts = np.array([i[0] for i in intervals], dtype=np.int64)
            ends = np.array([i[1] for i in intervals], dtype=np.int64)
            genes = np.array([i[2] for i in intervals], dtype=object)
            self.by_chrom[chrom] = (starts, ends, genes)
            if len(starts):
                longest = int((ends - starts).max())
                earliest = np.searchsorted(starts, starts - longest, side="left")
                self.depth = max(self.depth, int((np.arange(len(starts)) - earliest).max()) + 1)

    def _candidates(self, chrom: str, positions: np.ndarray):
        """Yield (step, interval index, mask of positions this step covers) for the overlapping intervals."""
        starts, ends, _ = self.by_chrom[chrom]
        index = np.searchsorted(starts, positions, side="right") - 1
        for step in range(self.depth):
            candidate = index - step
            inside = candidate >= 0
            safe = np.maximum(candidate, 0)
            inside &= (starts[safe] <= positions) & (ends[safe] >= positions)
            yield candidate, inside

    def contains(self, chrom: str, positions: np.ndarray) -> np.ndarray:
        """Whether each position lies in any promoter window of this chromosome."""
        positions = np.asarray(positions, dtype=np.int64)
        out = np.zeros(len(positions), dtype=bool)
        if chrom not in self.by_chrom or not len(positions):
            return out
        for _, inside in self._candidates(chrom, positions):
            out |= inside
        return out

    def genes_at(self, chrom: str, positions: np.ndarray) -> list[list[str]]:
        """The genes whose promoter window contains each position (an empty list when none does)."""
        positions = np.asarray(positions, dtype=np.int64)
        out: list[list[str]] = [[] for _ in positions]
        if chrom not in self.by_chrom or not len(positions):
            return out
        _, _, genes = self.by_chrom[chrom]
        for candidate, inside in self._candidates(chrom, positions):
            for position in np.flatnonzero(inside):
                gene = genes[candidate[position]]
                if gene not in out[position]:
                    out[position].append(gene)
        return [sorted(found) for found in out]


def scan_genome(genome: dict[str, np.ndarray], spacers: dict[str, str],
                promoters: PromoterIntervals | None = None,
                seed_length: int = SEED_LENGTH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find every NGG site in the genome whose seed matches a guide's seed exactly.

    Returns (counts, sites). `counts` has one row per guide: how many such sites exist on each strand and how
    many lie in a promoter window. `sites` describes the promoter sites only (one row per guide and site), with
    the 20-nt protospacer as the guide reads it and the mismatches outside the seed; without `promoters` it is
    empty. Guides that share a seed — near-identical sibling guides do — each get their own rows."""
    by_code: dict[int, list[str]] = {}
    for name, spacer in spacers.items():
        by_code.setdefault(encode(seed_of(spacer, seed_length)), []).append(name)
    wanted = np.array(sorted(by_code), dtype=np.uint64)
    names_of_code = [by_code[int(c)] for c in wanted]
    totals = {name: {"sites_plus": 0, "sites_minus": 0, "sites_in_promoters": 0} for name in spacers}
    rows = []
    for chrom, sequence in genome.items():
        for strand, starts in pam_windows(sequence).items():
            protospacer_start = starts + (0 if strand == "+" else 3)
            seed_start = protospacer_start + (SPACER_LENGTH - seed_length if strand == "+" else 0)
            code, usable = _codes_at(sequence, seed_start, seed_length)
            if strand == "-":
                code = _reverse_complement_codes(code, seed_length)
            index = np.searchsorted(wanted, code)
            matched = usable & (wanted[np.minimum(index, len(wanted) - 1)] == code)
            hits = np.flatnonzero(matched)
            if not len(hits):
                continue
            per_code = np.bincount(index[hits], minlength=len(wanted))
            column = "sites_plus" if strand == "+" else "sites_minus"
            for position, number in enumerate(per_code):
                for name in names_of_code[position]:
                    totals[name][column] += int(number)
            if promoters is None:
                continue
            middle = protospacer_start[hits] + 1 + SPACER_LENGTH // 2       # 1-based midpoint of the protospacer
            inside = promoters.contains(chrom, middle)
            if not inside.any():
                continue
            kept = np.flatnonzero(inside)
            genes_found = promoters.genes_at(chrom, middle[kept])
            for position, genes in zip(kept, genes_found):
                hit = hits[position]
                window = sequence[protospacer_start[hit]: protospacer_start[hit] + SPACER_LENGTH]
                if strand == "-":
                    window = COMPLEMENT[window[::-1]]
                protospacer = "".join(LETTERS[window])
                for name in names_of_code[int(index[hit])]:
                    seed_mismatches, distal = mismatch_split(spacers[name], protospacer, seed_length)
                    assert seed_mismatches == 0, (name, protospacer)
                    totals[name]["sites_in_promoters"] += 1
                    rows.append((name, chrom, int(starts[hit]) + 1, strand, protospacer, distal,
                                 ";".join(sorted(genes))))
    counts = pd.DataFrame(totals).T.rename_axis("guide_id").reset_index()
    counts["sites_genome"] = counts.sites_plus + counts.sites_minus
    sites = pd.DataFrame(rows, columns=["guide_id", "chrom", "site_start", "strand", "protospacer",
                                        "mismatches_outside_seed", "promoter_genes"])
    return counts, sites
