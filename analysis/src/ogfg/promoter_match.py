"""Promoter-window sequence match search for module M4 of notebook 01.10 (decision 036).

What this module does, and what the result means
------------------------------------------------
A dCas9-KRAB guide can sit wherever a 20-nt protospacer followed by an NGG or NAG PAM resembles its spacer.
"Promoter window" here means +-W bases of a GENCODE v32 *transcript* TSS; "off-target" means *a sequence match
in such a window*, never occupancy and never repression -- there are no occupancy data in this project.

Two steps, built once and then reused for thousands of queries:

1. `build_candidates` enumerates EVERY candidate protospacer in the promoter windows: for both strands, every
   20-nt protospacer (in spacer orientation, i.e. reverse-complemented on the minus strand) immediately
   followed by NGG or NAG, anchored exactly as notebook 01.8 anchors it -- the *lower central base of the
   20-nt spacer* (the lower of the two central bases in genomic coordinates, i.e. the leftmost genomic base
   of the protospacer plus 9) must lie within the inclusive +-W of at least one v32 transcript TSS.
   The 20 bases are kept as a uint8 matrix (N x 20, codes T=0 C=1 A=2 G=3, spacer orientation) and, for speed,
   also as one 40-bit word per site; one extra base beyond the PAM-distal end is kept for DNA-bulge alignments.
   Each site carries chromosome, strand, PAM class, the 1-based left edge of the 23-mer, the anchor, and a
   compressed (CSR) map to the gene(s) whose promoter window covers the anchor together with the strand-oriented
   distance to that gene's nearest transcript TSS. A window can belong to several genes; all of them are kept.

2. `MatchIndex` is an inverted index over those words:
   * ungapped search, <= 3 mismatches: pigeonhole over 4 disjoint exact blocks of 5 nt. A 20-mer within 3
     mismatches of the query has at least one exact block, so the candidates of a query are the union of 4
     bucket ranges (counting-sort "code arrays" + offsets, i.e. O(hits) per query). A candidate found through
     block b is skipped when a lower-numbered block is also exact, so every site is visited once.
   * gapped search, <= 2 mismatches + exactly one bulge in the PAM-distal 10 nt (DNA bulge: the genomic
     segment has one extra, unpaired base; RNA bulge: the spacer has one extra, unpaired base). Whatever the
     bulge position in the PAM-distal 10 nt, the PAM-proximal 10 nt is gap-free, so a qualifying site has at
     most 2 mismatches in its PAM-proximal 10 nt. The candidates are therefore the exact and <= 2-mismatch
     neighbours of the query's PAM-proximal 10-mer, enumerated from a second bucket index over the 20-bit
     PAM-proximal code (436 bucket look-ups, vectorised). The surviving candidates are then aligned with
     exactly one gap at each admissible position.
     (Decision 036 row M4 and the task describe this filter as "3 exact blocks of 4 nt on the PAM-proximal
     12 nt". That filter is complete only while the PAM-proximal 12 nt is gap-free, which excludes bulges at
     the two innermost positions of the PAM-distal 10 nt; the PAM-proximal 10-mer neighbourhood used here is
     complete for the whole PAM-distal 10 nt, needs no third index, and yields ~40x fewer candidates.)

Every reported match carries: mismatches, bulge type (none/DNA/RNA), bulge position, PAM class, seed
(PAM-proximal 12 nt) mismatches, the strand-oriented distance to the TSS and the gene(s).

Conventions
-----------
* Base codes as in `ogfg.sequence_scan`: T=0, C=1, A=2, G=3, 4 marks N.
* Spacer positions are reported in the 01.7/01.8 convention: position 1 is spacer-distal, position 20 is
  PAM-proximal. Internally `j` counts from the PAM (j=0 is the base next to the PAM, j=19 the spacer-distal
  base), so position = 20 - j. A bulge in the PAM-distal 10 nt therefore has position 1..10.
* The packed word of a 20-mer puts spacer position 1 in the most significant 2 bits, so the PAM-proximal
  base pair sits in bits 0-1 (the same packing as `ogfg.offtarget_atlas.pack`).
* Distances are `(anchor - tss)` multiplied by +1 for a plus-strand gene and -1 for a minus-strand gene,
  as in notebook 01.8; both are 0-based/1-based agnostic because only the difference is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import numpy as np
import pandas as pd

from .sequence_scan import CODE, LETTERS, COMPLEMENT

SPACER_LENGTH = 20
SEED_LENGTH = 12                  # PAM-proximal bases called the seed in notebooks 01.7/01.8
PAM_CLASSES = ("NGG", "NAG")
BULGE_NAMES = ("none", "DNA", "RNA")
BULGE_REGION = 10                 # a bulge is allowed only in the PAM-distal 10 nt
BLOCK = 5                         # 4 disjoint blocks of 5 nt carry the <= 3-mismatch pigeonhole
N_BLOCKS = SPACER_LENGTH // BLOCK
PROX_BASES = 10                   # PAM-proximal bases that are gap-free for every admissible bulge
PROX_BITS = 2 * PROX_BASES
PROX_MASK = (1 << PROX_BITS) - 1
MAIN_CHROMS = tuple([f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"])

# Mismatches in a 5-base (10-bit) block of an XOR of two packed 20-mers: one per non-zero 2-bit pair.
_BLOCK_MM = np.array([sum(((c >> (2 * k)) & 3) != 0 for k in range(BLOCK)) for c in range(1 << (2 * BLOCK))],
                     dtype=np.uint8)


# --------------------------------------------------------------------------------------------------
# packing helpers (pure functions)
# --------------------------------------------------------------------------------------------------
def spacer_codes(spacer: str) -> np.ndarray:
    """The 20 base codes of a spacer, position 1 first (spacer-distal first)."""
    spacer = spacer.upper()
    if len(spacer) != SPACER_LENGTH or set(spacer) - set(CODE):
        raise ValueError("expected 20 unambiguous DNA bases")
    return np.array([CODE[b] for b in spacer], dtype=np.uint8)


def encode_spacer(spacer: str) -> int:
    """40-bit packed code of a 20-mer, spacer position 1 in the most significant bits."""
    word = 0
    for base in spacer_codes(spacer):
        word = (word << 2) | int(base)
    return word


def decode_word(word: int) -> str:
    """Inverse of `encode_spacer`."""
    return "".join(str(LETTERS[(int(word) >> (2 * k)) & 3]) for k in range(SPACER_LENGTH - 1, -1, -1))


def pack_bases(bases: np.ndarray) -> np.ndarray:
    """Pack a (M, 20) uint8 matrix (position 1 first) into M 40-bit words."""
    bases = np.asarray(bases)
    word = np.zeros(len(bases), dtype=np.uint64)
    for k in range(bases.shape[1]):
        word = (word << np.uint64(2)) | bases[:, k].astype(np.uint64)
    return word


def unpack_words(words: np.ndarray) -> np.ndarray:
    """Inverse of `pack_bases`: the (M, 20) uint8 matrix, position 1 first."""
    words = np.asarray(words, dtype=np.uint64)
    out = np.empty((len(words), SPACER_LENGTH), dtype=np.uint8)
    for k in range(SPACER_LENGTH):
        out[:, k] = (words >> np.uint64(2 * (SPACER_LENGTH - 1 - k))) & np.uint64(3)
    return out


def shuffled_spacer(spacer: str, rng: np.random.Generator) -> str:
    """A random permutation of the 20 bases (base composition preserved, dinucleotides not)."""
    return "".join(rng.permutation(list(spacer.upper())))


def mismatch_positions(spacer: str, protospacer: str) -> list[int]:
    """Mismatched positions in the 1..20 convention (1 = spacer-distal)."""
    return [i + 1 for i, (a, b) in enumerate(zip(spacer.upper(), protospacer.upper())) if a != b]


# --------------------------------------------------------------------------------------------------
# intervals
# --------------------------------------------------------------------------------------------------
def merge_intervals(starts, ends) -> tuple[np.ndarray, np.ndarray]:
    """Union of closed integer intervals, as sorted non-overlapping (starts, ends)."""
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if not len(starts):
        return starts, ends
    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    running = np.maximum.accumulate(e)
    opens = np.concatenate([[True], s[1:] > running[:-1] + 1])
    first = np.flatnonzero(opens)
    last = np.concatenate([first[1:] - 1, [len(s) - 1]])
    return s[first], running[last]


# --------------------------------------------------------------------------------------------------
# reference (slow, obviously correct) alignment used by the tests and for the final reporting
# --------------------------------------------------------------------------------------------------
def alignment_mismatches(spacer_pam_proximal: np.ndarray, site_pam_proximal: np.ndarray,
                         bulge: int, position: int) -> int | None:
    """Mismatches of one gapped or ungapped alignment, in PAM-proximal order.

    `spacer_pam_proximal` is the 20 spacer codes with the PAM-proximal base first; `site_pam_proximal` is the
    21 genomic codes with the PAM-proximal base first (the 21st is used by DNA bulges only). `bulge` is 0
    (none), 1 (DNA bulge: the unpaired base is genomic) or 2 (RNA bulge: the unpaired base is in the spacer);
    `position` is the 1..20 position of the unpaired base (ignored when bulge == 0). Returns None when the
    alignment is not admissible.
    """
    s, g = np.asarray(spacer_pam_proximal), np.asarray(site_pam_proximal)
    if bulge == 0:
        return int((s != g[:SPACER_LENGTH]).sum())
    j = SPACER_LENGTH - position                       # PAM-proximal index of the unpaired base
    if not SPACER_LENGTH - BULGE_REGION <= j <= SPACER_LENGTH - 1:
        return None
    if bulge == 1:                                     # genomic base g[j] is unpaired
        paired = np.concatenate([g[:j], g[j + 1:SPACER_LENGTH + 1]])
        return int((s != paired).sum())
    keep = np.concatenate([s[:j], s[j + 1:]])          # spacer base s[j] is unpaired
    return int((keep != g[:SPACER_LENGTH - 1]).sum())


def best_alignment(spacer: str, site_bases: np.ndarray, max_mismatches: int = 3,
                   max_bulge_mismatches: int = 2) -> dict | None:
    """Reference implementation of the per-site decision: the best admissible alignment, or None.

    `site_bases` holds 21 genomic codes in PAM-proximal order. Ungapped alignments win ties; among bulges the
    most PAM-distal position wins. Only used in tests and when a handful of hits are described in full.
    """
    s = spacer_codes(spacer)[::-1]                     # PAM-proximal order
    best = None
    ungapped = alignment_mismatches(s, site_bases, 0, 0)
    if ungapped is not None and ungapped <= max_mismatches:
        best = dict(mismatches=ungapped, bulge=0, position=0)
    for position in range(1, BULGE_REGION + 1):        # 1 is the most spacer-distal position
        for bulge in (1, 2):
            mm = alignment_mismatches(s, site_bases, bulge, position)
            if mm is None or mm > max_bulge_mismatches:
                continue
            if best is None or mm < best["mismatches"]:
                best = dict(mismatches=mm, bulge=bulge, position=position)
    return best


def seed_detail(spacer: str, site_bases: np.ndarray, bulge: int, position: int) -> dict:
    """Seed (PAM-proximal 12 nt) mismatches and whether the seed is intact, for one alignment."""
    s = spacer_codes(spacer)[::-1]
    g = np.asarray(site_bases)
    j = SPACER_LENGTH - position if bulge else -1
    if bulge == 0:
        pairs = list(zip(range(SPACER_LENGTH), range(SPACER_LENGTH)))
    elif bulge == 1:
        pairs = [(i, i) for i in range(j)] + [(i, i + 1) for i in range(j, SPACER_LENGTH)]
    else:
        pairs = [(i, i) for i in range(j)] + [(i, i - 1) for i in range(j + 1, SPACER_LENGTH)]
    seed_mm = sum(1 for si, gi in pairs if si < SEED_LENGTH and s[si] != g[gi])
    bulge_in_seed = bool(bulge and j < SEED_LENGTH)
    return dict(seed_mismatches=int(seed_mm), bulge_in_seed=bulge_in_seed,
                seed_intact=bool(seed_mm == 0 and not bulge_in_seed))


# --------------------------------------------------------------------------------------------------
# the candidate set
# --------------------------------------------------------------------------------------------------
@dataclass
class PromoterCandidates:
    """Every candidate protospacer of the promoter windows, with its gene map.

    `bases()` materialises the N x 20 uint8 store on demand; `words` is the equivalent packed form that the
    search uses (2.5x smaller, which matters at N ~ 6e7 for W = 1000 inside a shared 32 GB cgroup).
    """
    words: np.ndarray            # uint64 (N,)   packed 20-mer, spacer orientation, position 1 most significant
    extra: np.ndarray            # uint8  (N,)   one further base beyond the spacer-distal end (4 when absent/N)
    chrom_id: np.ndarray         # uint8  (N,)
    strand: np.ndarray           # uint8  (N,)   0 = +, 1 = -
    pam: np.ndarray              # uint8  (N,)   0 = NGG, 1 = NAG
    site_start: np.ndarray       # int32  (N,)   1-based left edge of the 23-mer on the + strand
    gene_ptr: np.ndarray         # int32  (N+1,) CSR offsets into gene_id / gene_distance
    gene_id: np.ndarray          # int32  (P,)
    gene_distance: np.ndarray    # int16  (P,)   strand-oriented distance anchor - nearest TSS of that gene
    chrom_names: tuple
    gene_names: np.ndarray
    half_width: int

    def __len__(self) -> int:
        return len(self.words)

    def anchor_of(self, index=None) -> np.ndarray:
        """1-based lower central base of the 20-nt spacer (derived, not stored, to save 4 bytes a site)."""
        start = self.site_start if index is None else self.site_start[index]
        strand = self.strand if index is None else self.strand[index]
        return start.astype(np.int64) + np.where(strand == 0, 9, 12)

    def bases(self, index=None) -> np.ndarray:
        """The (M, 20) uint8 protospacer matrix in spacer orientation (position 1 first)."""
        return unpack_words(self.words if index is None else self.words[index])

    def pam_proximal(self, index) -> np.ndarray:
        """The (M, 21) uint8 matrix in PAM-proximal order used by the alignments."""
        index = np.atleast_1d(np.asarray(index))
        return np.concatenate([self.bases(index)[:, ::-1], self.extra[index][:, None]], axis=1)

    def protospacers(self, index) -> list[str]:
        return ["".join(LETTERS[row]) for row in self.bases(np.atleast_1d(np.asarray(index)))]

    def genes_of(self, sites, half_width=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(site, gene_id, distance) of every (site, gene) pair of `sites` within `half_width` of a TSS."""
        sites = np.asarray(sites, dtype=np.int64)
        if not len(sites):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.astype(np.int32), empty.astype(np.int16)
        lo, hi = self.gene_ptr[sites].astype(np.int64), self.gene_ptr[sites + 1].astype(np.int64)
        flat = _expand_ranges(lo, hi)
        owner = np.repeat(sites, hi - lo)
        gene, distance = self.gene_id[flat], self.gene_distance[flat]
        if half_width is not None and half_width < self.half_width:
            keep = np.abs(distance.astype(np.int32)) <= half_width
            owner, gene, distance = owner[keep], gene[keep], distance[keep]
        return owner, gene, distance


def _expand_ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Concatenation of arange(lo[i], hi[i]) without a Python loop."""
    counts = (hi - lo).astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    ends = np.cumsum(counts)
    offset = np.repeat(lo - np.concatenate([[0], ends[:-1]]), counts)
    return offset + np.arange(total, dtype=np.int64)


def gene_tss_arrays(tss: pd.DataFrame, chroms=MAIN_CHROMS) -> pd.DataFrame:
    """One row per (gene, chromosome): the sorted distinct 0-based transcript TSS and the gene strand."""
    t = tss.loc[tss.chrom.isin(list(chroms))].drop_duplicates(["chrom", "tss", "gene"])
    rows = []
    for (chrom, gene), group in t.groupby(["chrom", "gene"], sort=True):
        positions = np.sort(group.tss.to_numpy().astype(np.int64) - 1)        # 0-based
        strand = 1 if (group.strand == "+").sum() >= (group.strand == "-").sum() else -1
        rows.append((gene, chrom, strand, positions))
    return pd.DataFrame(rows, columns=["gene", "chrom", "orientation", "tss0"])


def _chromosome_sites(seq: np.ndarray, tss0: np.ndarray, half_width: int):
    """Candidate sites of one chromosome: (anchor0, site_start0, strand, pam, word, extra), anchor-sorted."""
    length = len(seq)
    anchor_ok = np.zeros(length, dtype=bool)
    for position in tss0:
        anchor_ok[max(0, int(position) - half_width):min(length, int(position) + half_width + 1)] = True
    n_windows = length - 22                      # number of 23-mer start positions on the + strand
    if n_windows <= 0:
        return None
    pieces = []
    for strand in (0, 1):
        if strand == 0:
            # + strand: 20-nt protospacer then PAM; NGG or NAG means seq[p+22] == G and seq[p+21] in {G, A}.
            pam_second = seq[21:21 + n_windows]
            hit = (seq[22:22 + n_windows] == 3) & ((pam_second == 3) | (pam_second == 2))
            anchor_offset, proto_offset = 9, 0
        else:
            # - strand: the + strand reads CCN (NGG) or CTN (NAG), then the reverse complement of the spacer.
            pam_second = seq[1:1 + n_windows]
            hit = (seq[:n_windows] == 1) & ((pam_second == 1) | (pam_second == 0))
            anchor_offset, proto_offset = 12, 3
        hit &= anchor_ok[anchor_offset:anchor_offset + n_windows]
        start = np.flatnonzero(hit).astype(np.int64)
        if not len(start):
            continue
        # Only windows whose 20 protospacer bases are unambiguous enter the search (as in notebook 01.8).
        usable = np.ones(len(start), dtype=bool)
        for k in range(SPACER_LENGTH):
            usable &= seq[start + proto_offset + k] != 4
        start = start[usable]
        if not len(start):
            continue
        word = np.zeros(len(start), dtype=np.uint64)
        if strand == 0:
            for k in range(SPACER_LENGTH):                       # position k+1 of the spacer
                word = (word << np.uint64(2)) | seq[start + k].astype(np.uint64)
            # one base further from the PAM than spacer position 1, for the DNA-bulge alignments
            far = start - 1
            extra = np.where(far >= 0, seq[np.maximum(far, 0)], 4).astype(np.uint8)
        else:
            for k in range(SPACER_LENGTH):
                word = (word << np.uint64(2)) | COMPLEMENT[seq[start + 22 - k]].astype(np.uint64)
            far = start + 23
            extra = np.where(far < length, COMPLEMENT[seq[np.minimum(far, length - 1)]], 4).astype(np.uint8)
        pieces.append((start + anchor_offset, start, np.full(len(start), strand, np.uint8),
                       np.where(pam_second[start] == (3 if strand == 0 else 1), 0, 1).astype(np.uint8),
                       word, extra))
    if not pieces:
        return None
    columns = [np.concatenate([p[i] for p in pieces]) for i in range(6)]
    order = np.argsort(columns[0], kind="stable")
    return [c[order] for c in columns]


def build_candidates(genome, tss: pd.DataFrame, chroms=MAIN_CHROMS, half_width: int = 1000,
                     log=None) -> PromoterCandidates:
    """Enumerate the promoter-window protospacers of `chroms` and map them to genes.

    `genome` is either {chrom: uint8 codes} or a callable chrom -> uint8 codes (the script passes a callable
    that reads one chromosome of the .2bit at a time and frees it again, so the whole genome is never held).
    `tss` is `ogfg.sequence_scan.gencode_tss(...)`.
    """
    fetch = genome.get if hasattr(genome, "get") else genome
    chroms = [c for c in chroms if (c in genome if hasattr(genome, "get") else True)]
    genes = gene_tss_arrays(tss, chroms)
    gene_names = np.array(sorted(genes.gene.unique()))
    gene_number = {g: i for i, g in enumerate(gene_names)}
    per_chrom, blocks = {}, []
    offset = 0
    for chrom_id, chrom in enumerate(chroms):
        seq = fetch(chrom)
        if seq is None:
            continue
        rows = genes[genes.chrom == chrom]
        if not len(rows):
            del seq
            continue
        tss0 = np.sort(np.unique(np.concatenate(rows.tss0.tolist())))
        found = _chromosome_sites(seq, tss0, half_width)
        del seq
        if found is None:
            continue
        anchor0, start0, strand, pam, word, extra = found
        blocks.append(dict(chrom_id=chrom_id, n=len(word), word=word, extra=extra, strand=strand, pam=pam,
                           site_start=(start0 + 1).astype(np.int32)))
        per_chrom[chrom] = (offset, anchor0, rows)
        offset += len(word)
        if log:
            log(f"{chrom}: {len(word):,} promoter candidates (total {offset:,})")
    total = offset
    out = {}
    for name, dtype in (("word", np.uint64), ("extra", np.uint8), ("strand", np.uint8), ("pam", np.uint8),
                        ("site_start", np.int32)):
        out[name] = np.concatenate([b[name] for b in blocks]).astype(dtype, copy=False) if blocks \
            else np.empty(0, dtype)
        for b in blocks:                                   # free each field as soon as it is concatenated
            b[name] = None
    chrom_id = np.concatenate([np.full(b["n"], b["chrom_id"], np.uint8) for b in blocks]) if blocks \
        else np.empty(0, np.uint8)

    # (site, gene) pairs: per gene, the merged +-half_width windows of its own transcript TSS give a
    # contiguous range of anchor-sorted sites; two passes over those ranges build the CSR without a sort.
    ranges = []
    for chrom, (base, anchor0, rows) in per_chrom.items():
        for row in rows.itertuples():
            starts, ends = merge_intervals(row.tss0 - half_width, row.tss0 + half_width)
            lo = np.searchsorted(anchor0, starts, side="left")
            hi = np.searchsorted(anchor0, ends, side="right")
            keep = hi > lo
            for a, b in zip(lo[keep], hi[keep]):
                ranges.append((base + int(a), base + int(b), gene_number[row.gene]))
    counts = np.zeros(total + 1, dtype=np.int32)
    for lo, hi, _ in ranges:                               # difference array: gene g covers sites [lo, hi)
        counts[lo] += 1
        counts[hi] -= 1
    counts = np.cumsum(counts)[:total]
    gene_ptr = np.zeros(total + 1, dtype=np.int64)
    np.cumsum(counts, dtype=np.int64, out=gene_ptr[1:])
    pairs = int(gene_ptr[-1])
    gene_id = np.empty(pairs, dtype=np.int32)
    gene_distance = np.empty(pairs, dtype=np.int16)
    cursor = gene_ptr[:total].copy()
    del counts
    for chrom, (base, anchor0, rows) in per_chrom.items():
        for row in rows.itertuples():
            number = gene_number[row.gene]
            starts, ends = merge_intervals(row.tss0 - half_width, row.tss0 + half_width)
            lo = np.searchsorted(anchor0, starts, side="left")
            hi = np.searchsorted(anchor0, ends, side="right")
            for a, b in zip(lo, hi):
                if b <= a:
                    continue
                anchors = anchor0[a:b]
                nearest = _nearest(row.tss0, anchors)
                slot = cursor[base + a:base + b]
                gene_id[slot] = number
                gene_distance[slot] = (row.orientation * (anchors - nearest)).astype(np.int16)
                cursor[base + a:base + b] = slot + 1
    del cursor, ranges
    if log:
        log(f"{total:,} candidates, {pairs:,} (site, gene) pairs, {len(gene_names):,} genes")
    return PromoterCandidates(words=out["word"], extra=out["extra"], chrom_id=chrom_id, strand=out["strand"],
                              pam=out["pam"], site_start=out["site_start"],
                              gene_ptr=gene_ptr.astype(np.int32 if pairs < 2 ** 31 else np.int64),
                              gene_id=gene_id, gene_distance=gene_distance, chrom_names=tuple(chroms),
                              gene_names=gene_names, half_width=half_width)


def _nearest(sorted_tss: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """For each position the closest value of a sorted array."""
    right = np.searchsorted(sorted_tss, positions)
    left = np.clip(right - 1, 0, len(sorted_tss) - 1)
    right = np.clip(right, 0, len(sorted_tss) - 1)
    take_left = np.abs(positions - sorted_tss[left]) <= np.abs(sorted_tss[right] - positions)
    return np.where(take_left, sorted_tss[left], sorted_tss[right])


# --------------------------------------------------------------------------------------------------
# the inverted index and the search
# --------------------------------------------------------------------------------------------------
def _xor_patterns(radius: int, bases: int = PROX_BASES) -> tuple[np.ndarray, np.ndarray]:
    """All XOR patterns over `bases` 2-bit pairs with at most `radius` non-zero pairs, and their weights."""
    patterns, weights = [0], [0]
    for k in range(1, radius + 1):
        for places in itertools.combinations(range(bases), k):
            for values in itertools.product((1, 2, 3), repeat=k):
                patterns.append(sum(v << (2 * p) for p, v in zip(places, values)))
                weights.append(k)
    return np.array(patterns, dtype=np.uint64), np.array(weights, dtype=np.int8)


def _bucket_index(codes: np.ndarray, n_codes: int) -> tuple[np.ndarray, np.ndarray]:
    """Counting-sort bucket index: (offsets of length n_codes + 1, site numbers ordered by code)."""
    counts = np.bincount(codes, minlength=n_codes)
    offsets = np.zeros(n_codes + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    order = np.argsort(codes, kind="stable")
    return offsets, order.astype(np.int32 if len(codes) < 2 ** 31 else np.int64)


class MatchIndex:
    """Inverted index over the packed promoter candidates; one `search` per spacer.

    `scheme` picks how the candidates of the ungapped <= 3-mismatch pass are generated. Both are exact
    (they never miss a qualifying site) and they are checked against each other in the tests.
    * "blocks" (decision 036 row M4 and the default): 4 disjoint exact blocks of 5 nt; 4 bucket look-ups a
      query, at the cost of one int32 index array per block.
    * "proximal": the <= 3-mismatch neighbourhood of the PAM-proximal 10-mer, reusing the index that the
      bulge pass needs anyway; 3,676 vectorised bucket look-ups a query and 20 bytes a candidate less
      memory, which matters when the 32 GB cgroup is shared.
    """

    def __init__(self, candidates: PromoterCandidates, scheme: str = "blocks"):
        if scheme not in ("blocks", "proximal"):
            raise ValueError("scheme must be 'blocks' or 'proximal'")
        self.candidates = candidates
        self.scheme = scheme
        words = candidates.words
        self.block_offsets, self.block_index = [], []
        if scheme == "blocks":
            for b in range(N_BLOCKS):                 # block 0 is the PAM-proximal 5 nt
                codes = ((words >> np.uint64(2 * BLOCK * b))
                         & np.uint64((1 << (2 * BLOCK)) - 1)).astype(np.int32)
                offsets, order = _bucket_index(codes, 1 << (2 * BLOCK))
                self.block_offsets.append(offsets)
                self.block_index.append(order)
                del codes
        prox = (words & np.uint64(PROX_MASK)).astype(np.int32)
        self.prox_offsets, self.prox_index = _bucket_index(prox, 1 << PROX_BITS)
        del prox
        self.patterns, self.pattern_weights = _xor_patterns(2)
        self.wide_patterns = _xor_patterns(3)[0] if scheme == "proximal" else None

    # -- candidate generation ----------------------------------------------------------------------
    def _block_candidates(self, word: int, block: int) -> np.ndarray:
        key = (word >> (2 * BLOCK * block)) & ((1 << (2 * BLOCK)) - 1)
        lo, hi = self.block_offsets[block][key], self.block_offsets[block][key + 1]
        return self.block_index[block][lo:hi]

    def _neighbourhood(self, word: int, patterns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sites reachable from the query's PAM-proximal 10-mer by `patterns`, with the pattern weight."""
        keys = (np.uint64(word & PROX_MASK) ^ patterns).astype(np.int64)
        lo, hi = self.prox_offsets[keys], self.prox_offsets[keys + 1]
        flat = _expand_ranges(lo, hi)
        return self.prox_index[flat], hi - lo

    def _proximal_candidates(self, word: int) -> tuple[np.ndarray, np.ndarray]:
        """Sites whose PAM-proximal 10 nt differs from the query's in at most 2 bases, with that count."""
        cand, counts = self._neighbourhood(word, self.patterns)
        return cand, np.repeat(self.pattern_weights, counts)

    # -- the search --------------------------------------------------------------------------------
    def search(self, spacer: str, max_mismatches: int = 3, max_bulge_mismatches: int = 2,
               bulges: bool = True) -> dict:
        """Every promoter candidate within the search definition.

        Returns arrays `site`, `mismatches`, `bulge` (0 none, 1 DNA, 2 RNA) and `bulge_position` (1..10 in
        the 1 = spacer-distal convention, 0 without a bulge), sorted by site. A site that qualifies both
        ungapped and with a bulge gets BOTH rows, so that any sub-definition (for example "<= 3 mismatches,
        no bulge") is a plain row filter; `best_per_site` collapses them for reporting. Among bulged
        alignments of one site the fewest mismatches wins, then the most spacer-distal position, then a DNA
        bulge before an RNA bulge.
        """
        if max_mismatches > 3 and self.scheme == "proximal":
            raise ValueError("the 'proximal' scheme is complete only up to 3 mismatches")
        word = encode_spacer(spacer) if isinstance(spacer, str) else int(spacer)
        words = self.candidates.words
        qword = np.uint64(word)
        site_list, mm_list, bulge_list, pos_list = [], [], [], []

        # 1. ungapped, <= max_mismatches.
        if self.scheme == "blocks":
            # Pigeonhole: a 20-mer within 3 mismatches has at least one exact block among the 4 blocks of
            # 5 nt. A site is visited through its lowest exact block only, so no site is reported twice.
            batches = []
            for b in range(N_BLOCKS):
                cand = self._block_candidates(word, b)
                if not len(cand):
                    continue
                diff = words[cand] ^ qword
                keep = _mismatches40(diff) <= max_mismatches
                for a in range(b):
                    keep &= ((diff >> np.uint64(2 * BLOCK * a)) & np.uint64((1 << (2 * BLOCK)) - 1)) != 0
                batches.append((cand[keep], _mismatches40(diff[keep])))
        else:
            # The PAM-proximal 10 nt carries at most max_mismatches of a qualifying site, so the
            # <= 3-mismatch neighbourhood of the query's proximal 10-mer contains every candidate once.
            cand, _ = self._neighbourhood(word, self.wide_patterns)
            diff = words[cand] ^ qword
            keep = _mismatches40(diff) <= max_mismatches
            batches = [(cand[keep], _mismatches40(diff[keep]))]
        for cand, mismatches in batches:
            if len(cand):
                site_list.append(cand)
                mm_list.append(mismatches.astype(np.int8))
                bulge_list.append(np.zeros(len(cand), np.int8))
                pos_list.append(np.zeros(len(cand), np.int8))

        # 2. exactly one bulge in the PAM-distal 10 nt, <= max_bulge_mismatches mismatches.
        if bulges and max_bulge_mismatches >= 0:
            cand, prox_mm = self._proximal_candidates(word)
            keep = prox_mm <= max_bulge_mismatches
            cand, prox_mm = cand[keep], prox_mm[keep]
            if len(cand):
                best_mm = np.full(len(cand), 127, dtype=np.int8)
                best_type = np.zeros(len(cand), dtype=np.int8)
                best_pos = np.zeros(len(cand), dtype=np.int8)
                w = words[cand]
                # bits of the PAM-distal 11 genomic bases (10 from the word plus the extra base)
                distal = (w >> np.uint64(PROX_BITS)) | (self.candidates.extra[cand].astype(np.uint64)
                                                        << np.uint64(PROX_BITS))
                query_distal = np.uint64((word >> PROX_BITS) & PROX_MASK)
                for j in range(SPACER_LENGTH - 1, SPACER_LENGTH - BULGE_REGION - 1, -1):
                    low = np.uint64((1 << (2 * (j - PROX_BASES))) - 1)   # pairs below the bulge stay in place
                    # DNA bulge: the genomic base at PAM-proximal index j is unpaired, the rest shifts down.
                    aligned = (distal & low) | ((distal >> np.uint64(2)) & np.uint64(PROX_MASK) & ~low)
                    mm = prox_mm + _mismatches20(aligned ^ query_distal)
                    _take(best_mm, best_type, best_pos, mm, 1, SPACER_LENGTH - j, max_bulge_mismatches)
                    # RNA bulge: the spacer base at PAM-proximal index j is unpaired; 9 pairs remain.
                    short = np.uint64((1 << (2 * (PROX_BASES - 1))) - 1)
                    held = (query_distal & low) | ((query_distal >> np.uint64(2)) & short & ~low)
                    mm = prox_mm + _mismatches20((distal & short) ^ held)
                    _take(best_mm, best_type, best_pos, mm, 2, SPACER_LENGTH - j, max_bulge_mismatches)
                found = best_mm <= max_bulge_mismatches
                if found.any():
                    site_list.append(cand[found])
                    mm_list.append(best_mm[found])
                    bulge_list.append(best_type[found])
                    pos_list.append(best_pos[found])

        if not site_list:
            return dict(site=np.empty(0, np.int64), mismatches=np.empty(0, np.int8),
                        bulge=np.empty(0, np.int8), bulge_position=np.empty(0, np.int8))
        site = np.concatenate(site_list).astype(np.int64)
        mm = np.concatenate(mm_list)
        bulge = np.concatenate(bulge_list)
        position = np.concatenate(pos_list)
        order = np.lexsort((position, bulge, mm, site))      # ungapped row first within a site
        return dict(site=site[order], mismatches=mm[order], bulge=bulge[order],
                    bulge_position=position[order])


def _take(best_mm, best_type, best_pos, mm, bulge, position, limit):
    """Keep the better of the current best alignment and a new hypothesis (in place)."""
    better = (mm < best_mm) & (mm <= limit)
    if better.any():
        best_mm[better] = mm[better].astype(np.int8)
        best_type[better] = bulge
        best_pos[better] = position


def _mismatches40(diff: np.ndarray) -> np.ndarray:
    """Mismatching bases of an XOR of two packed 20-mers."""
    m = np.uint64((1 << (2 * BLOCK)) - 1)
    return (_BLOCK_MM[diff & m].astype(np.int16) + _BLOCK_MM[(diff >> np.uint64(10)) & m]
            + _BLOCK_MM[(diff >> np.uint64(20)) & m] + _BLOCK_MM[(diff >> np.uint64(30)) & m])


def _mismatches20(diff: np.ndarray) -> np.ndarray:
    """Mismatching bases of an XOR of two packed 10-mers (bits above 19 must be zero)."""
    m = np.uint64((1 << (2 * BLOCK)) - 1)
    return (_BLOCK_MM[diff & m].astype(np.int16) + _BLOCK_MM[(diff >> np.uint64(10)) & m])


# --------------------------------------------------------------------------------------------------
# turning hits into genes and into per-guide statistics
# --------------------------------------------------------------------------------------------------
def best_per_site(hits: dict) -> dict:
    """One row per site: the ungapped alignment wins ties, then the fewest mismatches."""
    site = hits["site"]
    if not len(site):
        return hits
    order = np.lexsort((hits["bulge_position"], hits["bulge"], hits["mismatches"], site))
    first = order[np.concatenate([[True], site[order][1:] != site[order][:-1]])]
    return {k: v[first] for k, v in hits.items()}


def selected(hits: dict, pam: np.ndarray, max_mismatches: int = 3, max_bulge_mismatches: int = 2,
             allow_bulge: bool = True, ngg_only: bool = False) -> np.ndarray:
    """Mask of the hits that satisfy one match definition (PAM class and mismatch/bulge budget)."""
    ok = np.where(hits["bulge"] == 0, hits["mismatches"] <= max_mismatches,
                  allow_bulge & (hits["mismatches"] <= max_bulge_mismatches))
    if ngg_only:
        ok = ok & (pam[hits["site"]] == 0)
    return ok


def matched_genes(candidates: PromoterCandidates, hits: dict, half_width: int, **definition) -> np.ndarray:
    """Sorted unique gene numbers with at least one match under one definition."""
    mask = selected(hits, candidates.pam, **definition)
    sites = hits["site"][mask]
    if not len(sites):
        return np.empty(0, dtype=np.int32)
    _, gene, _ = candidates.genes_of(sites, half_width)
    return np.unique(gene)


DEFINITIONS = {
    # name: (half_width, keyword arguments of `selected`)  -- primary first, then the sensitivity variants
    "primary": (500, dict(max_mismatches=3, max_bulge_mismatches=2, allow_bulge=True, ngg_only=False)),
    "w1000": (1000, dict(max_mismatches=3, max_bulge_mismatches=2, allow_bulge=True, ngg_only=False)),
    "ngg_only": (500, dict(max_mismatches=3, max_bulge_mismatches=2, allow_bulge=True, ngg_only=True)),
    "mm3_only": (500, dict(max_mismatches=3, max_bulge_mismatches=-1, allow_bulge=False, ngg_only=False)),
    "mm2_only": (500, dict(max_mismatches=2, max_bulge_mismatches=-1, allow_bulge=False, ngg_only=False)),
}


def genes_by_definition(candidates: PromoterCandidates, hits: dict,
                        definitions=None) -> dict[str, np.ndarray]:
    """The matched gene numbers of one spacer under every match definition."""
    out = {}
    for name, (half_width, keywords) in (definitions or DEFINITIONS).items():
        out[name] = matched_genes(candidates, hits, half_width, **keywords)
    return out


def match_class(mismatches: int, bulge: int) -> str:
    """Descriptive class of a best match (no model is fitted; decision 036 wording rule)."""
    if bulge:
        return "bulge"
    return "0-1 mismatches" if mismatches <= 1 else f"{mismatches} mismatches"


def one_sided_p(observed: int, null: np.ndarray) -> float:
    """(1 + #{null >= observed}) / (1 + K), the resolution-limited one-sided p of decision 036."""
    null = np.asarray(null)
    return float((1 + int((null >= observed).sum())) / (1 + len(null)))


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (used for the confirmatory family F1 of decision 036)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out
