"""The Papalexi 2021 ECCITE-seq capture (THP-1, Cas9 knockout) for the Mixscape notebook series.

Helpers that the K562 code does not have: the exact genome match of the authors' 19-nt guide barcodes next to an NGG
PAM (stage-0b bridge), the coding-sequence position of a Cas9 cut, the control-pool admission rule at any cell budget,
and the coverage feasibility of a budget. The criterion itself (`same`, `other`, E, the closed form) is the frozen one of
`ogfg.external` and is not re-implemented here.
"""
from __future__ import annotations

import gzip
import re

import numpy as np
import pandas as pd
from scipy import optimize

from .external import OUR_POOL, POOL_TOLERANCE, THRESHOLD, predicted_same

# .2bit order (sequence_scan / guide_sequence): T=0, C=1, A=2, G=3; 4 marks N.
CODE = {"T": 0, "C": 1, "A": 2, "G": 3}
LETTERS = np.array(list("TCAGN"))
COMPLEMENT = np.array([2, 3, 0, 1, 4], dtype=np.uint8)


# ---------------------------------------------------------------------------------------------- stage 0b: bridge
def reverse_complement(sequence: str) -> str:
    return sequence.upper()[::-1].translate(str.maketrans("ACGT", "TGCA"))


def encode(sequence: str) -> int:
    code = 0
    for base in sequence.upper():
        code = (code << 2) | CODE[base]
    return code


def _codes(sequence: np.ndarray, starts: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    code = np.zeros(len(starts), dtype=np.uint64)
    usable = np.ones(len(starts), dtype=bool)
    for k in range(length):
        base = sequence[starts + k]
        usable &= base != 4
        code = (code << np.uint64(2)) | np.minimum(base, 3).astype(np.uint64)
    return code, usable


def _revcomp_codes(code: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros_like(code)
    for _ in range(length):
        out = (out << np.uint64(2)) | ((code & np.uint64(3)) ^ np.uint64(2))
        code = code >> np.uint64(2)
    return out


def scan_exact_pam(genome: dict[str, np.ndarray], queries: dict[str, str], gap: int = 0) -> pd.DataFrame:
    """Every exact genomic match of each query that ends `gap` bases before an NGG PAM, on either strand.

    `gap = 0`: the query is the PAM-proximal end of the protospacer (a 19-nt barcode = protospacer positions 2-20);
    `gap = 1`: the query is protospacer positions 1-19 of a 20-nt spacer. All queries must have one length L.
    Returns one row per (query, site): chrom, strand, `start` (0-based + strand start of the query), `pam_start`
    (0-based + strand start of the NGG or of the CCN) and `cut` (0-based + strand coordinate of the first base
    after the blunt Cas9 cut, 3 bp from the PAM)."""
    lengths = {len(q) for q in queries.values()}
    if len(lengths) != 1:
        raise ValueError("all queries must have the same length")
    L = lengths.pop()
    by_code: dict[int, list[str]] = {}
    for name, q in queries.items():
        by_code.setdefault(encode(q), []).append(name)
    wanted = np.array(sorted(by_code), dtype=np.uint64)
    names = [by_code[int(c)] for c in wanted]
    rows = []
    for chrom, seq in genome.items():
        n = len(seq)
        # + strand: query [p - gap - L, p - gap), PAM NGG at [p, p + 3): seq[p + 1] = seq[p + 2] = G
        p = np.flatnonzero((seq[1:n - 1] == 3) & (seq[2:n] == 3))
        p = p[p - gap - L >= 0]
        # - strand: CCN at [q, q + 3) on +; query reverse complement at [q + 3 + gap, q + 3 + gap + L)
        q = np.flatnonzero((seq[:n - 1] == 1) & (seq[1:n] == 1))
        q = q[q + 3 + gap + L <= n]
        for strand, pam, start in (("+", p, p - gap - L), ("-", q, q + 3 + gap)):
            code, usable = _codes(seq, start, L)
            if strand == "-":
                code = _revcomp_codes(code, L)
            index = np.searchsorted(wanted, code)
            hit = np.flatnonzero(usable & (wanted[np.minimum(index, len(wanted) - 1)] == code))
            for h in hit:
                cut = int(pam[h]) - 3 if strand == "+" else int(pam[h]) + 6
                for name in names[int(index[h])]:
                    rows.append((name, chrom, strand, int(start[h]), int(pam[h]), cut))
    return pd.DataFrame(rows, columns=["guide", "chrom", "strand", "start", "pam_start", "cut"])


def read_window(genome: dict[str, np.ndarray], chrom: str, start: int, end: int, strand: str) -> str:
    """Sequence of [start, end) (0-based) as read on `strand`."""
    window = genome[chrom][start:end]
    if strand == "-":
        window = COMPLEMENT[window[::-1]]
    return "".join(LETTERS[window])


# ---------------------------------------------------------------------------------------------- CDS position of a cut
def cds_table(gtf_gz, genes: set[str] | None = None) -> pd.DataFrame:
    """GENCODE CDS segments (1-based inclusive) with gene, transcript, exon number and tags."""
    rows = []
    with gzip.open(gtf_gz, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] != "CDS":
                continue
            gene = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
            if genes is not None and gene not in genes:
                continue
            tags = re.findall(r'tag "([^"]+)"', f[8])
            rows.append((gene, re.search(r'transcript_id "([^"]+)"', f[8]).group(1), f[0], int(f[3]), int(f[4]), f[6],
                         int(re.search(r"exon_number (\d+)", f[8]).group(1)), ";".join(tags)))
    return pd.DataFrame(rows, columns=["gene", "transcript", "chrom", "start", "end", "strand", "exon", "tags"])


def principal_transcript(cds: pd.DataFrame) -> dict[str, str]:
    """Per gene: the transcript with an `appris_principal*` tag and the longest CDS (ties: smallest ID); genes without
    an APPRIS principal take the longest basic CDS, then the longest CDS."""
    length = cds.assign(n=cds.end - cds.start + 1).groupby(["gene", "transcript"]).agg(
        n=("n", "sum"), tags=("tags", "first")).reset_index()
    out = {}
    for gene, g in length.groupby("gene"):
        for rule in (lambda t: "appris_principal" in t, lambda t: "basic" in t.split(";"), lambda t: True):
            sub = g[g.tags.map(rule)]
            if len(sub):
                out[gene] = sub.sort_values(["n", "transcript"], ascending=[False, True]).transcript.iloc[0]
                break
    return out


def cut_in_cds(cds: pd.DataFrame, gene: str, chrom: str, cut: int, transcript: str | None = None) -> dict:
    """Where a cut (0-based + strand index of the first base after it) falls in a gene's CDS.

    The cut lies between 1-based positions `cut` and `cut + 1`. It is *in* a CDS segment if both flanking bases are
    in the segment. Returns, for the given transcript (or any transcript of the gene if None), whether it is in the
    CDS, the exon, the coding position of the base 5' of the cut and the fraction of the coding length before it."""
    sub = cds[(cds.gene == gene) & (cds.chrom == chrom)]
    if transcript is not None:
        sub = sub[sub.transcript == transcript]
    left, right = cut, cut + 1          # 1-based bases flanking the cut
    inside = sub[(sub.start <= left) & (sub.end >= right)]
    any_overlap = bool(len(sub[(sub.start <= right) & (sub.end >= left)]))
    if transcript is None or not len(inside):
        return dict(in_cds=bool(len(inside)), touches_cds=any_overlap, exon=int(inside.exon.iloc[0]) if len(inside) else None,
                    coding_position=None, coding_length=None, coding_fraction=None,
                    transcripts=sorted(inside.transcript.unique().tolist()))
    segs = sub.sort_values("start", ascending=sub.strand.iloc[0] == "+")
    total = int((segs.end - segs.start + 1).sum())
    before = 0
    for _, s in segs.iterrows():
        if s.start <= left and s.end >= right:
            before += (left - s.start + 1) if s.strand == "+" else (s.end - right + 1)
            break
        before += s.end - s.start + 1
    return dict(in_cds=True, touches_cds=True, exon=int(inside.exon.iloc[0]), coding_position=int(before),
                coding_length=total, coding_fraction=before / total, transcripts=[transcript])


# ---------------------------------------------------------------------------------------------- control-pool gate
def inflation_at(pool: float, n_main: int, n_ref: int, ours: float = OUR_POOL, threshold: float = THRESHOLD) -> float:
    """`external.inflation` at any budget: rise of `same` at the threshold when pools of size `ours` are replaced by
    pools of size `pool`, at a build of `n_main` and a reference of `n_ref` guide cells. Equal per-cell noise in
    controls and guide cells; noise in units of the per-cell trace; the threshold signal is found at our pool size and
    the same budget."""
    def at(x, n):
        return float(predicted_same(x, 1 / n_main + 1 / n, 1 / n_ref + 1 / n))
    signal = optimize.brentq(lambda x: at(x, ours) - threshold, 1e-12, 10.0, xtol=1e-15)
    return at(signal, pool) - threshold


def minimum_pool_at(n_main: int, n_ref: int, tolerance: float = POOL_TOLERANCE, ours: float = OUR_POOL) -> float:
    """Pool size at which `inflation_at` equals the tolerance (831.39 at 120 + 60, as `external.minimum_pool`)."""
    return optimize.brentq(lambda n: inflation_at(n, n_main, n_ref, ours) - tolerance, 5.0, ours, xtol=1e-9)


def split_sizes(n: int, shares) -> list[int]:
    """Pool sizes of one control guide of n cells under `np.array_split` (equal shares) or cumulative shares."""
    shares = list(shares)
    if all(abs(s - shares[0]) < 1e-12 for s in shares):
        return [len(part) for part in np.array_split(np.arange(n), len(shares))]
    edges = np.floor(np.cumsum([0, *shares]) * n + 1e-9).astype(int)
    edges[-1] = n
    return [int(b - a) for a, b in zip(edges[:-1], edges[1:])]


# ---------------------------------------------------------------------------------------------- feasibility
def feasibility(per_guide: pd.DataFrame, need: int) -> pd.DataFrame:
    """Per target: guides, guides with at least `need` cells, the smallest guide, and whether all / >= 3 guides reach it.

    `per_guide` has columns target, Guide, cells."""
    g = per_guide.groupby("target").cells
    out = pd.DataFrame({"guides": g.size(), "guides_reaching": g.apply(lambda c: int((c >= need).sum())),
                        "smallest_guide": g.min(), "largest_guide": g.max()})
    out["all_reach"] = out.guides_reaching == out.guides
    out["at_least_three"] = out.guides_reaching >= 3
    return out.reset_index()


# ---------------------------------------------------------------------------------------------- NMD annotation (A1.7)
def exon_table(gtf_gz, transcripts: set[str]) -> pd.DataFrame:
    """All GENCODE `exon` records (UTRs included; 1-based inclusive) of the given transcripts."""
    rows = []
    with gzip.open(gtf_gz, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] != "exon":
                continue
            transcript = re.search(r'transcript_id "([^"]+)"', f[8]).group(1)
            if transcript not in transcripts:
                continue
            rows.append((transcript, f[0], int(f[3]), int(f[4]), f[6], int(re.search(r'exon_number "?(\d+)"?', f[8]).group(1))))
    return pd.DataFrame(rows, columns=["transcript", "chrom", "start", "end", "strand", "exon"])


def nmd_annotation(exons: pd.DataFrame, cut_left: int, window: int = 55) -> dict:
    """Where a cut falls on a transcript's spliced exon structure, and the annotation rule of A1.7.

    `exons`: the exon records of one transcript. The cut lies between 1-based genomic positions `cut_left` and
    `cut_left + 1`; the base 5' of the cut in transcript orientation is `cut_left` on + and `cut_left + 1` on −. Returns its
    spliced position (1-based), the exon holding it, the number of exons, the spliced position of the last exon–exon junction
    J (the junction follows base J), `upstream_of_last_junction` = J − position (negative inside the last exon), and
    `escape_prone` = cut in the last exon, or fewer than `window` nt upstream of the last junction (single-exon transcripts
    are escape-prone). An annotation proxy only: frame, indels, the premature stop and isoforms are unknown."""
    strand = exons.strand.iloc[0]
    ordered = exons.sort_values("start", ascending=(strand == "+")).reset_index(drop=True)
    base = cut_left if strand == "+" else cut_left + 1
    lengths = (ordered.end - ordered.start + 1).to_numpy()
    position, holder = None, None
    before = 0
    for i, r in ordered.iterrows():
        if r.start <= base <= r.end:
            offset = base - r.start + 1 if strand == "+" else r.end - base + 1
            position, holder = before + offset, i + 1
            break
        before += lengths[i]
    n = len(ordered)
    if position is None:
        return dict(in_exon=False, spliced_position=None, exon_index=None, exons=n, last_junction=None,
                    upstream_of_last_junction=None, escape_prone=None, transcript_length=int(lengths.sum()))
    if n == 1:
        return dict(in_exon=True, spliced_position=int(position), exon_index=1, exons=1, last_junction=None,
                    upstream_of_last_junction=None, escape_prone=True, transcript_length=int(lengths.sum()))
    junction = int(lengths[:-1].sum())
    upstream = junction - int(position)
    return dict(in_exon=True, spliced_position=int(position), exon_index=int(holder), exons=n, last_junction=junction,
                upstream_of_last_junction=upstream, escape_prone=bool(holder == n or upstream < window),
                transcript_length=int(lengths.sum()))
