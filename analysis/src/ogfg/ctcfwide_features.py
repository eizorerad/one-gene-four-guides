"""Footprint features of the external CTCF task (decision 502 §5 with Amendment 1 §A1.3).

Built on `ogfg.ctcf_features` (01.11), whose functions are reused unchanged. New here: footprint coordinates for the
Mixscale (Dolcetto) and THP-1 guides, the per-experiment **percentile rank** over a common footprint universe with
no-signal footprints at 0, and the line consensus of ranks. Coordinates follow `ctcf_features`: intervals 0-based
half-open, guide and TSS positions 1-based.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ctcf_features as cf

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
# `read_2bit` returns the 2bit file's own codes T=0, C=1, A=2, G=3, N=4 (`ogfg.sequence_scan.LETTERS`); decoding them
# as "ACGTN" scrambles the sequence (the error found in scripts/ctcf/features.py, decision 504).
from .sequence_scan import LETTERS  # noqa: E402


def footprint_0(spacer_start: int, spacer_end: int, pam_start: int, pam_end: int) -> tuple[int, int]:
    """Spacer + PAM (1-based inclusive coordinates) as one 0-based half-open interval."""
    return cf.zero_based(min(spacer_start, pam_start), max(spacer_end, pam_end))


def thp1_footprint(cut_left: int, strand: str) -> dict:
    """Spacer and PAM of a THP-1 guide from the 1-based base left of its Cas9 cut (3 bp 5' of the PAM).

    + strand: spacer [cut-16, cut+3], PAM [cut+4, cut+6]; - strand: PAM [cut-5, cut-3], spacer [cut-2, cut+17]
    (1-based inclusive). The caller verifies the sequence against the genome."""
    c = int(cut_left)
    if strand == "+":
        return dict(spacer_start=c - 16, spacer_end=c + 3, pam_start=c + 4, pam_end=c + 6)
    if strand == "-":
        return dict(spacer_start=c - 2, spacer_end=c + 17, pam_start=c - 5, pam_end=c - 3)
    raise ValueError(f"strand {strand!r}")


def genome_sequence(genome: dict, chrom: str, start_1: int, end_1: int, strand: str) -> str:
    """Sequence of [start, end] (1-based inclusive) on the given strand."""
    seq = "".join(LETTERS[genome[chrom][start_1 - 1:end_1]])
    return seq.translate(COMPLEMENT)[::-1] if strand == "-" else seq


def footprint_means(tracks: dict, chrom: str, start: int, end: int) -> dict:
    """Per-experiment mean signal over a 0-based half-open footprint (NaN where the track has no item)."""
    return {name: cf.window_mean_0(track, chrom, start, end) for name, track in tracks.items()}


def percentile_with_zeros(values: np.ndarray) -> np.ndarray:
    """Percentile rank over a common universe (Amendment 1 §A1.3): no signal (NaN or <= 0) -> 0; the others ranked
    among themselves with average ranks for ties and scaled to (0, 1]."""
    values = np.asarray(values, dtype=float)
    out = np.zeros(len(values))
    signal = np.isfinite(values) & (values > 0)
    if signal.any():
        ranks = pd.Series(values[signal]).rank(method="average").to_numpy()
        out[signal] = ranks / signal.sum()
    return out


def consensus_rank(rank_table: pd.DataFrame) -> pd.Series:
    """Median over a line's experiments of the per-experiment percentile ranks (columns = experiments)."""
    return rank_table.median(axis=1)


def base_support_max(peaks: dict, chrom: str, start: int, end: int) -> int:
    """Largest number of distinct experiments covering any base of [start, end) (base-level support, 01.11)."""
    profile = cf.support_profile(peaks, chrom, start, end)
    return int(profile.max()) if len(profile) else 0


def map_window_0(tss_1: int, gene_strand: str, map_range: tuple[int, int] = (-500, 700)) -> tuple[int, int]:
    """The 01.6 map window around a 1-based TSS, oriented along the gene, as 0-based half-open."""
    lo, hi = (tss_1 - 1 + map_range[0], tss_1 - 1 + map_range[1]) if gene_strand == "+" else \
             (tss_1 - 1 - map_range[1], tss_1 - 1 - map_range[0])
    return int(lo), int(hi) + 1


def pairwise_spearman(table: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations between the columns of a (footprint x experiment) table, pairwise complete."""
    names = list(table.columns)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sub = table[[a, b]].dropna()
            rho = sub[a].rank().corr(sub[b].rank()) if len(sub) > 2 else np.nan
            rows.append(dict(a=a, b=b, n=len(sub), spearman=float(rho)))
    return pd.DataFrame(rows, columns=["a", "b", "n", "spearman"])
