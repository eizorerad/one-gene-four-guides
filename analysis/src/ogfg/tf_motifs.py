"""TF sequence-match coordinates and conservative multiplicity accounting.

All intervals here are hg38, 1-based inclusive. A motif match is not TF occupancy.
FIMO performs scoring; these functions never invent a binding probability.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def hocomoco_human_symbol(annotation: dict, hgnc_32291: dict) -> tuple[str, str, str]:
    """Preserve H14CORE's raw label, with one explicit ID-verified annotation repair.

    H14CORE manually labels HGNC:32291 as ZN704 (a UniProt mnemonic). The pinned
    HGNC response says ZNF704. This corrects annotation, never motif selection or
    scoring. All other labels remain exactly as supplied by HOCOMOCO.
    """
    human = annotation['masterlist_info']['species']['HUMAN']
    raw = human['gene_symbol']
    if raw == 'ZN704' and '32291' in human['hgnc']:
        docs = hgnc_32291['response']['docs']
        if len(docs) != 1 or docs[0]['hgnc_id'] != 'HGNC:32291' or docs[0]['symbol'] != 'ZNF704':
            raise ValueError('Pinned HGNC:32291 symbol verification failed.')
        return 'ZNF704', raw, 'https://rest.genenames.org/fetch/hgnc_id/HGNC:32291'
    return raw, raw, 'HOCOMOCO14 masterlist_info.species.HUMAN.gene_symbol'


def reverse_complement(sequence: str) -> str:
    return sequence.upper().translate(str.maketrans('ACGTN', 'TGCAN'))[::-1]


def merge_intervals(intervals):
    """Merge overlapping or adjacent closed intervals, without covering gaps."""
    merged = []
    for start, end in sorted(intervals):
        if start < 1 or end < start:
            raise ValueError('Expected positive, 1-based closed intervals.')
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([int(start), int(end)])
    return merged


def guide_windows(guides: pd.DataFrame, flank: int) -> pd.DataFrame:
    """Union the 23-bp footprints plus flank within each target locus."""
    rows = []
    for (gene, chrom), group in guides.groupby(['gene', 'chrom'], sort=True):
        intervals = [(max(1, min(r.spacer_start, r.pam_start) - flank),
                      max(r.spacer_end, r.pam_end) + flank) for r in group.itertuples()]
        for i, (start, end) in enumerate(merge_intervals(intervals)):
            rows.append(dict(window_id=f'{gene}_{i}', gene=gene, chrom=chrom,
                             start=start, end=end))
    result = pd.DataFrame(rows)
    # These targets have distinct genomic loci. Fail rather than count a base twice.
    for _, group in result.groupby('chrom'):
        ordered = group.sort_values('start')
        if (ordered.start.to_numpy()[1:] <= ordered.end.to_numpy()[:-1]).any():
            raise ValueError('Windows from distinct targets overlap; merge globally before scanning.')
    return result


def overlap_bp(start1, end1, start2, end2):
    return max(0, min(end1, end2) - max(start1, start2) + 1)


def censored_bh_upper(p_values, total_tests: int) -> np.ndarray:
    """Conservative BH-adjusted-p upper bound when unreported p values are set to 1.

    Scope is every motif x valid position x strand test in one database. This is
    NOT BH of the short hits table, and not an exact q-value for the uncensored scan.
    Correlation between motifs/sites remains a model limitation of interpreting BH.
    """
    p = np.asarray(p_values, dtype=float)
    if total_tests < len(p) or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid p-values or total number of tests.')
    if not len(p):
        return p.copy()
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum.accumulate((p[order] * total_tests / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1.)
    return result


def meme_blocks(path: Path):
    """Return the original MEME header and full per-motif blocks (no PWM rewriting)."""
    parts = re.split(r'(?m)^MOTIF ', Path(path).read_text())
    if len(parts) < 2:
        raise ValueError(f'No MEME motifs in {path}')
    blocks = {}
    for part in parts[1:]:
        motif_id = part.split()[0]
        if motif_id in blocks:
            raise ValueError(f'Duplicate motif ID: {motif_id}')
        blocks[motif_id] = 'MOTIF ' + part
    return parts[0], blocks


def motif_width(block: str) -> int:
    return int(re.search(r'letter-probability matrix:.*?\bw=\s*(\d+)', block).group(1))


def count_tests(sequences, widths):
    """All canonical DNA placements on both strands, separately for every motif."""
    run_lengths = [len(s) for sequence in sequences for s in re.findall('[ACGT]+', sequence)]
    return int(sum(2 * sum(max(0, size - int(width) + 1) for size in run_lengths) for width in widths))


def genomic_hits(fimo: pd.DataFrame, windows: pd.DataFrame, motifs: pd.DataFrame,
                 database: str, total_tests: int) -> pd.DataFrame:
    """Translate FIMO's 1-based sequence coordinates, retaining both motif strands."""
    table = fimo.rename(columns={'motif_id': 'motif_id', 'sequence_name': 'window_id',
        'p-value': 'p_value', 'q-value': 'q_value_fimo', 'matched_sequence': 'matched_sequence',
        'start': 'sequence_start', 'stop': 'sequence_end'}).copy()
    table = table.merge(windows.rename(columns={'start': 'window_start', 'end': 'window_end'}),
                        on='window_id', validate='many_to_one')
    table = table.merge(motifs[motifs.database == database].drop(columns='database'),
                        on='motif_id', validate='many_to_one')
    table['database'] = database
    table['start'] = table.window_start + table.sequence_start - 1
    table['end'] = table.window_start + table.sequence_end - 1
    table['q_bh_database_upper'] = censored_bh_upper(table.p_value, total_tests)
    if ((table.start < table.window_start) | (table.end > table.window_end)).any():
        raise ValueError('FIMO hit outside scan window.')
    if (table.end - table.start + 1 != table.width).any():
        raise ValueError('FIMO hit width differs from motif width.')
    for row in table.itertuples():
        sequence = row.sequence[row.sequence_start - 1:row.sequence_end]
        if row.strand == '-':
            sequence = reverse_complement(sequence)
        if sequence != row.matched_sequence.upper():
            raise ValueError('FIMO sequence/strand/coordinate reconstruction mismatch.')
    table['hit_id'] = (database + ':' + table.motif_id + ':' + table.chrom + ':' +
                       table.start.astype(str) + '-' + table.end.astype(str) + ':' + table.strand)
    if not table.hit_id.is_unique:
        raise ValueError('Duplicate genomic motif tests.')
    return table.drop(columns=['sequence', 'motif_alt_id'], errors='ignore')


def guide_overlaps(hits: pd.DataFrame, guides: pd.DataFrame) -> pd.DataFrame:
    """Rows for hits overlapping a 23-bp footprint; a zero spacer overlap is retained."""
    rows = []
    for g in guides.itertuples():
        lo, hi = min(g.spacer_start, g.pam_start), max(g.spacer_end, g.pam_end)
        relevant = hits[(hits.gene == g.gene) & (hits.chrom == g.chrom) &
                        (hits.start <= hi) & (hits.end >= lo)]
        for h in relevant.to_dict('records'):
            h.update(guide=g.guide, guide_id=g.guide_id, guide_strand=g.strand,
                     spacer_start=int(g.spacer_start), spacer_end=int(g.spacer_end),
                     footprint_start=int(lo), footprint_end=int(hi),
                     overlap_spacer_bp=int(overlap_bp(h['start'], h['end'], g.spacer_start, g.spacer_end)),
                     overlap_pam_inclusive_bp=int(overlap_bp(h['start'], h['end'], lo, hi)),
                     motif_midpoint_in_spacer=bool(g.spacer_start <= (h['start'] + h['end']) / 2 <= g.spacer_end))
            rows.append(h)
    extra = ['guide', 'guide_id', 'guide_strand', 'spacer_start', 'spacer_end', 'footprint_start',
             'footprint_end', 'overlap_spacer_bp', 'overlap_pam_inclusive_bp', 'motif_midpoint_in_spacer']
    return pd.DataFrame(rows, columns=[*hits.columns, *extra])
