"""hg38 coordinates of the 64 cohort guides (spacer and PAM), each checked against the UCSC hg38 sequence.

The CRISPick design table gives, per guide, the RefSeq GRCh38 accession and the "sgRNA 'Cut' Position": the
first base to the right of the Cas9 break in genomic coordinates. The 20-nt spacer is therefore
cut-17..cut+2 on the plus strand and cut-3..cut+16 on the minus strand; every guide must match hg38 exactly
(spacer and PAM), otherwise the run fails.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ogfg.io import load_yaml
from ogfg.run_record import RunRecord
from ogfg.sequence_scan import read_2bit

COHORT = 'config/cohort.yml'
DESIGN = 'data/raw/authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt'
GENOME = 'data/raw/genome_hg38/hg38.2bit'
COVERAGE = 'data/raw/coverage/K562_Day14_CRISPRi.csv'
SOURCES = ['scripts/23_cohort_guide_coordinates.py', 'src/ogfg/io.py', 'src/ogfg/sequence_scan.py',
           'src/ogfg/manifest.py', 'src/ogfg/run_record.py']
COMPLEMENT = str.maketrans('ACGT', 'TGCA')


def ucsc_chrom(accession):
    """NC_000016.10 -> chr16 (GRCh38 primary chromosomes only)."""
    number = int(accession.split('.')[0].removeprefix('NC_'))
    return 'chr' + {23: 'X', 24: 'Y'}.get(number, str(number))


def main():
    cohort = load_yaml(ROOT / COHORT)['genes']
    with RunRecord('cohort_guide_coordinates_v1', [COHORT, DESIGN, GENOME, COVERAGE], SOURCES,
                   dict(genome='UCSC hg38 (GRCh38)', coordinates='1-based inclusive in CSV, 0-based half-open in BED',
                        guide_order='alphabetical spacer order within gene (config/cohort.yml)')) as run:
        design = pd.read_csv(ROOT / DESIGN, sep='\t').dropna(subset=['Reference Sequence'])
        design = design.set_index(design['Target Gene Symbol'] + '_' + design['sgRNA Sequence'])
        cells = pd.read_csv(ROOT / COVERAGE).set_index('Guide')['n']
        rows = []
        for gene, spec in cohort.items():
            for number, guide in enumerate(spec['guides'], 1):
                d = design.loc[guide['guide_id']]
                cut, strand = int(d["sgRNA 'Cut' Position"]), d['Strand of sgRNA']
                start, end = (cut - 17, cut + 2) if strand == '+' else (cut - 3, cut + 16)
                pam_start, pam_end = (end + 1, end + 3) if strand == '+' else (start - 3, start - 1)
                assert d['Target Gene Symbol'] == gene and int(cells[guide['guide_id']]) == guide['cells_published']
                rows.append(dict(gene=gene, guide=f'g{number}', guide_id=guide['guide_id'],
                                 cells_published=guide['cells_published'], chrom=ucsc_chrom(d['Reference Sequence']),
                                 refseq_accession=d['Reference Sequence'], strand=strand,
                                 spacer_start=start, spacer_end=end, pam_start=pam_start, pam_end=pam_end,
                                 spacer=d['sgRNA Sequence'], pam=d['PAM Sequence'], crispick_cut_position=cut,
                                 target_strand=d['Strand of Target'], crispick_tss=int(d['TSS Position']),
                                 cut_tss_offset=int(d["sgRNA 'Cut' Site TSS Offset"])))
        table = pd.DataFrame(rows)
        observed = {}
        for chrom in sorted(table.chrom.unique()):
            sequence = read_2bit(ROOT / GENOME, [chrom])[chrom]
            for i, r in table[table.chrom == chrom].iterrows():
                lo, hi = min(r.spacer_start, r.pam_start), max(r.spacer_end, r.pam_end)
                site = ''.join('TCAGN'[x] for x in sequence[lo - 1:hi])
                observed[i] = site if r.strand == '+' else site.translate(COMPLEMENT)[::-1]
        table['hg38_spacer_pam'] = table.index.map(observed)
        mismatched = table[table.hg38_spacer_pam != table.spacer + table.pam]
        if len(mismatched):
            raise ValueError(f'Spacer/PAM differs from hg38:\n{mismatched.to_string()}')
        table['ucsc'] = ('https://genome.ucsc.edu/cgi-bin/hgTracks?db=hg38&position=' + table.chrom + ':'
                         + table[['spacer_start', 'pam_start']].min(axis=1).astype(str) + '-'
                         + table[['spacer_end', 'pam_end']].max(axis=1).astype(str))
        assert len(table) == 64 and table.guide_id.is_unique
        table.to_csv(run.dir / 'cohort_guides_hg38.csv', index=False)
        chrom_order = table.chrom.str[3:].map(lambda c: int(c) if c.isdigit() else 100 + ord(c))
        bed = table.assign(chrom_order=chrom_order).sort_values(['chrom_order', 'spacer_start'])
        with (run.dir / 'cohort_guides_hg38.bed').open('w') as handle:
            handle.write('track name=cohort_guides description="16-gene cohort, 64 CRISPRi spacers (hg38)"\n')
            for r in bed.itertuples():
                handle.write(f'{r.chrom}\t{r.spacer_start - 1}\t{r.spacer_end}\t{r.gene}_{r.guide}\t0\t{r.strand}\n')
        run.finish(dict(guides=len(table), genes=table.gene.nunique(), chromosomes=sorted(table.chrom.unique()),
                        all_match_hg38=True))


if __name__ == '__main__':
    main()
