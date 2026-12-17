"""Recover the published panel coordinates and validate them against GRCh38."""

from study import ROOT, TABLE
import pandas as pd
from ogfg.io import load_yaml
from ogfg.sequence_scan import read_2bit

COHORT = "config/cohort.yml"
DESIGN = "data/raw/authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt"
GENOME = "data/raw/genome_hg38/hg38.2bit"
COVERAGE = "data/raw/coverage/K562_Day14_CRISPRi.csv"
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def ucsc_chrom(accession):
    """NC_000016.10 -> chr16 (GRCh38 primary chromosomes only)."""
    number = int(accession.split(".")[0].removeprefix("NC_"))
    return "chr" + {23: "X", 24: "Y"}.get(number, str(number))


cohort = load_yaml(ROOT / COHORT)["genes"]
design = pd.read_csv(ROOT / DESIGN, sep="\t").dropna(subset=["Reference Sequence"])
design = design.set_index(design["Target Gene Symbol"] + "_" + design["sgRNA Sequence"])
cells = pd.read_csv(ROOT / COVERAGE).set_index("Guide")["n"]
rows = []
for gene, spec in cohort.items():
    for number, guide in enumerate(spec["guides"], 1):
        d = design.loc[guide["guide_id"]]
        cut, strand = int(d["sgRNA 'Cut' Position"]), d["Strand of sgRNA"]
        start, end = (cut - 17, cut + 2) if strand == "+" else (cut - 3, cut + 16)
        pam_start, pam_end = (
            (end + 1, end + 3) if strand == "+" else (start - 3, start - 1)
        )
        assert (
            d["Target Gene Symbol"] == gene
            and int(cells[guide["guide_id"]]) == guide["cells_published"]
        )
        rows.append(
            dict(
                gene=gene,
                guide=f"g{number}",
                guide_id=guide["guide_id"],
                cells_published=guide["cells_published"],
                chrom=ucsc_chrom(d["Reference Sequence"]),
                refseq_accession=d["Reference Sequence"],
                strand=strand,
                spacer_start=start,
                spacer_end=end,
                pam_start=pam_start,
                pam_end=pam_end,
                spacer=d["sgRNA Sequence"],
                pam=d["PAM Sequence"],
                crispick_cut_position=cut,
                target_strand=d["Strand of Target"],
                crispick_tss=int(d["TSS Position"]),
                cut_tss_offset=int(d["sgRNA 'Cut' Site TSS Offset"]),
            )
        )
table = pd.DataFrame(rows)
observed = {}
for chrom in sorted(table.chrom.unique()):
    sequence = read_2bit(ROOT / GENOME, [chrom])[chrom]
    for i, r in table[table.chrom == chrom].iterrows():
        lo, hi = min(r.spacer_start, r.pam_start), max(r.spacer_end, r.pam_end)
        site = "".join("TCAGN"[x] for x in sequence[lo - 1 : hi])
        observed[i] = site if r.strand == "+" else site.translate(COMPLEMENT)[::-1]
table["hg38_spacer_pam"] = table.index.map(observed)
mismatched = table[table.hg38_spacer_pam != table.spacer + table.pam]
if len(mismatched):
    raise ValueError(f"Spacer/PAM differs from hg38:\n{mismatched.to_string()}")
table["ucsc"] = (
    "https://genome.ucsc.edu/cgi-bin/hgTracks?db=hg38&position="
    + table.chrom
    + ":"
    + table[["spacer_start", "pam_start"]].min(axis=1).astype(str)
    + "-"
    + table[["spacer_end", "pam_end"]].max(axis=1).astype(str)
)
assert len(table) == 64 and table.guide_id.is_unique
table.to_csv(TABLE / "coordinates.csv", index=False)
