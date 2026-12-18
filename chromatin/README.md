# Enhancer architecture of the target loci

This directory adds one thing the repository does not already have: how many enhancers
ENCODE-rE2G links to each target's promoter, and what that predicts about how far the
four guides of a gene disagree.

The CTCF and guide-footprint analyses here duplicate nothing — `analysis/scripts/ctcf/`
already covers questions A to G, with its own ENCODE accessions. What follows is the
regulatory-architecture side, plus a second, independent extraction of the guide-level
chromatin features that can be compared against the existing one.

## The result

Genes whose promoters are linked to more enhancers have guides that agree less, and the
association is with the excess disagreement `E` rather than with how precisely each guide
was measured.

```
 rE2G-Extended: rho = +0.618, p = 0.0108 (n = 16); partial rho = +0.650, p = 0.0064;
                leave-one-out p below 0.05 in 16/16 (range 0.0035-0.0235)
 rE2G standard: rho = +0.566, p = 0.0222 (n = 16); partial rho = +0.449, p = 0.0807;
                leave-one-out p below 0.05 in 12/16
   specificity: rho of the Extended count with same = +0.046
```

Reproduce with

```sh
python chromatin/enhancer_vs_disagreement.py
```

It reads `chromatin/data/target_enhancer_architecture.csv` and this repository's own
`notebooks/data/panel_N120.csv`, so the test runs on `E` and `same` as measured here, not
on imported values. Nothing outside `chromatin/` is read or written, and no Pixi task
changes. It needs only numpy, pandas and scipy.

Computed independently in the other half of the project at the 60+60 budget, the same
test gives rho = +0.621, p = 0.0103 and partial rho = +0.661, p = 0.0053. The two
pipelines agree to the third decimal on a quantity neither was tuned for.

## Method

**Counting enhancers.** ENCODE-rE2G publishes, for each candidate element, the gene it is
predicted to regulate and a link score. For every target we keep the thresholded links whose
`TargetGene` is that target and whose `isSelfPromoter` flag is false, so the gene's own promoter
is never counted as one of its enhancers, and take the number of surviving links. Both published
models are counted separately: the standard DNase-only model (`ENCFF976OKL`) and the Extended
model (`ENCFF269DKY`), which admits longer-range links. Distances are measured from the element
midpoint to the target's transcription start as annotated in `data/guide_tss_annotation.csv`.
Chromosome names are converted from Ensembl to UCSC form before any interval comparison.

**The test.** For the sixteen four-guide targets, Spearman rank correlation of the enhancer count
against `E` from `notebooks/data/panel_N120.csv`. Ranks rather than raw counts because the
distribution is extremely skewed: one gene has 73 linked enhancers under the Extended model and
six have none, so a Pearson correlation would be a statement about SH3KBP1 alone.

**The partial correlation** ranks the enhancer count, `E`, `same` and `other`, regresses the two
covariates out of the first two by least squares, and correlates the residuals. Controlling for
`same` matters because a gene measured imprecisely has a large `other` and could acquire a large
`E` for reasons that have nothing to do with its reagents; controlling for `other` holds the
overall size of the between-guide distance fixed. The reported specificity check is the direct
correlation of the enhancer count with `same`, which should be near zero if the association is
with the excess rather than with how well the gene was measured. It is +0.046.

**Leave-one-out** repeats the rank correlation sixteen times, dropping one gene each time, and
reports how many of the sixteen keep p below 0.05. At n = 16 a single influential gene can carry
a correlation, so this is the minimum robustness check the sample size demands.

**What was not done.** No correction across the two models or the two correlation variants. No
permutation null; the p-values are the parametric Spearman ones. No control for gene expression
level, gene length, or number of cells per target.

## Conclusion

How many enhancers are wired to a gene's promoter predicts how much its guides disagree, and it
predicts the part of the disagreement that survives subtracting sampling noise rather than the
noise itself. If that holds up, the practical consequence is that a gene's regulatory architecture
is a usable prior on how reliable its pooled Perturb-seq label will be, available before any cells
are sequenced.

It should not be treated as established. Sixteen genes, no multiple-testing correction, and the
mechanism is not identified: an enhancer-rich promoter may simply belong to a gene that is noisier
from cell to cell for reasons unconnected to guides, and nothing here excludes that. The claim
this supports is that the question is worth asking on a larger panel, not that the answer is in.

## Please read this before using the number

With sixteen genes and no correction across these correlations, this is exploratory and
labelled as such in both reports. Three further caveats:

- It is not monotone at the top. COTL1 has 17 linked enhancers and an `E` of 0.093;
  SH3KBP1 has 73 and an `E` of 0.139. A binary high/low split is not significant.
- The Extended model reaches much further than the standard one, and the two disagree on
  which elements are linked rather than only on how far they reach. The standard-model
  version is weaker and its partial correlation does not clear 0.05.
- The dull explanation is not excluded. Enhancer-rich promoters may simply belong to genes
  that are noisier from cell to cell for reasons having nothing to do with guides. Ruling
  that out needs only control-cell variance and would be the first thing to do.

Several low-`E` genes also sit at `same` close to 1 (TMED4, TMSB10, ETHE1, MGAT4B), so
their position may reflect a weak response rather than agreeing guides.

## Data

| File | Rows | What it holds |
| --- | --- | --- |
| `data/target_enhancer_architecture.csv` | 25 | Per target: linked enhancer counts, link-score sums, distances to the nearest, median and furthest element, Hi-C contact domain and loop anchors. Both rE2G models. |
| `data/guide_element_links.csv` | 168 | For each guide that falls inside a linked element, which gene that element points at. 84 of 85 targeting guides fall in one, and **none** is linked to a gene other than its own label, which rules out enhancer mislabelling as a source of the private responses. |
| `data/guide_coordinates.csv` | 95 | Spacer, strand, protospacer interval and midpoint, PAM, control status. All 95 spacers map uniquely and NGG-adjacently to GRCh38, Ensembl 113. |
| `data/guide_tss_annotation.csv` | 95 | Nearest target TSS, offset, and the neighbouring transcription starts within 1 kb. |
| `data/guide_chromatin_features.csv` | 95 | DNase, ATAC, H3K4me3, H3K27ac and CTCF signal under each spacer, plus spacer GC, local GC over ±250 bp and CpG observed-over-expected. |
| `data/enhancer_vs_disagreement.csv` | 16 | The joined table the script above prints, written for reference. |

Join these to anything else **by the 20-nucleotide spacer, never by the g1..g4 label.**
Labels are assigned by alphabetical spacer order within each target and independently per
modality, so CRISPRi g4 and CRISPRko g4 are different reagents.

Note that `target_gene` is the screen's label. ENCODE-rE2G is built on an older GENCODE,
so two labels are not the symbol the links files use: **IFT25 is HSPB11** (ENSG00000081870)
and **MOSMO is C16orf52**. `GENE_ALIASES` in `scripts/03_enhancer_architecture.py` handles
both. Without it those genes come out looking enhancer-free.

## Sources

All from the ENCODE portal, GRCh38, K562:

| Kind | Accession |
| --- | --- |
| ENCODE-rE2G links, standard (DNase-only, ENCSR627ANP) | `ENCFF976OKL` |
| ENCODE-rE2G Extended links (ENCSR621BIJ) | `ENCFF269DKY` |
| Intact Hi-C contact domains and loops (ENCSR479XDG) | `ENCFF126GED`, `ENCFF256ZMD` |
| DNase signal and peaks | `ENCFF413AHU`, `ENCFF821KDJ` |
| ATAC signal | `ENCFF357GNC` |
| H3K4me3 signal and peaks | `ENCFF405ZDL`, `ENCFF616DLO` |
| H3K27ac signal and peaks | `ENCFF465GBD`, `ENCFF038DDS` |
| CTCF signal and IDR peaks | `ENCFF336UPT`, `ENCFF396BZQ` |
| cCRE registry | `ENCFF464BRU` |

These are **not** the accessions in `analysis/config/regulatory_k562_sources.json`, which
is the point: the guide-level features here were extracted from a different set of K562
files, so comparing the two is a genuine replication rather than a re-read of one file.

Cite ENCODE as Moore, Purcaro, Pratt *et al.*, *Nature* **583**, 699-710 (2020),
doi:10.1038/s41586-020-2493-4, and the rE2G links as Gschwind *et al.*, *Nature* **657**,
179-190 (2026), doi:10.1038/s41586-026-10781-4.

## Rebuilding the tables from scratch

`scripts/` holds the four steps that produced the files in `data/`. They expect the raw
ENCODE downloads and the Ensembl 113 FASTA and GTF, which are not in this repository:

1. `map_guides.py` — exact spacer matching against GRCh38 with PAM checking.
2. `annotate_tss.py` — nearest target TSS, offsets, neighbouring starts.
3. `02_extract_guide_features.py` — signal and sequence features under each spacer.
4. `03_enhancer_architecture.py` — rE2G links, Hi-C domains, loop anchors.

Paths at the top of each script point at the original cluster layout and need editing.
The tables in `data/` are the outputs, so nothing here has to be re-run to use the result.
