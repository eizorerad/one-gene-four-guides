<!-- intro -->
# 01.7 · The 64 guides as sequences: where else could each one sit?

**CBIO7102 · K562 · CRISPRi · day 14 · a companion to notebooks 01.5, 01.6 and 01.6b**

Notebook [01.6](01_6_guide_context.ipynb) placed the four guides of each gene on the map of its locus, and
[01.6b](01_6b_guide_response.ipynb) measured what each guide did to the rest of the transcriptome. In 01.6b four
guides carry a response of their own that their siblings do not share. The obvious suspicion is that such a guide
binds somewhere else as well. This notebook asks that question from the sequence: **for each of the 64 guides, the
full spacer, and every other promoter in the human genome where the same guide could sit.**

The occasion was COTL1 g2, `CGGCGGGGATGGGAGCGCGG`: 85 % GC, the most GC-rich spacer of the panel, and the guide
with 53 genes of its own in 01.6b. Does a GC-rich spacer have more places to bind? The answer below is not the
expected one, and it is more interesting than the expectation.

**How a guide can bind in the wrong place.** dCas9 reads a 20-nt protospacer followed by an NGG PAM. The 12 bases
next to the PAM are the **seed**: pairing starts there, and a mismatch inside the seed usually stops the whole
complex, while mismatches at the far end are often tolerated. So "where else can this guide sit" has two answers,
and the notebook computes both: places whose seed matches exactly (any number of mismatches further away) and
places that differ from the whole spacer by at most three bases. Only the places that are **promoters** matter
here, because dCas9-KRAB silences a gene by sitting on its promoter.

| Question | Section |
|---|---|
| What are the 64 guides, base by base? | 1–2 |
| Where in the genome could each one sit, and how often is that a promoter? | 3 |
| Is that unusual for a sequence of this composition? | 4 |
| And if we allow mismatches? | 5 |
| Did anything actually happen at those genes? | 6 |
| Three guides up close | 7 |
| Does this agree with the off-target count the designer used? | 8 |
| Summary and limits | 9 |

**Status.** An explanatory notebook: it adds no claim to the report and changes no earlier run. It was asked for
after 01.6b, so every comparison with the measured response is post hoc. The sequence search itself does not
depend on the expression data; the measured answers come from the saved 01.6b run, unchanged
([decision 034](../docs/decisions/034-notebook-01-7-guide-sequences.md)).

<!-- setup_note -->
## 0. Setup

Numeric functions are in `src/ogfg/guide_sequence.py` (tests in `tests/test_guide_sequence.py`): the composition
measures, the whole-genome seed search and the promoter lookup. The near-match search in promoters is the one
notebook 01.5 already used, `src/ogfg/sequence_scan.py`. The guide table comes from the 01.6 run, the measured
response from the 01.6b run; both are read, never rewritten.

<!-- s1 -->
## 1. The 64 guides, base by base

Four guides for each of 16 genes. For every guide: the 20-nt spacer as it is written in the library, the PAM that
follows it in the genome, where it sits (chromosome, strand, distance from the TSS the designer used), the
composition of the sequence, the CRISPick on-target score, the number of cells that carry it and the knockdown of
its target from the 01.6 map.

`gc` is the GC fraction of the whole spacer and `gc_seed` that of the 12 bases next to the PAM; `cpg` counts CG
dinucleotides; `longest_repeat_3` is the longest stretch that repeats with period 3 (20 would mean a perfect
trinucleotide repeat); `distinct_3mers` counts how many different 3-letter words the spacer holds out of the 18
positions — a low number means a repetitive sequence.

<!-- s1_read -->
**How to read it.** These spacers are GC-rich as a group, because the library targets the region just downstream
of a TSS and human promoters are GC-rich. Nothing here is yet a statement about off-targets: a sequence is only
a sequence until we look for it in the genome.

<!-- s2 -->
## 2. Which genes have a measured answer

The sequence search below can land in the promoter of any gene. Only a gene that notebook 01.6b could test has a
measured answer: those detected in at least 5 % of the calibration control cells, plus the 16 targets. The cell
below rebuilds that set with the same control split and the same rule, and checks that it has exactly as many
genes as 01.6b recorded. For the others the notebook says "not testable" rather than "nothing happened".

<!-- s3 -->
## 3. Where else could each guide sit?

We now read the whole genome (hg38) and ask, for each of the 64 guides, where its seed matches exactly next to an
NGG PAM — on both strands, anywhere in the genome. The 12 bases of the seed can occur in about 1 in 16 million
positions by chance, so a guide has tens of such places, and a GC-rich or repetitive seed can have many more or
many fewer.

Then we ask which of those places are promoters: within ±500 bp of a GENCODE v32 TSS, the same window notebook
01.5 used. A site in the middle of an intron is a place where the guide can bind and nothing follows; a site in a
promoter is a place where dCas9-KRAB could silence a gene.

<!-- s3_read -->
**How to read it.** The first panel of the figure below shows the whole genome, the second the promoter share and
the third the comparison with the null of section 4. Keep the two numbers apart: *how many* places a guide has,
and *what fraction of them are promoters*. They point in opposite directions with GC, and only the second one is
about CRISPRi.

<!-- s4 -->
## 4. Is that unusual for a sequence of this composition?

A GC-rich spacer lands in promoters more often — but that may be nothing more than its GC content. To tell the
sequence's *order* from its *composition*, each spacer is shuffled 20 times: the same 20 bases in a random order.
A shuffle has the same GC, the same CpG count and the same base composition, but none of the original structure.
If the real spacer has no more promoter sites than its own shuffles, then its GC explains everything.

<!-- s4_read -->
**How to read it.** The third panel of the figure puts each guide against the median of its own shuffles; the
diagonal is "exactly as expected from the composition". Points above it are guides whose particular order of bases
puts them into promoters more often than their composition alone would. This is where a repeat stands out: a
spacer made of a trinucleotide repeat matches repeats elsewhere, and those sit in promoters more often than
random sequence does.

<!-- s5 -->
## 5. And if we allow mismatches?

The exact-seed search is strict: it misses a site where the seed differs by a single base, which dCas9 can still
sometimes bind. So we repeat the search of notebook 01.5 over the promoter windows — every site within three
mismatches of the whole 20-nt spacer — and split each site by **where** the mismatches fall: inside the seed or
outside it. The table counts the sites of all 64 guides by the two numbers.

<!-- s5_read -->
**How to read it.** Most near-matches have their mismatches inside the seed, simply because the seed is longer
than the rest. Whether that matters is what section 6 measures.

<!-- s6 -->
## 6. Did anything actually happen at those genes?

Now the two searches are put together. For every (guide, gene) pair where the guide could sit in that gene's
promoter, we take the best site it has there — fewest mismatches in the seed, then fewest in total — and ask what
notebook 01.6b measured for that gene in that guide's cells: did it pass q < 0.05, and in which direction?

The comparison is against the rate for an arbitrary gene: over all 64 guides × 8,448 tested genes of 01.6b, what
share passes the threshold at all.

<!-- s6_read -->
**How to read it.** The classes are ordered by how well the seed matches. An intact seed, even with several
mismatches further away, behaves quite differently from a seed with two mismatches. The counts are small — this
is a panel of 64 guides, not a screen — so read the ladder, not the individual percentages.

Two cautions. First, a gene whose promoter holds a site of the guide may also be a **neighbour of the target**:
LRRC42 sits 766 bp from IFT25 and SQSTM1 is close to MGAT4B, so the guide's own on-target binding is enough to
silence them, with no second site needed. Second, these are the genes 01.6b could test at all; a silenced gene
that is rarely detected does not appear.

<!-- s7 -->
## 7. Three guides up close

For each guide: its sequence, every promoter it could sit in, the alignment of the spacer against what the genome
holds there (mismatched positions in lower case), whether the gene could be tested, and what happened to it.

<!-- s7_cotl1 -->
### 7.1 COTL1 g2 — the guide that started the question

<!-- s7_stk24 -->
### 7.2 STK24 g2 — a repeat, and 500 genes

<!-- s7_quiet -->
### 7.3 The quietest guide of the panel, for contrast

<!-- s8 -->
## 8. Does this agree with the count the designer used?

When this library was designed, CRISPick counted off-target matches for every guide and stored them in the
authors' design table, in tiers and bins by how close the match is. That count is independent of everything
computed here: a different algorithm, a different genome index, made before any cell was sequenced. The table
below compares it with our numbers, and both with what the cells actually did.

<!-- s8_read -->
**How to read it.** Agreement between the two sequence searches would say the search works; agreement with the
measured response would say the search predicts biology. Only the first is expected, and only the first is found.
A guide with many possible sites is not thereby a guide with a large response — section 6 showed why: what matters
is whether a site is a promoter of a *detectable* gene, and almost all of them are not.

<!-- s9 -->
## 9. Summary

One row per guide: the sequence, what the search found, the shuffled null, CRISPick's own count, and the measured
response from 01.6b.

<!-- s9_static -->
**What we learned.**

1. **A GC-rich spacer has fewer places to sit, not more.** A GC-rich 12-mer is rarer in the genome than an
   AT-rich one, so the number of exact-seed sites falls as GC rises.
2. **But a much larger share of those places are promoters**, because promoters are the GC-rich part of the
   genome. This is the number that matters for CRISPRi, and it rises steeply with the GC of the seed.
3. **The seed decides whether a site does anything.** Among the genes 01.6b could test, a promoter site with an
   intact seed moved the gene in roughly half the cases when the whole spacer nearly matched, and in about a fifth
   when only the seed matched; two mismatches in the seed brought this down to the level of an arbitrary gene.
   Nearly every moved gene went down, the direction CRISPRi can cause.
4. **COTL1 g2 does not work the way the question assumed.** Its seed is so GC-rich that it occurs exactly once in
   the genome — fewer places than its own shuffles would have. Its off-targets are near-matches with one or two
   mismatches in the seed: TTLL12, NCL, ANKIB1, KRIT1, NR6A1, each repressed in its cells and in no sibling's.
   The GC is real, the mechanism is "a near-match whose seed is nearly intact", not "many perfect seed sites".
5. **STK24 g2 is the opposite case.** Its spacer is a trinucleotide repeat; it has dozens of exact-seed promoter
   sites, far more than any shuffle of the same bases, and several of those genes are repressed in its cells.
6. **Counting possible sites does not predict the size of a guide's response.** Neither our counts nor CRISPick's
   correlate with the number of genes a guide moves. A handful of silenced off-targets is not the same thing as a
   transcriptome-wide response.

**Limits.**

* Only NGG PAMs, no NAG; no bulges (an insertion or deletion between guide and DNA), which dCas9 tolerates.
* The near-match search is limited to promoter windows and to three mismatches; the exact-seed search covers the
  whole genome but demands a perfect seed. Sites with four mismatches inside a promoter are in neither.
* Sequence is not accessibility: whether K562 chromatin is open at a site is not asked here (notebook 01.6
  measured that for the on-target sites).
* A promoter site of a gene that K562 barely expresses cannot be checked at all.
* The measured side is one capture, and 01.6b's thresholds are descriptive; and a neighbour of the target needs no
  second site to be silenced.

**A pause for yourself.**

1. A guide with an intact seed in the promoter of a well-expressed gene did not move it. Name two reasons that
   have nothing to do with the sequence.
2. If you had to design a fifth guide for COTL1 that is least likely to repress anything else, which of the
   numbers in this notebook would you minimise, and which would you ignore?
3. Why does the share of promoter sites, rather than the total number of sites, carry the biology here — and what
   would change if the effector cut DNA instead of silencing it?

<!-- save_note -->
## 10. Saving

The run folder receives the guide table with all sequences and counts, the exact-seed sites in promoters, the
near-matches with their alignments, the (guide, gene) pairs with what was measured at each, the shuffled null, the
rank correlations and both figures.

<!-- sources -->
**Sources.**

- [Drepanos et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.04.736492v1.full): the library and the
  K562 CRISPRi data; the design table of the authors' repository holds CRISPick's own off-target counts.
- Notebooks [01.5](01_5_open_questions.ipynb) (the first promoter search and the private changes of COTL1 g2),
  [01.6](01_6_guide_context.ipynb) (positions, chromatin and knockdown) and
  [01.6b](01_6b_guide_response.ipynb) (what each guide did to the transcriptome).
- The seed and PAM-proximal pairing: [Jinek et al., 2012](https://doi.org/10.1126/science.1225829),
  [Jiang & Doudna, 2017](https://doi.org/10.1146/annurev-biophys-062215-010822); mismatch tolerance in CRISPRi:
  [Jost et al., 2020](https://doi.org/10.1038/s41587-019-0387-5).
- Seed-driven off-target effects in Perturb-seq: [Hartman et al., 2026](https://doi.org/10.64898/2026.03.27.714658).
- Genome UCSC hg38, annotation GENCODE v32, as in notebook 01.5.
  [Decision 034](../docs/decisions/034-notebook-01-7-guide-sequences.md).
