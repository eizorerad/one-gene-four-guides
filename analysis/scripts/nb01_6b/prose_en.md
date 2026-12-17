<!-- intro -->
# 01.6b · What the guides did to the cells: the transcriptome response under the 01.6 maps

**CBIO7102 · K562 · CRISPRi · day 14 · a continuation of notebook 01.6**

For each of the 16 genes, notebook [01.6](01_6_guide_context.ipynb) drew a locus map: where the four guides sit,
what K562 chromatin lies under them and how deeply each one knocks down its target. The map answers the question
"what did the guide do to its target". Here is the second question: **what did the guide do to the rest of the
cell's transcriptome, and do the cells respond in the same way to the four guides of one gene?**

For each gene, the 01.6 map (shown unchanged) is followed by five volcano plots — g1–g4 and "controls against
controls" — and by a strip that shows side by side the log2 fold change of every gene moved by at least one guide.

How this differs from notebook [01.2](../01_2_inside_programme.ipynb) (Russian only): there, volcano plots show the
genes of one Hallmark programme for COTL1, PDHA1 and CTBP1 on the cells of the notebook-01 map; here, the whole
transcriptome (genes detected in at least 5 % of controls), all 16 genes, and the guides of one gene compared at
the same number of cells.

**Status.** An explanatory notebook: it adds no claim to the report and changes no saved run. The owner asked for
it after seeing the 01.6 maps. The comparison was chosen on a prototype that had already seen the results: the
first version, based on the Welch z, found false genes in controls and was replaced by the rank-sum test
(section 3), and depth matching of the controls was added when the depth gap between guides became visible
(section 5). The random draws use the prototype's seeds. The p-values treat every cell as an independent
observation although all cells come from one capture, so they rank genes within this experiment and do not replace
a repeated culture ([decision 031](../../docs/decisions/031-notebook-01-6b-guide-response.md)).

| Question | Section |
|---|---|
| What is compared, and why this way? | 1–5 |
| How many genes does each guide move? | 6 |
| What does each of the 16 genes show? | 7 |
| Is the size of the response related to knockdown depth, to guide sites in other genes' promoters and to the target's neighbours? | 8–9 |
| Summary | 10 |

<!-- setup_note -->
## 0. Setup

Cells, the three control parts and normalisation are the same as in notebooks 01–01.6: CP10k is the gene's UMI per
10,000 UMI of the cell. The new numerical functions are in `src/ogfg/guide_response.py` (tests in
`tests/test_guide_response.py`): the rank-sum test for all genes at once, the Benjamini–Hochberg correction, depth
matching of controls and, for comparison, the Welch z of notebook 01.5. The guide table, the guides' KD and the
locus maps come from the 01.6 run `20260929T215332Z_notebook01_6`, and the guide sites in promoters from the 01.5
run `20260927T202534Z_notebook01_5`.

<!-- s1 -->
## 1. What is compared

For each guide we take its cells and compare every gene with control cells.

* **Who against whom.** The guide's cells against calibration controls — the same part from which 01.6 measures
  target knockdown. For every panel the controls are matched to the panel's sequencing depth (section 5).
* **How many cells.** All four guides of a gene get the same number of cells N, as many as the smallest of them
  has (section 2). The fifth panel takes N cells from the evaluation control part against the same calibration
  controls: this is what "no response" looks like.
* **x axis — log2 fold change**: log2 of the ratio of mean CP10k. This is the definition of the KD on the 01.6
  map, so the target's star sits where the map writes its KD (on N cells, not on all of them, hence slightly
  aside). In notebook 01.2 the x axis is Δ of mean log-normalised values: there it makes the programme's genes add
  up to the map cell; here agreement with the KD matters more.
* **y axis — −log10 q.** p comes from the two-sided Wilcoxon (Mann–Whitney) rank-sum test with cells as
  observations; q is the Benjamini–Hochberg correction over all tested genes, separately in each panel. Tested are
  genes detected in at least 5 % of calibration controls (as "expressed" in 01.5) and all 16 targets.
* **Point colour.** Grey: does not pass q < 0.05. Blue: passes in this guide and in at least one of its three
  "sisters" with the same sign (a shared response). Orange: passes in this guide only (a private response). Brown:
  passes in a sister too, but with the opposite sign. The direction ("down" or "up") is the sign of the rank-sum
  test; it disagrees with the sign of the log2 fold change only for genes whose means hardly move.
* **Rings.** Purple: a neighbour of the target, a gene whose TSS lies within 100 kb. Red: the gene's promoter
  (±500 bp around a TSS) holds a site of this guide with ≤ 2 mismatches; pink: with 3 (the search of notebook
  01.5). A ring suggests where to look for the cause of a private response; it proves nothing.

<!-- s2 -->
## 2. Why all guides of a gene get one N

Significance grows with the number of cells: for the same shift, a guide with 2,000 cells has a much larger
−log10 q than a guide with 250. With all cells, the guide with more cells would look "stronger" only because it was
measured better. So every guide is cut to its gene's N by a random draw. The table shows the cells of the four
guides, N, and how many times the largest guide of a gene exceeds the smallest.

<!-- s2_read -->
**How to read it.** The number of genes found can be compared within a row, between the guides of one gene.
Different genes have different N and therefore different sensitivity: the same number of genes at the smallest
and at the largest N is not the same thing.

<!-- s3 -->
## 3. Controls against controls: which test does not invent a response

If N control cells are compared with other control cells, there should be no response: both groups are cells with
non-targeting guides, split at random. However many genes a test still "finds" here, it will invent as many for
the guides. Two tests are compared on the same cells:

* **Welch z on log1p(CP10k)** — the statistic of notebook 01.5's "private z";
* **the Wilcoxon rank-sum test** on CP10k — against all calibration controls and against depth-matched ones.

The figure shows both versions for the gene with the smallest N.

<!-- s3_read -->
**Why Welch goes wrong.** A rare gene has only a few non-zero values in N cells. If the draw happens to catch fewer
non-zero values than usual, both the mean and the spread drop, and z divides one by the other, which yields a
large negative z without any response. That is why Welch's false genes go "down" and gather at small N. The
rank-sum test looks only at the order of values and has no such link between mean and spread. The same statistic
underlies the "private decreases" of notebook 01.5, so for guides with few cells their counts there are somewhat
inflated. Notebook 01.2 reached the same conclusion with the gene IL6 and also switched to the rank-sum test.

<!-- s4 -->
## 4. Computation for the 16 genes

80 panels (16 genes × 4 guides + controls against controls) against depth-matched controls and, for comparison,
against all calibration controls. Check: the target's KD on all cells of a guide equals the KD on the 01.6 map.

<!-- s5 -->
## 5. Sequencing depth

Some guides have fewer UMI per cell than the controls. In K562, depth is tied to the cell's state: its size and
cycle phase. If the cells of a "shallow" guide are compared with controls of any depth, the guide's response also
takes in whatever separates shallow cells from average ones. So for every panel the controls are matched by depth:
calibration cells are split into 10 bins of log10 UMI with equal shares, and from each bin as many cells are drawn
as make the shares equal to the panel's; the sample is the largest the bins allow. Methods for CRISPR screens such
as SCEPTRE do the same when they treat depth as a technical covariate. The table lists guides whose median UMI is
below 0.93 of the calibration controls': genes found against all calibration controls and against matched ones.

<!-- s5_check -->
**Check: does depth by itself make false genes?** The controls-against-controls panel takes control cells of the
same depth as the calibration ones, so it cannot answer this. Here, for every guide whose median UMI is below 0.9 of
the calibration controls', each of its cells is paired with the evaluation control of nearest depth, which gives a
"fake shallow guide" without any response. It is compared with calibration controls without and with matching.
The figure shows the example with the most genes found without matching.

<!-- s5_read -->
**How to understand it.** Matching asks "how do the guide's cells differ from control cells of the same depth".
If a guide itself makes the cells shallower (for example, by slowing growth), part of the real response is tied to
depth, and matching will remove it. Both versions are saved (`panel_summary.csv`, columns `hits` and
`hits, all calibration`).

<!-- s6 -->
## 6. Overview: how many genes each guide moves

Rows are genes, columns are guides and controls against controls. The number is how many genes pass q < 0.05 (the
target itself is not counted); below it is the target's KD from the 01.6 map. Colour shows the same number on a
log scale.

<!-- s7 -->
## 7. Gene by gene

For each gene: the locus map from notebook 01.6 (unchanged), below it five volcano plots and the log2 fold-change
strip, then the numbers.

**How to read a page.**

1. Start with the control panel on the right: it shows what "nothing" looks like at this N.
2. The star is the target itself; it sits on the left, roughly at the KD from the map. Everything else in the plot is
   what the guide did besides knocking down the target.
3. Blue points that recur across several guides are a response to the loss of the gene. Orange points in one guide
   only are its private response; the rings suggest whether it may come from a site of the guide in another gene's
   promoter or from a neighbour of the target. Brown points are genes that different guides move in opposite
   directions.
4. The strip at the bottom answers the question a volcano cannot: are these the same genes in different guides or
   different ones? If the columns have the same colours and differ only in intensity, the response is shared, with
   different strength; if one guide has a block of its own, its response is its own.

<!-- s8 -->
## 8. Size of the response and knockdown depth

If the cells' response is a response to losing the gene, a guide that knocks the target down more deeply should
move more genes. A point is a guide, a line joins the four guides of one gene; the vertical axis is the number of
genes at q < 0.05 plus one (log scale).

<!-- s9 -->
## 9. Private responses: guide sites in other genes' promoters, and neighbours of the target

Two known sources of a private response under CRISPRi: the guide binds the promoter of another gene despite a few
mismatches (an off-target effect), or dCas9-KRAB silences a neighbour whose promoter lies close to the target. For
all "guide × tested gene" pairs we count the share of genes that pass q < 0.05 downwards: separately for genes
whose promoter holds a site of this guide (≤ 2 and 3 mismatches) and for those without one, and separately for the
target's neighbours.

<!-- s9_read -->
**How to read it.** This compares shares; it is not evidence for a single gene: many genes carry sites with 3
mismatches, and most of them do not move. Sites outside promoters and matches in the seed region only were not
searched here; on such off-target effects in Perturb-seq see
[Hartman et al., 2026](https://doi.org/10.64898/2026.03.27.714658).

<!-- s10 -->
## 10. Summary

Summary table: N, the number of genes for each guide and for the controls, and the pattern from section 6.

<!-- s10_static -->
**What we learned.**

1. All 64 guides knock down their target, but not every gene has a transcriptome response: for the genes of the
   first pattern of section 6, no guide moves almost anything at this N.
2. Where several guides have a response, it is mostly shared: in PDHA1, cholesterol synthesis genes rise (HMGCS1
   and ACAT2 in all four guides); in CTBP1, globin genes and EPHB6 rise while IGF1, H19 and DLK1 fall. Such guides
   differ in the strength of the response rather than in the set of genes; a rigorous answer to this question
   comes from `same` and E, not from volcano plots.
3. Where one guide carries a response of its own, a possible cause outside the gene's function is often visible.
   Sites of this guide in other genes' promoters: among COTL1 g2's genes is TTLL12 (2 mismatches) and four more
   genes with 3-mismatch sites; STK24 g2 has six genes with 1–2-mismatch sites, and all six go down. Or a neighbour
   of the target: in IFT25, the neighbour LRRC42, whose promoter holds sites of all four guides, is knocked down by
   g1, g3 and g4 but not by g2 — and g2 has a set of genes of its own.
4. The size of the response is only weakly related to the depth of target knockdown (section 8).
5. To compare guides one needs equal N, the rank-sum test and a controls-against-controls panel: the Welch z on
   log1p invents a response at small N (section 3).

**Limitations.**

* One random draw of cells per guide: with another draw, borderline genes may change places with grey ones.
* Cells are not repeated cultures, so q ranks genes within the experiment
  ([Squair et al., 2021](https://doi.org/10.1038/s41467-021-25960-2)).
* Genes detected in fewer than 5 % of controls were not tested.
* Depth matching may remove part of the real response (section 5).
* Sites were searched only in promoters (±500 bp) and only with ≤ 3 mismatches.
* The number of genes found depends on N, so it can be compared only between the guides of one gene.

**A pause for yourself.**

1. Many genes go up in STK24 g2, while CRISPRi can only repress. What can raise the expression of a gene that the
   guide does not touch?
2. IFT25 g2 knocks down its target the least of the four, yet has the most genes of its own. Compare its "private
   decreases" in notebook 01.5. What does this mean for the question whether the response belongs to the gene?
3. In PDHA1 the cholesterol genes rise in all four guides, but with different strength. Which comparison from
   notebook 01 tells whether this is one response or several?

<!-- save_note -->
## 11. Saving

The run folder receives: the genes at q < 0.05 and the target rows of all 80 panels, the panel summary (with depth
and the genes found against all calibration controls), the controls-against-controls table, cells per guide, the
shares of genes found by sites and neighbours, the gene patterns and all figures.

<!-- sources -->
**Sources.**

- [Drepanos et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.04.736492v1.full): the K562 CRISPRi data, day 14.
- Notebooks [01.5](01_5_open_questions.ipynb) (private z, promoter sites, neighbours), [01.6](01_6_guide_context.ipynb)
  (locus maps and KD) and [01.2](../01_2_inside_programme.ipynb) (volcano plots of one programme's genes; Russian only).
- The rank-sum test: [Wilcoxon, 1945](https://doi.org/10.2307/3001968) and
  [Mann & Whitney, 1947](https://doi.org/10.1214/aoms/1177730491); multiple-testing correction:
  [Benjamini & Hochberg, 1995](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- Why p-values over single cells overstate confidence: [Squair et al., 2021](https://doi.org/10.1038/s41467-021-25960-2).
- Accounting for technical covariates, depth among them, when comparing a guide's cells with controls:
  [Barry et al., 2021, SCEPTRE](https://doi.org/10.1186/s13059-021-02545-2) — the method the data's authors used.
- Seed-driven off-target effects in Perturb-seq: [Hartman et al., 2026](https://doi.org/10.64898/2026.03.27.714658).
- GENCODE v32 annotation (neighbour TSS, as in notebook 01.5). [Decision 031](../../docs/decisions/031-notebook-01-6b-guide-response.md).
