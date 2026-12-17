<!-- intro -->
# 01.5 · What notebook 01 did not explain

**CBIO7102 · K562 · CRISPRi · day 14 · between notebooks 01 and 02**

Notebook 01 produced three figures and a panel table, and left several things unexplained.
This notebook takes them one by one, using the same cells, control pools, programmes and seeds.

| Question from notebook 01 | Section |
|---|---|
| Why does COTL1 **g2** look much stronger than the other guides on the map (cell 28)? | 3 |
| What do the curves in cell 33 look like for **g1, g2, g3 and g4 separately**, not averaged? | 2 |
| Why is `pool_gain` for **MGAT4B** about −0.001 (and E for RPL29 about 0) in the table in cell 44? | 6 |
| Why are so many `same` values close to 1, and why can `other` be above 1? | 1 |
| What else in the data can move the numbers without being the target's biology? | 4, 5, 7 |

Three hidden factors appear repeatedly: **noise that is longer than the signal**, **guides that
also repress other genes** (off-target sites and neighbouring promoters), and **sequencing depth**,
which shifts every programme score in the same direction.

**Status of these analyses.** Every check here was chosen *after* looking at notebook 01, so
they are explanations to test further, not confirmatory results. Tables and figures are computed
in this notebook; the notebook-01 numbers are reproduced first so that both notebooks provably
describe the same computation.

<!-- setup_note -->
## 0. Setup

The first three cells repeat notebook 01: the same cells, the same three control pools, the same
normalisation and the same 50 Hallmark programmes. In addition we keep, for every guide, the mean
and variance of **all ~30,000 genes** (not only Hallmark genes); section 3 needs them to see which
genes a guide changes.

<!-- recap -->
### Reproducing notebook 01 first

`experiment_full()` is the notebook-01 `experiment()` without the final averaging: it keeps every
"build on guide *i* → check on guide *j*" value. Averaging it the notebook-01 way must give
exactly the saved panel table (cell 44); the cell checks this for all 16 genes.

<!-- s1 -->
## 1. Why `same` is often close to 1: signal versus noise

`1 − cosine` compares **directions**. A mean of *N* cells carries a random error in each of the
50 programmes, with a standard deviation of about 1/√N control SD. In 50 dimensions these errors
add up to a noise vector of length √(Σ variances / N): about **0.65 at N = 120** and **0.92 for the
60-cell reference**. If the true response of a guide is shorter than this, the measured direction
is mostly noise, and two independent measurements are nearly orthogonal: `1 − cosine ≈ 1`.

For each guide we estimate the response length **after removing the expected noise**
(`signal² = ‖observed‖² − expected noise²`, set to 0 if negative). With only this number and the
two noise lengths, the expected same-guide value is

$$1-\cos \approx 1-\frac{s^2}{\sqrt{(s^2+\sigma^2_{N=120})(s^2+\sigma^2_{ref})}}.$$

No resampling and no guide comparison enters this prediction.

<!-- s1_read -->
**How to read.** The left panel compares the prediction with the notebook-01 resampling for all
64 guides; the points lie on the diagonal. So the `same` column of cell 44 is almost entirely
a statement about **signal-to-noise per guide**, not about biology or guide agreement. The right
panel shows the signal lengths: for many targets only one or two guides rise above the noise,
and 15 of 64 guides have no detectable programme response at all. Two of these are COTL1 g1 and g4.

This also explains values **above 1**. When a guide has no signal, its value scatters around 1.
The 100 resamples reuse the same finite set of cells, so their average does not converge to
exactly 1: it keeps the particular noise of those cells (for example COTL1 g1 → g2 = 1.09).
A value slightly above 1 is therefore not evidence of opposite responses.

<!-- s2 -->
## 2. The curves of cell 33, guide by guide

Notebook 01 averaged the four guides. Here every line is one **checked** guide *g*
(the 60 reference cells of *g*):

* **Same guide** — build from *N* cells of *g*, check on *g*;
* **Other guide** — build from *N* cells of each of the other three guides, check on *g* (mean of 3);
* **Pool of three** — build from *N*/3 cells of each of the other three guides, check on *g*.

The dashed black line is the notebook-01 curve; the cell asserts that the four coloured lines
average exactly to it. The table below the figure is the full 4 × 4 matrix at N = 120
(rows: guide used to build; columns: guide used to check).

<!-- s2_read -->
**What the split shows.** Only **g2** has a same-guide curve that clearly falls with *N*
(from about 0.87 at N = 12 to 0.72 at N = 150). **g3** falls slowly; **g1 and g4 stay at 1**,
as expected for guides without a detectable programme response. The notebook-01 average
(0.91 at N = 120) was therefore a mixture of one guide with a reproducible direction and two
guides with none. In the "other" and "pool" panels all lines stay near 1: no guide predicts
another. The only pair clearly below 1 in the matrix is g2 ↔ g3 (about 0.91), a weak shared
component that we return to below.

RMSE hardly differs between guides: RMSE measures overall error size, which is dominated by the
same noise for every guide. This is why notebook 01 saw RMSE fall smoothly while direction did not.

<!-- s3 -->
## 3. Why COTL1 g2 looks so strong on the map

The map in notebook-01 cell 28 showed g2 with a response length of 0.57 against 0.18–0.28 for
the others. Possible explanations, from the most boring to the most interesting:

1. **Noise.** g2 has the fewest cells (795), so its mean is noisier.
2. **Cell quality or depth.** g2 cells could differ in UMI count or mitochondrial fraction.
3. **Stronger knockdown.** A deeper COTL1 suppression could give a stronger downstream response.
4. **Something other than COTL1.** The guide could act on other genes.

<!-- s3a -->
**Explanations 1–3 do not work.** After removing the expected noise, g2 still has the largest
signal (0.46), and its direction is reproducible: two random halves of the g2 cells, compared
against different control pools, have cosine ≈ 0.68. g1 and g4 give ≈ 0: they have **no reproducible
programme response**. g2 is not the deepest knockdown (g4 is, −3.65 log2), and its cells have
normal mitochondrial fraction and only slightly more UMI than controls (3,666 vs 3,577; see
section 5 for why even this matters a little).

So the knockdown of COTL1 itself — clear for g2, g3 and g4 — produces **no detectable programme
response** at this cell number. The g2 signal needs another source.

<!-- s3b -->
### 3.1 Which genes does g2 change that its siblings do not?

For every gene detected in at least 5% of control cells we compare each guide with the pooled
cells of its three siblings (a guide-specific, "private" change). Real COTL1 biology should be
shared by the guides that suppress COTL1; a private change points to the guide itself.

<!-- s3c -->
g2 sharply lowers about a dozen genes that its siblings leave untouched — TTLL12, NR6A1, CELF2,
USP46, RBPJ, RABEP1 … — on **different chromosomes** (COTL1 is on chr16). A regulatory cascade
from COTL1 would not single out these genes only in g2. The pattern fits **CRISPRi off-target
binding**: dCas9-KRAB silences a promoter wherever the guide binds, not only at the intended one.
g3 shows a smaller version (TSPAN13, WDFY3). g1 and g4 have essentially no private changes.

### 3.2 What the guide design tables say

The authors' design file (CRISPick output) lists, for every guide, the number of predicted
off-target sites in the TSS window of protein-coding genes (“Tier I”) by CFD score bin.

<!-- s3d -->
g2 is an outlier on every design metric: the lowest on-target score (0.026), **52 promoter sites**
with CFD 0.2–1 (g1: 10, g3: 2, g4: 0) and the worst combined rank of the four (44; the others 1–16). Its spacer `CGGCGGGGATGGGAGCGCGG` is a GC-rich motif that recurs in many
CpG-island promoters. Design scores are predictions made for Cas9 cutting; we now check the genome directly.

### 3.3 Searching the promoters of the genome

We scan ±500 bp around every GENCODE v32 TSS of hg38 (UCSC `hg38.2bit`) for sites matching each
spacer with at most 3 mismatches, followed by an NGG PAM, on both strands. The search is exact
but simple: no bulges and no non-canonical PAMs such as NAG. In the alignment column mismatched
spacer positions are in lower case.

<!-- s3e -->
**This is the most direct evidence in the notebook.** The strongest private decrease of g2,
**TTLL12 (z ≈ −16), has a 2-mismatch site in its promoter**; NR6A1 (−15), KRIT1 and NCL have
3-mismatch sites. The strongest private decrease of g3, **WDFY3 (−13), has a 2-mismatch site**.
All mismatches lie in the 5′ half of the spacer (positions 1–10), far from the PAM, where
dCas9 binding tolerates mismatches best. Not every private gene has a site within these rules
(CELF2, USP46, RBPJ, RABEP1): their sites may have more mismatches, a NAG PAM or lie farther away,
or they may be secondary effects. The g4 hit (COTL1P1) is a COTL1 pseudogene that is not among the detected genes.

### 3.4 How the off-target genes reach the programmes

<!-- s3f -->
Two things build the g2 map. First, a **specific** term: WNT/β-catenin is the only clearly negative
programme, and its largest single contribution is **RBPJ**, one of the private off-target genes.
Second, a **broad upward shift**: 40 of 50 programmes are above the control mean. Section 5 shows
that part of such a uniform shift follows sequencing depth.

### 3.5 Removing the explanations one by one

We recompute the COTL1 responses (i) after removing the depth trend fitted in control cells
(section 5), then (ii) additionally removing g2's private genes from all programmes, and (iii)
removing the private genes of all four guides.

<!-- s3g -->
**Answer for COTL1 g2.** Depth adjustment lowers the g2 signal from 0.46 to 0.32 and nearly
removes g3's (0.22 → 0.08). Removing the 13 private genes that are programme members lowers g2
further to 0.27; E for COTL1 falls from 0.093 to about 0.02 and `pool_gain` to 0. The rest of the
g2 response is reproducible but not tied to single genes; it is consistent with downstream effects
of silencing several genes at once (NCL, BCL2, RBPJ, GLUL are among them), but we do not prove this.

In short: the anomalous g2 column on the map is **a property of the guide, not of COTL1**. COTL1 was
a good choice as a worked example precisely because it was chosen before looking at responses, and
it turned out to be a gene whose knockdown has no detectable programme response here.

<!-- s4 -->
## 4. Across the panel: private repression and neighbouring genes

Is COTL1 g2 an exception? We repeat the private comparison and the promoter scan for all 64 guides.

<!-- s4a -->
**Enrichment.** Genes with a 0–2-mismatch promoter site for a guide are privately repressed by it
far more often than other genes (about 30% with z < −4 against about 0.1%); 3-mismatch sites give
a smaller enrichment. This connects sequence and expression across the whole panel, not just in
one hand-picked example.

**But most strong private decreases have no simple site.** Of the 83 private decreases with
z < −8, only 8 have an NGG site with ≤ 3 mismatches, and only a few lie on the target's own
chromosome. Examples: TMSB10 g1 → COX8A (z ≈ −49), CTBP1 g3 → ADAMTSL4 (−39, 3 mismatches),
SPAG7 g2 → ACY1, MPG g3 → SELENOH. Such single-gene, single-guide decreases are hard to explain
by target biology; remaining possibilities include sites outside our simple rules, guide-specific
integration effects, or other guide-level artefacts. We list them without claiming a mechanism.
Guides with many private decreases include STK24 g2 (216 predicted promoter sites; also only 258 cells),
SH3KBP1 g3, PDHA1 g3/g4 and CTBP1 g4 — the last three appear again in notebooks 02–09.

### 4.1 Neighbouring promoters: shared, not private

A CRISPRi guide silences a region of about a kilobase or more. If another gene starts nearby,
**all guides** of the target may repress it too. Such an effect is shared, so the private comparison
cannot see it; we look for genes within 100 kb of the target that fall (z < −4 versus controls)
in at least two guides.

<!-- s4b -->
Six targets co-repress a neighbour: **IFT25 → LRRC42** (a bidirectional promoter, 0.8 kb apart),
**TMED4 → DDX56** (8 kb), **SPAG7 → PFN1** (19 kb, all four guides), **MGAT4B → SQSTM1** (19 kb,
all four), **GNG5 → RPF1** and **RPL29 → ACY1**. For these targets the "response to the target"
is a response to **two genes**. PFN1 (profilin 1, actin) and SQSTM1 (p62, autophagy) are biologically
active genes, so part of the SPAG7 and MGAT4B programme responses may come from them. This is known
for CRISPRi screens and is why the authors provide `genes_with_MANEselectTSS_within1kb.csv`; in
our panel it reaches beyond 1 kb.

### 4.2 Nearly identical guides

Several guide pairs share 17–19 nt of their spacer, i.e. bind almost the same site shifted by one
or two bases (for example PDHA1 g1–g2 and g3–g4, TMED4 g1–g2–g3). Such pairs are not four independent
reagents: they share the same position relative to the TSS and possibly off-target sites. TMED4 g1
and g2 share the private decrease of SLC39A11; STK24 g1 and g3 share CSKMT and SNHG19. The table uses
notebook numbering (g1–g4 in alphabetical order of the spacer).

<!-- s5 -->
## 5. The hidden depth effect

Notebook 01 said that dividing by the total UMI count of the cell "prevents differences in
measurement depth from translating directly into differences in scores". This is only partly true.
For a gene with a few molecules per cell, `log(1 + 10⁴ x / total)` is not proportional to depth:
a deeper cell detects more of its low-expressed genes, and the mean of the logarithm rises.
Hallmark programmes are dominated by such genes.

<!-- s5a -->
Control cells alone already show the effect: from the lowest to the highest depth quintile, the mean
programme score rises by about 1.6 control SD, and all 50 programmes rise, about 0.95 SD per doubling
of UMI. Among controls, deeper cells may also be biologically different (for example larger cells), so
we test the technical part directly.

**Binomial thinning.** We take control cells with at least 6,000 UMI and randomly keep 50% or 25% of
their molecules. The cells, their RNA and their biology are unchanged; only the measurement is shallower.

<!-- s5b -->
Every programme falls, by about 0.75–0.83 control SD per halving — most of the gradient seen among
control cells is **technical**. A guide whose cells have 10% more UMI than controls therefore gets a
uniform shift of about +0.1 in all programmes, which looks like a "response".

<!-- s5c -->
**Across guides the shift follows depth** (left panel; Spearman correlation shown in the title).
The guides that notebooks 05–07 found to point in the opposite direction, **MPG g2** and
**EPB41L2 g1**, are simply the two deepest guides. The four shallowest are three PDHA1 guides and
CTBP1 g4; all four RPL29 guides lie in the shallowest quarter (ranks 7, 8, 9 and 14 of 64).

The right panel removes the depth trend (each programme score is corrected by its slope on log2 UMI,
fitted in calibration controls) and repeats the notebook-01 comparison:

* **EPB41L2, MPG, GNG5, COTL1**: most of E disappears. Their guide disagreement was mainly
  a difference in depth between guides.
* **PDHA1, STK24, SH3KBP1, CTBP1**: E remains (PDHA1 even increases). These differences are not
  explained by depth.
* **RPL29**: E stays near 0, but `same` rises from 0.32 to 0.50. The good directional agreement of
  RPL29 in notebook 01 was partly the shared depth shift of its four guides.

Depth changes can be real biology — RPL29 is a ribosomal protein, and fewer molecules per cell is a
plausible consequence of its loss. The adjustment therefore does not give "the true response"; it shows
which conclusions depend on depth. With a mean-of-log score, depth and composition are not separable.

<!-- s6 -->
## 6. MGAT4B: why `pool_gain` ≈ −0.001, and what the E values mean

Pooling three guides can only help if the guides **share** a component that pooling averages towards.
To see what E and `pool_gain` look like when the four guides are identical, we shuffle the cells of each
target between its four guides (keeping the group sizes) and repeat the full comparison 20 times.
The range of these 20 values is a rough reference for “no guide effect”; 100 resamples of the same
cells are not independent, so this is a guide, not a test.

<!-- s6a -->
**Reading the table.** 10 of 16 observed E values lie above the shuffled range, but only four
`pool_gain` values do (COTL1, CTBP1, IFT25, PDHA1). The last column counts guides with signal
above 0.3: most targets have one or two such guides. Pooling helps when all four guides carry a
related response (CTBP1, PDHA1); it cannot help when only one guide has a response.

<!-- s6b -->
**Answer for MGAT4B.** Only g3 has a programme response above noise (signal 0.47; the other guides
0–0.19). Therefore `same` is below 1 only for g3 (0.74), which lowers the average `same` and gives
E = 0.076; but every "other" and every pooled construction contains no shared response to recover,
so all of them are ≈ 1 and **`pool_gain` ≈ 0**. The value −0.001 is zero: across the 100 resamples
it has SD 0.14, and the shuffled range is about −0.02 to +0.03. The same logic explains RPL29's E ≈ 0
(section 5) from the opposite side: all four guides share one large shift.

Two further MGAT4B details: its transcript is detected in only 7% of control cells, so the knockdown
estimate is imprecise; all four guides also repress the neighbour SQSTM1 (section 4.1); and g4 privately
lowers LTBR, SRSF11 and the adjacent pair REXO5/ERI2 — one site between two neighbouring genes can silence both.

<!-- s7 -->
## 7. Knockdown per guide: what the median in cell 44 hides

Cell 44 reported the **median** knockdown of four guides. The figure shows each guide with a 95%
cell-bootstrap interval, and the fraction of control cells in which the target is detected.

<!-- s7a -->
The median hides large differences: COTL1 g1 (−0.4) against g4 (−3.7), IFT25 g2 (−1.1) against g1
(−4.0), MPG g3 (−1.8) against g1 (−4.5). GNG5 is weakly suppressed by all guides (−0.6 to −1.4),
although it is well detected. For SH3KBP1 (2% of controls), ETHE1 (6%) and MGAT4B (7%) the estimates
rest on very few molecules; the long intervals show this. Knockdown depth alone does not explain
programme responses: COTL1 g4 is the deepest guide and has none.

<!-- s8 -->
## 8. Summary: explanations and what they change

The table is generated from this run.

<!-- s8b -->
### What this means for the next notebooks

* **Notebook 02 (PDHA1 vs RPL29).** RPL29's low E is partly a shared depth shift; the PDHA1 guide
  difference survives depth adjustment. PDHA1 g1–g2 and g3–g4 are near-identical pairs, and g3/g4 have
  many private decreases: read their contrast as "two sites", not four independent guides.
* **Notebooks 05–07 (common direction).** Opposite-signed guides (MPG g2, EPB41L2 g1) are the deepest
  guides; a model with one direction per target plus a depth term may fit better.
* **Notebook 08 (CTBP1 g4).** CTBP1 g4 is among the shallowest guides and has private decreases
  (for example CNBP); its outlying transfer error may be partly depth and guide-specific effects.
* **General.** Before calling a guide difference biological, check signal-to-noise, depth, private
  repression and neighbours. Each takes one cell of existing data.

These are post hoc explanations. A clean test would use a pre-specified, depth-robust score (for example
scores on depth-matched downsampled counts) and a pre-specified list of off-target and neighbour genes.

<!-- s9 -->
## 9. Saving the results

Tables and four figures are written to a separate run folder; nothing from notebook 01 is overwritten.

<!-- sources -->
**Sources.**

- [Drepanos et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.04.736492v1.full) and the
  [authors' guide design and TSS tables](https://github.com/ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq/tree/main/reference).
- [Broad GPP sgRNA designer documentation](https://portals.broadinstitute.org/gpp/public/software/sgrna-scoring-help):
  CRISPRi Tier I = TSS region of a protein-coding gene; Match Bin I: CFD = 1, II: 0.2–1, III: 0.05–0.2.
- Genome: UCSC [hg38.2bit](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/) (MD5 verified);
  TSS: GENCODE v32.
- CRISPRi specificity and neighbouring genes: [Gilbert et al., 2014](https://doi.org/10.1016/j.cell.2014.09.029);
  [Replogle et al., 2022](https://doi.org/10.1016/j.cell.2022.05.013) (genome-wide Perturb-seq, K562).
- Knockdown depth and response: [Jost et al., 2020](https://doi.org/10.1038/s41587-019-0387-5).
