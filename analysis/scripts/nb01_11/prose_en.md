<!-- intro -->
# 01.11 · CTCF around the guides: where it is, and what it relates to in the knockdown and the response

**CBIO7102 · K562 · CRISPRi · day 14 · a continuation of notebooks 01.6 and 01.6b**

CTCF is the main insulator protein of mammalian chromatin: it binds a 19-bp motif and, with cohesin, anchors the loops
and domain borders that separate one regulatory neighbourhood from the next. In this experiment a dCas9-KRAB guide
represses a promoter by depositing repressive chromatin around itself. That raises seven questions, and this notebook
asks them for the 64 guides of the 16 genes:

| Question | Section |
|---|---|
| **A.** Where is CTCF relative to each guide, and what lies around each target? | 3–4 |
| **B.** Does CTCF at the guide relate to how deeply the guide knocks down its target? | 5 |
| **C.** Does the repression reach the target's neighbours, and less so across CTCF? | 6 |
| **D.** Do the genes that respond sit at CTCF-bound promoters more often than comparable genes? | 7 |
| **E.** Is any guide's response a CTCF-loss response: (a) CTCF mRNA, (b) CTCF's targets, (c) the profile of a CTCF knockdown in another screen? | 8 |
| **F.** Is CTCF found at the promoters of the guides' predicted off-target sites? | 9 |
| **G.** Does a K562 association replicate elsewhere? Only if one exists — none does. | 11 |
| The link to sequencing depth, and the summary | 10–11 |

**Status.** An analysis notebook of the CTCF task (`agent/ctcf/TASK.md`). **Inferential results are read from
manifested runs**; this notebook computes descriptive summaries and figures and records them in its own manifested
run. Each file is checked against its sha256 before it is read.
The tests were fixed in [decision 300](../../docs/decisions/300-ctcf-plan.md) before any relation was computed and
reviewed by two advisors (consultation 301, Amendment 1). **Amendments 2–6 were written after results had been
seen** — B's reading, the withdrawal of the motif endpoint, D's failure, E(c)'s gate and the withdrawal of B1's
position adjustment — and each is marked where it applies. The gene pages' readings describe annotation after looking at it. The rank-sum p-values treat every cell as
an independent observation, as in 01.6b: they rank within this experiment and do not replace a repeated culture. The
answer of each question is stated in its own terms; this notebook does not count negatives.

<!-- setup_note -->
## 0. Setup

Sources, all already computed: the 01.6 maps and guide table (`20260929T215332Z_notebook01_6`, shown unchanged); 01.6b's
panels rebuilt for all genes (`20261029T190142Z_ct_panels`); the CTCF annotation (`20261029T200642Z_ct_features`);
the CTCF tracks under each map (`20261029T214406Z_ct_maps`); the runs of questions B, D, E(a), E(b), E(c) and F. The
functions behind them are in `src/ogfg/ctcf_features.py`, `ctcf_panels.py` and `ctcf_relations.py`, with tests in
`tests/test_ctcf_*.py`. Figures of other runs are shown quantised to 128 colours to keep the notebook small; the files
themselves are not changed.

<!-- s1 -->
## 1. What "CTCF here" means

* **Five K562 CTCF ChIP-seq experiments** from ENCODE (ENCSR000AKO, BPJ, EGM, DWE, DMA — five labs), each as fold
  change over its control and as conservative IDR peaks. They are named by the last three letters of the accession.
* **Support.** A base is CTCF-bound at support *k* when peaks of at least *k* different experiments cover it; a region
  is a maximal run of such bases. Support ≥ 2 is the primary definition. Support is counted base by base, so two
  experiments that only touch each other's peaks never add up to one site.
* **Cohesin.** RAD21 and SMC3 ChIP-seq of K562, the same way. A CTCF region "with cohesin" overlaps a cohesin peak.
* **Motifs.** CTCF motif hits were sought with FIMO, which in `--text` mode computes no q-values. Correcting
  within each motif collection over every tested position — 398,546 for JASPAR 2026, 135,002 for HOCOMOCO v14 —
  leaves **no hit** (decision 300, Amendment 2), so no motif or orientation is used below.

<!-- s1_read -->
**How to read it.** Two-thirds of CTCF regions carry cohesin, and about a fifth of all promoters lie within 1 kb of
one. CTCF near a promoter is therefore common; the question is whether it is *where the guide is*.

<!-- s2 -->
## 2. Checks on control cells

Each test below was also run where no perturbation exists — on control cells drawn like a guide's cells, or on
**placebo groups**: same-size draws from the evaluation control pool, each with its own depth-matched calibration
reference. If a test calls something there, it cannot be trusted on guides.

<!-- s2_read -->
**How to read it.** The rebuilt panels reproduce 01.6b exactly, and no placebo group is called by any CTCF-loss
reading. E(c)'s gate was declared before its run — but it is one corrected placebo family, not a repeated estimate
of size, so passing it does not establish a calibrated CTCF-specific test (section 8). The last rows belong to
question B: its position adjustment was **withdrawn** after review (decision 300, Amendment 6) because it ranked
floating-point noise for four of the nine set-A genes; the sizes shown document the withdrawn procedure and are not
used for a reading.

<!-- s3 -->
## 3. Where CTCF is: the 16 genes at a glance

The table gives, per gene: how many peaks are called inside the 01.6 map window (−500 … +700 bp) and by which
experiments, how many guides have a spacer inside a peak, the strongest CTCF and RAD21 signal in the window and where it
lies, the promoter CTCF (±1 kb), how much the four guides differ in footprint CTCF and in knockdown, the CTCF regions
within ±100 kb, and how far the median GENCODE TSS lies from the design TSS (the neighbour rule of 01.6b counts from the
median TSS; section 6).

<!-- s3_mid -->
**Reading the first figure.** A conservative peak lies inside the window for **4 of 16 genes**, and three of those
four are called by a single experiment. Only in **EPB41L2** do the guides cut inside a peak (support 2). RAD21, by
contrast, rises 6- to 69-fold inside every window, mostly within 300 bp of the TSS (orange ticks):
**at these promoters cohesin is the more consistent feature than a called CTCF peak.**

The second figure reads every guide's footprint in each experiment separately.

<!-- s3_read -->
**How to read it.** The experiments disagree at the scale of a guide. Over the 64 footprints they agree moderately
(Spearman 0.21–0.61); within one gene — which is what question B ranks — the mean agreement of a pair of experiments
runs from −0.225 to +0.483 over set A (8–9 informative genes per pair) and from −0.145 to +0.370 over all 16. In
SPAG7 two experiments show enrichment and three show depletion at the same four footprints; in STK24 two tracks give
one value to g1–g3, EGM varies only slightly, and two see no signal there at all. The consensus also rests on unequal
evidence: **20 of the 64 guide consensuses omit at least one experiment**. What follows is narrow and matters for
section 5: *absence of a called peak does not establish absence of enrichment* (STK24, section 4), and these
representations are not shown to resolve occupancy differences among guides 1–129 bp apart.

<!-- s4 -->
## 4. Genes one by one

Each page shows:

1. **The 01.6 map**, unchanged: the four guides, the K562 chromatin under them and each guide's knockdown.
2. **The CTCF tracks on the same x range.** Top: CTCF fold change in the five experiments (thin lines) and their
   median (grey). Second: the peaks each experiment calls (one row each) and the support profile (black step: how
   many experiments cover each base). Third: RAD21 and SMC3. Bottom: the guides with their KD, their footprint CTCF
   and how many experiments' peaks cover the spacer; the cCRE strip.
3. **The wide view**: CTCF regions (support ≥ 2) within at least ±100 kb, dark when they carry cohesin, and the
   neighbours tested in 01.6b, with the CTCF regions between counted from the median TSS / from the design TSS. The
   dotted line is the median TSS; for some genes it lies tens of kilobases away (section 6).
4. **The table of the four guides**: offset, cells, KD on the 01.6 map (question B's primary outcome) and with
   depth-matched controls (its sensitivity), CTCF and RAD21 at the footprint, and the three E readings.
5. **A checklist and a short reading**, computed from the same tables. The rank correlation in the checklist is a
   description of four points, not a test; the test is in section 5.

<!-- s5 -->
## 5. B: CTCF at the guide and the depth of knockdown

**The question.** If CTCF at the guide's footprint hinders dCas9-KRAB, guides with more CTCF should knock down less;
if CTCF marks a chromatin state that resists repression, the same direction follows for a different reason. The two
cannot be told apart here, and neither can be tested through the motif (section 1). What remains is the ranking: within
each gene, do the four guides' CTCF signals rank with their knockdowns?

**How it was tested (decision 300, Amendments 1 and 3).** For each gene the Spearman ρ between footprint CTCF (the
median log2 fold change over the experiments that see signal) and the KD; the mean over the genes of **set A** — the
nine genes whose guides differ in knockdown beyond chance in 01.6 — is the primary statistic, with a permutation null
that shuffles within genes. B1 and B2 form a family of two, corrected by Holm. Positive ρ means: more CTCF, weaker
knockdown (KD is negative).

<!-- s5_mid -->
**Reading the figure.** Look at the x ranges first. In TMSB10 the four footprints differ by 0.07 log2, in MGAT4B by
0.15 — the ranking that ρ uses treats such differences as a full contrast. In EPB41L2, the only gene whose guides sit
in a peak, ρ = +0.95; in SH3KBP1 −1.00; in PDHA1 +1.00. Positive values outnumber negative ones.

<!-- s5_read -->
**How to read it.**

* **B1 did not meet its family criterion: Holm-adjusted p = 0.065.** The marginal estimate on the nine set-A genes
  is mean ρ +0.407 (nominal p 0.033). The sensitivity sets (13 and 16 genes) have nominally smaller p; they are
  sensitivities, not the test.
* **Position cannot be separated from the feature.** Neighbouring footprints read the same smooth signal, so within
  a gene the guide's offset ranks with its footprint CTCF: six of the nine set-A genes at |ρ| ≥ 0.77, three of them
  exactly ±1. The position-adjusted sensitivity is **withdrawn** (decision 300, Amendment 6): it ranked arithmetic
  error for four of those nine genes, and on the five that leave a residual at all it gives +0.08 (p 0.82) — a
  different gene set from the primary, so not a sensitivity of it. Position is an unresolved alternative, not a
  measured one.
* **No individual experiment detected an association** (second table): mean ρ from −0.150 to +0.254, varying in
  sign, minimum BH q = 0.778.
* **Power, conditional on the generator.** Settings r = 0.3 / 0.5 / 0.7 give endpoint power 0.21 / 0.65 / 0.97 at
  the family threshold. These are generator settings, not exact population mean correlations, and the generator
  holds the CTCF feature fixed — so this cannot exclude an effect hidden by the measurement limits of section 3.
* **B2** (promoter CTCF against the gene's mean knockdown, 16 genes): partial ρ +0.28, p 0.31, bootstrap interval
  −0.31 to +0.72, power not simulated — it neither shows nor excludes an association.

**B's answer**: a marginal association that did not meet its criterion, confounded with guide position and not
reproduced by any single experiment. About a steric effect of CTCF it says nothing either way.

<!-- s6 -->
## 6. C: does the repression reach the neighbours, and less so across CTCF?

**The question as planned.** If KRAB repression spreads from the target's promoter, the target's neighbours should go
down, and less so when CTCF lies between. 01.6b already counted the neighbours within 100 kb that decrease. The test
would ask whether neighbours with CTCF between decrease less than those without.

<!-- s6_read -->
**Why there is no test (decision 300, Amendment 2 §3).** The number of CTCF regions between a target and a neighbour
grows with distance (Spearman +0.76): CTCF regions are everywhere, 2–15 within ±100 kb of every target. The neighbours
with **no** CTCF between are all the nearest ones of their targets. Repression that simply fades with distance, without any CTCF
effect, would therefore produce exactly the pattern the test looks for. A null that keeps distance leaves too few
pairs. The decisive geometry, under 01.6b's median-TSS rule: of the 32 tested neighbour pairs (12 targets), 27 have
CTCF between, **only four targets contribute both exposure states** (GNG5, IFT25, RPL29, TMED4; five under the
design-TSS rule), and **all five unexposed pairs are their target's nearest tested neighbour** (0.8–32.8 kb), while
seven other nearest tested neighbours are exposed. That concentration of the unexposed pairs among the nearest
neighbours leaves inadequate overlap for the specified comparison. **The specified C test is therefore not admissible on these data**; this is a statement about the design, not about CTCF,
and it does not forbid a descriptive distance–response look. What remains is the configuration, on every wide view
in section 4.

**A second finding on the way.** 01.6b measures neighbours from the target's **median** GENCODE TSS. For several genes
that point lies far from the promoter the guides act on — SH3KBP1 +141 kb, EPB41L2 +93 kb, STK24 +28 kb, CTBP1
+12 kb, MGAT4B +5 kb. Measured from the design TSS, the count of CTCF regions between changes for 5 of the 32 tested
pairs, and EPB41L2, SH3KBP1 and STK24 have no tested neighbour under the median rule (nor does PDHA1, for which the two
TSSs coincide). Any later neighbour analysis should measure from the design TSS.

<!-- s7 -->
## 7. D: do the responding genes sit at CTCF-bound promoters?

**The question.** Genes that respond to a guide (q < 0.05 in 01.6b) are compared with non-responding genes **matched**
on what makes a gene easy to detect or to move — expression, detection, variability, depth sensitivity, GC and CpG,
open chromatin, promoter marks, length. D1 is per target: genes passing q < 0.05 in at least two guides of the target
with the same sign (targets with at least 10 such genes). D2 is per guide: the decreases of that guide alone.

**What happened.** The first attempt failed its own feasibility check, and the advisor found four defects in it, all
mine (Amendment 4). The corrected attempt is a **masked audit**: it reads no CTCF value and asks only whether the
matching can work. The gates were fixed in the script before any width was tried: in **every** unit at least 80 % of
responding genes must find a control, with every covariate balanced to |standardised difference| ≤ 0.10.

<!-- s7_read -->
**How to read it.** Each point is one unit at one caliper. Narrow calipers balance well but keep almost no genes;
wide ones keep the genes and lose the balance. The shaded corner — both gates passed — stays almost empty, and no
caliper puts every unit in it (only three units ever pass, all CTBP1 guides in D2). **No admissible calibrated D
comparison was obtained**, and the corrected audit read no CTCF endpoint. The failed first implementation had
computed CTCF differences for 19 rows and left them uninspected. What this establishes is the failure of *this*
matcher and *this* ladder on these data — not that no acceptable matching exists under any method, and nothing
about CTCF.

<!-- s8 -->
## 8. E: is any guide's response a CTCF-loss response?

Three readings, each with its direction fixed before the run:

* **E(a), CTCF mRNA.** Does any guide lower CTCF's own transcript? The rank-sum test of 01.6b on CTCF, one-sided down,
  Benjamini–Hochberg over 64 guides.
* **E(b), CTCF's targets.** Do the genes CTCF activates fall together? A univariate linear model (ULM) over CTCF's
  targets in CollecTRI, against random gene sets matched in size, sign balance and expression.
* **E(c), another screen's CTCF knockdown.** Does a guide's response resemble the response to CTCF knockdown in the
  Replogle et al. 2022 K562 screen? Correlation over shared genes, before and after removing the axes common to all
  knockdowns, against 300 knockdown profiles matched to CTCF's in cells and knockdown strength.

<!-- s8_read -->
**How to read it.**

* **E(a)**: no guide lowers CTCF mRNA at q < 0.05 (the most negative z, CTBP1 g4, −2.39), and no placebo group
  does. CTCF is caught in only about 16 % of cells, so the test is weak: when CTCF's UMIs are thinned at random in
  groups of control cells **of the median guide size (1,242 cells)** and the group is tested as a guide would be, a
  50 % loss is found in 40 of 40 repeats, a 30 % loss in 16, a 20 % loss in 4 (table above). Real guides hold 218 to
  2,534 cells, so this is a conditional simulated sensitivity, not a per-guide guarantee — and it is about the
  transcript only, not CTCF protein or binding.
* **E(b)**: no guide and no placebo group, in either reading; the smallest q is 0.99. Of the 53 targets measured,
  52 are activated by CTCF and one repressed, so the statistic carries almost no sign information; and the target list
  comes from RNA, so coherence would not have been evidence of binding.
* **E(c)**: no placebo group was rejected by the operational gate, and **no guide is called**. That gate is one
  corrected placebo family, not a repeated estimate of size, so it does not establish a calibrated CTCF-specific
  test: E(c) is a descriptive reference-profile comparison. Its resolution is fixed by the design — with 300
  references the smallest attainable p is 1/301, and under BH over 64 guides **no rejection set of one to four
  guides is possible**; five at the floor would suffice, and larger groups of near-floor values could also pass. The
  observed minimum q is 0.2126, at COTL1 g4, which sits at the floor in both readings where no placebo group does: a
  description, not a candidate. The reference profile is itself weak (CTCF at 0.65 of control in 109 cells), and the
  screen's power was not quantified. The run was not repeated with more references: that would change the reference
  set's composition as well as its resolution, so it would be a new, labelled analysis.

<!-- s9 -->
## 9. F: CTCF at the promoters of predicted off-target sites

Each guide's predicted off-target sites with up to 4 mismatches (notebook 01.8's scan) in another gene's promoter,
split by whether that promoter is CTCF-bound and whether the site lies inside a CTCF region; "decreased" means the gene
goes down at q < 0.05 in that guide's 01.6b panel. Intervals are clustered by target. This table feeds the separate
off-target task; it models nothing.

<!-- s9_read -->
**How to read it.** The rate of decrease falls steeply with mismatches (the line under the table). **CTCF-bound
promoters carry the higher point estimate in all three mismatch classes.** Sites lying inside a CTCF region are
higher at 3 and 4 mismatches, but at 0–2 mismatches they show 0 decreases among 4 pairs from 2 targets, and that
interval collapses to [0, 0] — every resampled cluster is all-zero, so the bootstrap cannot produce an event and the
interval quantifies nothing. It is the one pair of intervals that does not overlap, and it carries no weight. No
rate is tested against another (Amendment 2 §7): this shows neither a CTCF effect nor its absence.

<!-- s10 -->
## 10. The link to sequencing depth

<!-- s10_read -->
**How to read it.** Depth moves almost every gene: the shallowest and deepest fifths of the control cells differ at
q < 0.05 in nearly all tested genes. That is why every comparison here uses depth-matched controls (01.6b's rule).
B's primary outcome is the 01.6 KD and the depth-matched KD is its sensitivity; the two are nearly identical, so B's
answer does not depend on that choice.

<!-- s11 -->
## 11. Summary

<!-- s11_static -->
**What we learned.**

1. **CTCF is around every target but under the guides of only one.** Peaks are called in the 01.6 window for 4 of 16
   genes; only EPB41L2's guides cut inside a peak. Within ±100 kb every target has 2–15 CTCF regions, two-thirds with
   cohesin. At the promoters themselves **cohesin (RAD21) is the more consistent signal**.
2. **The observed cross-experiment rank agreement does not establish reliable resolution of occupancy differences
   among closely spaced guides**: absence of a called peak does not establish absence of enrichment (STK24), BPJ's
   strongest enrichment lies over RPL29's guides while the others' lies upstream, and within a gene two experiments'
   rankings agree little. This limits B1's interpretation and its conditional power calculation.
3. **B1 did not meet its family criterion** (Holm p 0.065); it is confounded with guide position and no single
   experiment reproduces it.
4. **C and D: no admissible test or comparison for the specified designs** — statements about those designs on these
   data, not about CTCF.
5. **E: no candidate** on any of the three readings; E(a)'s power is stated, E(b)'s is not quantified, E(c) could not
   have called one guide alone.
6. **F: descriptive**: CTCF-bound promoters have higher point estimates in all three mismatch classes; site overlap
   has the exception of 0/4 decreases at 0–2 mismatches, whose degenerate [0, 0] bootstrap interval supplies no
   credible exclusion bound.
7. **The neighbour rule of 01.6b measures from the median TSS**, which for five genes lies 5–141 kb from the
   promoter the guides act on.

**What would change the reading.** A CTCF measurement at guide resolution that replicates between experiments (for
example CUT&RUN in the same K562 line, ideally in the perturbed cells); more genes with spread guides, and a
chromatin covariate that separates position from occupancy, for B; a neighbour design with comparable pairs at equal
distance with and without CTCF between, measured from the design TSS, for C; a different matching scheme or many
more genes for D; and for E(c), enough references that a single guide could reach the threshold, with that number
fixed before looking.

**Limitations.** One cell line, one time point, ChIP-seq from other K562 cultures; 16 genes and four guides each;
cells as observations; CTCF mRNA measured in few cells; the regulon and the external profile come from RNA.

**A pause for yourself.**

1. In STK24 four of the five CTCF tracks peak 140–180 bp upstream of the TSS, where RAD21 peaks too, but no
   experiment calls a peak there — and the guides sit downstream of it. For question B, would you rather use the
   peak support or the signal? What does each choice cost?
2. EPB41L2's median TSS lies 93 kb from the promoter its guides act on. What does that do to the question "is there
   CTCF between the target and its neighbour"?
3. E(c) passed its gate and called no guide, yet one guide alone could never have been called. Which number would you
   fix before looking, and how would you choose it?

<!-- save_note -->
## 12. Saving

The run folder receives the tables shown above (support levels, control checks, the 16-gene overview, the four-guide
table of every gene page, B's endpoints, the neighbour rules, the endpoint summary), the six figures of this notebook
and `parameters.json` with the sha256 of every file read.

<!-- sources -->
**Sources.**

- [Drepanos et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.04.736492v1.full): the K562 CRISPRi data, day 14.
- [ENCODE Project Consortium, 2020](https://doi.org/10.1038/s41586-020-2493-4): the K562 CTCF, RAD21 and SMC3 ChIP-seq
  and the cCREs; accessions in `config/ctcf_sources_v1.json`.
- CTCF and cohesin in genome folding: [Rao et al., 2014](https://doi.org/10.1016/j.cell.2014.11.021);
  [Merkenschlager & Nora, 2016](https://doi.org/10.1146/annurev-genom-083115-022339).
- The comparison screen for E(c): [Replogle et al., 2022](https://doi.org/10.1016/j.cell.2022.05.013).
- CTCF's targets for E(b): CollecTRI, [Müller-Dott et al., 2023](https://doi.org/10.1093/nar/gkad841); the ULM
  statistic as in decoupler, [Badia-i-Mompel et al., 2022](https://doi.org/10.1093/bioadv/vbac016).
- Notebooks [01.5](01_5_open_questions.ipynb) (neighbours), [01.6](01_6_guide_context.ipynb) (maps and KD),
  [01.6b](01_6b_guide_response.ipynb) (the response panels) and [01.8](01_8_guide_offtarget_atlas.ipynb) (the
  off-target scan).
- [Decision 300](../../docs/decisions/300-ctcf-plan.md) with Amendments 1–6,
  [decision 306](../../docs/decisions/306-ctcf-notebook.md) for this notebook, and the reviews
  [306](../../docs/consultations/306-ctcf-report.md) and [307](../../docs/consultations/307-ctcf-done-check.md).
