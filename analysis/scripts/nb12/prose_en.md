<!-- title -->
# Notebook 12 · Do the verdicts recur in other captures?

**CBIO7102 · K562 day 7 and day 10, A549 day 7 · CRISPRi · part 3, stage 4** · [Russian main copy](12_timecourse_replication.ipynb) ·
protocol [timecourse-replication-v1](../docs/protocol/timecourse-replication-v1.md) ·
[decision 020](../docs/decisions/020-timecourse-replication.md) ·
[consultation 007](../docs/consultations/007-timecourse-protocol.md)

**Why this notebook.** Every earlier check of the project's CRISPRi findings re-partitioned one capture: K562, CRISPRi,
day 14 — splits, models, other representations (the CRISPRko comparison used a separate capture, but of the other
modality). Here, for the first time, the CRISPRi findings are tested in additional CRISPRi transductions: the cells are
different. The authors (Drepanos et al., 2026) transduced the same Cas9 and dCas9-ZIM3-KRAB lines with the same
libraries at staggered time points and harvested all of them on the same day: K562 on day 4, 7, 10 and 14, and A549 on
day 7. The earlier version of their dataset (Zenodo 20722064) holds these captures.

**What changes, and what does not.** Only the capture. The representation (Hallmark-50), the criterion (`same`,
`other`, E, the common-direction envelope, the equal-budget transfer) and the knockdown measures are those of the frozen
protocols, and every yardstick — measurable genes, programme scales, control pools — is re-estimated inside each capture.
Absolute values are not compared between captures; verdicts are.

| capture | role |
|---|---|
| K562 day 14, CRISPRi | the report's capture; the **bridge**: the new code must reproduce the saved day-14 results first |
| K562 day 7, day 10 | **replication arms**: separate transductions of the same lines |
| A549 day 7 | **generalization arm**: another cell line |
| K562 day 4 | **diagnostic only**: responses are unlikely to be complete by day 4; enters no matrix cell |
| day 14 with mixed controls | **diagnostic only**: the day-14 CRISPRi cells against the controls of both lines |

**Two differences by design.**
- **Mixed controls.** On day 4, 7 and 10 and in A549 the CRISPRko and CRISPRi cells were encapsulated together and share
  the ten intergenic control guides; nothing in the objects attributes a control cell to a line. The control pools are
  therefore formed from all control cells, as the authors' own measurements are. Every CRISPRi response here is measured
  from a baseline that is partly the Cas9 line; this can **mask or create** disagreement between guides, and neither
  direction is known in advance.
- **COTL1 is not analysed outside day 14.** The spacer of its g4 is in both libraries, so in a combined capture its
  cells cannot be attributed to the CRISPRi line. The capture columns use 15 targets; every COTL1 cell there is
  "unavailable".

**Expected in advance, not biology.** Day 7 and part of day 10 were sequenced more shallowly than day 14, so `same` is
expected to rise and more targets to become precision-limited; responses seven or ten days after transduction may be
smaller or differently composed; A549 expresses other genes.

**Reading rules fixed before the data.** "Unavailable" (too few cells, an undetected target) is not a failure to
replicate. A verdict that recurs on day 7 and day 10 recurs in two more transductions of the same design, the same
lines and libraries and the same harvest day — not in an independent laboratory. A verdict lost on both days is "not
retained at either additional K562 time point". A different verdict in A549 is a **limit of generalization** to another
line, not a failed replication. Matching verdicts do not establish matching responses.

**How to read the sections.** As in parts 1–3: **Question** · **What is compared with what** · **Result** · **What it
does not prove**. Splits overlap and model ranges are simulations, not confidence intervals; technical replicates are
not biological replicates.

<!-- audit_md -->
## 1. Cohort audit: are the captures what the protocol assumes?

**Question.** Before any response is computed: does every capture contain the cohort's guides, identified by their
spacer sequences, with the cell numbers the authors published?

**What is compared.** Per capture: cells, guides and control cells; whether each of the 64 cohort spacers occurs under
exactly one label of the right target; cells per cohort guide against the authors' coverage tables; the depth (median
UMI and genes per cell) and the technical replicates. Requirements per target, all four guides: 180 cells for part 1
(120 + 60), 200 for the model and the transfer.

<!-- audit_read -->
*Table 1: the capture summary (cells, guides, controls, depth, and the cohort counts recomputed from the coverage
table); Table 2: the technical replicates; then the quantiles of cells per cohort guide. Counts from the deposited
objects and the authors' coverage tables; nothing simulated.*

**Result.** The audit passed in every capture: each of the 64 cohort spacers occurs under exactly one label of its own
target, the cells per guide equal the authors' published coverage tables, and every capture holds the ten control
guides, all their cells labelled `Both`. The combined captures analyse 15 targets (COTL1 is excluded by the protocol);
at Day 7, Day 10 and in A549 all 15 meet the part-1 requirement (180 cells in every guide) and the model and transfer
requirement (200), the smallest cohort guide holding 383, 262 and 685 cells. At Day 4 MPG and RPL29 have one guide below
200 cells (188 and 197), so 13 targets are available there for the model and the transfer.

Depth in the deposited objects: the median UMI per cell is 2,434 at Day 7, 3,624 at Day 10, 5,643 in A549 and 3,526 at
Day 14 — 0.69, 1.03 and 1.6 times Day 14. These medians are lower than the paper's Table 1 values that the protocol
quotes, in every capture it quotes, and Day 14 stands lower relative to the others than in that table. By the objects,
Day 7 is shallower than Day 14 (its replicates at 3,369 and 1,943), Day 10 is as deep overall with a shallower first
replicate (2,627), and A549 is deeper. The precision loss expected in advance from depth therefore concerns Day 7 and
the first Day-10 replicate, not A549.

**A recorded defect.** The audit's own summary columns `excluded_targets`, `analysed_targets`, `targets_part1` and
`targets_model` count COTL1 in the combined captures (three of its four guides are CRISPRi-only), although the protocol
and the capture runs exclude it there. No verdict used these columns. The counts above are recomputed in this notebook
from the audited coverage table, and the next section asserts that each capture run analysed exactly that many targets.

**What it does not prove.** The audit shows that the guides are the cohort's guides and the counts are the published
ones; it says nothing about responses. Technical replicates are two encapsulations of one cell mixture, not biological
replicates.

<!-- bridge_md -->
## 2. Bridge: does the stage-4 code reproduce day 14?

**Question.** Before any other capture is read, the same code on the day-14 CRISPRi capture must give what is already
published; otherwise a difference between days could be a difference between programs.

**What is compared.** On the full 16-target day-14 cohort: part 1 `same`/E (notebook 01), the model comparison
(`panel_v1`), the transfer summary and decomposition (`guide_transfer_v1`), the dominant-guide table (part 2), the
knockdown table and same-site pairs (notebook 01.6), the per-guide depth offsets (notebook 01.5) and the COTL1 g2
private z values, each against its saved table with a stated tolerance.

<!-- bridge_read -->
*Table: the 13 bridge checks — the largest absolute difference from the saved table and the tolerance fixed in the
protocol.*

**Result.** All 13 checks pass. Run on the full 16-target Day-14 cohort, the stage-4 code reproduces notebook 01's
part 1, `panel_v1`'s model comparison, `guide_transfer_v1`'s summary and decomposition, the dominant-guide ratios of
part 2, notebook 01.6's knockdown table, Cochran Q and same-site pairs, notebook 01.5's depth offsets and programme
shifts, and COTL1 g2's private z against three siblings — each within its tolerance; the g1 + g3 version of that z
agrees with a separately written computation. Differences between captures below are not differences between programs.

**What it does not prove.** The bridge shows that the code computes what the earlier notebooks computed. It does not
make Day 14 a standard the other captures ought to match.

<!-- precision_md -->
## 3. Precision of one guide: `same` and V1

**Question.** How many targets are precision-limited in each capture?

**What is compared.** `same` at N = 120 (60 reference cells, 100 repeats, the notebook-01 seeds) for every target with
enough cells, in each capture. V1: `same` > 0.75. The claim "for most targets the question is undecidable" is retained
in a capture if V1 holds for more than half of its targets with 180 cells in every guide.

<!-- precision_read -->
*Figure 1. `same` of every target in each capture — one guide's response compared between two disjoint samples of its
cells. Measured on cells; nothing simulated. Dashed: the V1 threshold. Day 4 (grey) is diagnostic only.*

**Result.** V1 holds for 9 of 15 targets at Day 7, for 8 of 15 at Day 10 and for 7 of 15 in A549, against 12 of 16 at
Day 14. The claim "for most targets the question is undecidable" (V1 in at least 8 of 15) is therefore retained at Day 7
and Day 10 and lost in A549 by one target. The depth expected in advance does not show as a general rise of `same`:
it is higher than at Day 14 for 6 of 15 targets at Day 7, for 5 at Day 10 and for 4 in A549. In K562 the most precise
targets stay the same — CTBP1, PDHA1, RPL29 and NDUFV2 are far below the line at all three K562 time points. In A549
the picture rearranges: CTBP1, PDHA1 and RPL29 (Day-14 `same` 0.279, 0.377, 0.316) have `same` 0.900, 0.860 and 0.796
there, while STK24, SPAG7 and IFT25, precision-limited at Day 14, fall below the line.

**What it does not prove.** `same` measures how closely one guide's response repeats in that capture, not how large it
is. The comparison with Day 14 above only checks the expectation stated in advance; `same` values are not compared
across captures as effects — only the V1 verdict is.

<!-- model_md -->
## 4. The common-direction model: V2 and V2\*

**Question.** Does the disagreement between guides exceed the common-direction model in each capture, against that
capture's own model?

**What is compared.** For every target, the number of the 20 splits in which the observed E lies above the highest model
upper bound (`original_norms`), and the median `same` gap between data and model. V2: 20 of 20; V2\*: V2 with |gap| <
0.015; both "unavailable" unless all 20 splits are available. The report's claim concerns PDHA1 and CTBP1.

<!-- model_read -->
*Figure 2a. For each target and capture, the number of the 20 splits in which the observed E lies above the highest
model upper bound; bold: 20 of 20 (V2). The model ranges are simulated (250 simulations per split); E is measured.*

**Result.** V2\* — above every model range in 20 of 20 splits *and* the model reproducing the target's precision —
holds for PDHA1 at Day 10 only. At Day 7 PDHA1 is above every model range in 20 of 20 splits too, but the model does not
reproduce its precision (gap +0.040); in A549 it is above in 8 of 20 splits. CTBP1 is above in 1, 13 and 5 of 20 splits
at Day 7, Day 10 and in A549. The claim "the difference exceeds the common-direction model — for two targets" is
therefore lost at Day 7, mixed at Day 10 (PDHA1 yes, CTBP1 no) and lost in A549. Other targets exceed instead: STK24 is
above every model range in 20 of 20 splits in all three captures (in 8 at Day 14) and reaches V2\* in A549 (gap
−0.004); IFT25 is above in 19, 20 and 20 splits (0 at Day 14); GNG5 at Day 10. Section 9 shows that pooling the
controls of the two lines removes V2\* for both named targets even at Day 14, where those controls also differ by
capture.

**What it does not prove.** "Above every model range" is not a test: the procedure is uncalibrated and the splits
overlap. STK24 and IFT25 were not named in advance; their exceedance is a post hoc observation, not a new claim. A V2\*
lost at Day 7 or in A549 may reflect precision, the time after transduction, the mixed baseline or the other cell line,
and these captures do not separate them.

<!-- transfer_md -->
## 5. Equal-budget transfer: V3

**Question.** Does spreading 60 cells over three guides still improve the direction of transfer to a fourth guide?

**What is compared.** The number of the 20 splits in which three source guides beat one (V3 needs 20 of 20), and the same
count for two source guides beside it. The report's claim concerns CTBP1 and PDHA1.

<!-- transfer_read -->
*Figure 2b. The number of the 20 splits in which spreading the 60-cell budget over three source guides gives the
held-out fourth a better direction than one source guide (Δcos k = 3 minus k = 1 below zero); bold: 20 of 20 (V3).
Measured on cells; nothing simulated.*

**Result.** PDHA1 keeps V3 at Day 7 and at Day 10 (20 of 20 splits, and 20 of 20 with two source guides). CTBP1 keeps it
at Day 10 (20 of 20) and not at Day 7 (15 of 20). In A549 neither does (CTBP1 6, PDHA1 12 of 20). The claim "budget spreading
improves direction for two targets" is therefore mixed at Day 7, retained at Day 10 and lost in A549; no other target
reaches V3 in any of the three captures.

**What it does not prove.** A V3 that recurs is a verdict recurring in another transduction of the same design, not the
same response recurring; the gain is a property of these guides at this budget, not a rule for other genes.

<!-- knockdown_md -->
## 6. Knockdown: do the guides of one gene suppress it differently?

**Question.** Do claims 1 and 2 of the report — guides of one gene suppress the target to different depths, and guides at
the same genomic site still differ — recur?

**What is compared.** Per gene, the target's expression in each guide's cells against the calibration controls (log2,
bootstrap SE over the guide's cells, 2,000 resamples), Cochran's Q across the four guides at p < 0.05/16, for genes
whose target is detected in at least 10% of the calibration controls; and the 13 fixed same-site pairs of notebook 01.6
(|z| > 2). Rules: claim 1 is retained if more than half of the assessable reference genes are heterogeneous; claim 2 if
at least 3 of the 13 pairs differ.

<!-- knockdown_read -->
*Figure 3. log2 of the target's RNA in each guide's cells against that capture's calibration controls — every guide
of every target, per capture. Measured; nothing simulated. A guide whose cells show no target transcript sits at the
floor (MGAT4B at Day 7, not informative there).*

**Result.** Of the 8 reference genes (heterogeneous at Day 14), all informative in all three captures, 4 are
heterogeneous at Day 7, 6 at Day 10 and 8 in A549: claim 1 ("guides of one gene suppress the target differently") is
lost at Day 7 (not more than half) and retained at Day 10 and in A549. In A549, 13 of the 15 genes, all informative
there, are heterogeneous. Claim 2 ("same-site pairs exist and still differ") needs at least 3 of the 13 pairs
separated: 0 of 11 assessable pairs at Day 7 (lost); 2 of 11 at Day 10, with 2 pairs unavailable that could still
make 3 (unavailable); 6 of 13 in A549 (retained). Of the 5 pairs separated at Day 14, none separates again with the same
sign at Day 7, 1 does at Day 10 (NDUFV2 g2–g1) and 3 in A549 (NDUFV2 g2–g1, TMED4 g3–g1, TMED4 g3–g2); PDHA1 g3–g4
separates in A549 with the opposite sign.

**What it does not prove.** A549's smallest cohort guide has 685 cells, against 383 at Day 7 and 262 at Day 10, so its
Cochran Q has more power: more heterogeneous genes there is not more heterogeneity of knockdown. Passing claim 2 shows
that some same-site pairs differ — not that the original five do, or with the same sign.

<!-- private_md -->
## 7. A response that belongs to the guide: COTL1 g2

**Question.** Do the two strongest private decreases of COTL1 g2 (TTLL12 and NR6A1) recur?

**What is compared.** The per-gene z of g2 against its siblings — here g1 and g3 only, because g4's cells cannot be
attributed to the CRISPRi line in a combined capture. Retained if both z < −5. The same restricted comparison is computed
on day 14 and shown beside; it is not the report's three-sibling value.

<!-- private_read -->
*Table: z of TTLL12 and NR6A1 in COTL1 g2's cells against its siblings — g1 + g3 + g4 (Day 14, the report's
comparison) and g1 + g3 (every capture). Measured; nothing simulated.*

**Result.** Both private decreases recur in every capture. Against g1 + g3, TTLL12 has z −10.0, −14.1 and −13.0 and
NR6A1 −11.9, −12.8 and −17.4 at Day 7, Day 10 and in A549, against −14.5 and −13.4 for the same restricted comparison at
Day 14. The claim "a visible response can belong to the guide" is retained in all three captures (both z below −5). At
Day 4 the two z are −3.8 and −5.7. The mock rows repeat Day 14, because this z compares g2 with its siblings; control
cells enter only through the detection filter.

**What it does not prove.** The comparator is g1 + g3, not the report's three siblings, so these are not the report's
z values. The recurrence supports these two decreases of COTL1 g2 only — not the report's other private decreases and
not an off-target mechanism, which nothing here tests.

<!-- depth_md -->
## 8. The association with sequencing depth

**Question.** Does claim 7 — part of the difference between guides is associated with depth — recur?

**What is compared.** The Spearman correlation, over the guides with 180 cells or more, between each guide's depth offset
(median log2 UMI minus that of the controls) and its mean programme shift. Retained if ρ ≥ 0.5 — a descriptive threshold
for the association across guides, not a technical fraction of E.

<!-- depth_read -->
*Table: Spearman ρ over guides between the depth offset (median log2 UMI of the guide's cells minus that of the control
cells) and the guide's mean programme shift.*

**Result.** ρ is 0.75 at Day 7, 0.88 at Day 10 and 0.88 in A549 over the 60 guides of the 15 targets, against 0.78 at
Day 14 over 64. Claim 7 ("part of the difference is associated with depth") is retained in all three captures by the
threshold of 0.5.

**What it does not prove.** This is an association across guides. It does not say how much of E is attributable to
depth, technically or biologically: part 3's depth-adjusted column shows how E changes under one calibration-only linear
adjustment at Day 14, which does not identify that share either. A depth offset and a programme shift can both follow
from a stronger perturbation.

<!-- mock_md -->
## 9. Diagnostic: day 14 with the controls of both lines

**Question.** How much does pooling the controls of the two lines move the verdicts in material where the lines are
known?

**What is compared.** The day-14 CRISPRi cells analysed twice: against CRISPRi controls (the report) and against the
CRISPRi and CRISPRko controls pooled (genes common to both objects; the frozen control split; seeds unchanged). This is
not a correction for day 7, day 10 or A549, and it enters no matrix cell: at day 14 the two lines' controls also differ
by capture.

<!-- mock_read -->
*Tables: Day-14 CRISPRi cells against CRISPRi controls (the report) and against the pooled controls of both lines;
then the median `same`, `other`, E and mean programme shift over the 15 targets analysed in every capture.*

**Result.** Changing only the control pool moves the Day-14 verdicts a long way. `same` falls for 16 of 16 targets
(median 0.824 → 0.450), so V1 holds for no target; V2\* is lost for PDHA1 (gap −0.019) and for CTBP1 (15 of 20 splits);
V3 stays for both and is gained by EPB41L2 and MPG. The median mean programme shift moves from −0.004 to −0.123: in the
mock every guide's response carries a large shared offset. Day 7, Day 10 and A549 do not show this signature: their
median `same` (0.783, 0.784, 0.748) is close to Day 14's and their median shift is small (0.007, 0.013, −0.035).

**What it does not prove.** At Day 14 the controls of the two lines were captured separately, so the mock's offset also
contains a capture difference that the combined captures lack; the mock is neither a bound nor a correction for them.
It shows that, in this material, V1 and V2\* respond strongly to the baseline while the named targets' V3 stayed
retained (two other targets gained it) — not that V3 is invariant to the baseline. A V2\* lost at Day 7 or in A549 must
be read accordingly: possibly the baseline, not established as such. The median shift is a crude index; a smaller offset
can still create or hide disagreement.

<!-- day4_md -->
## 10. Diagnostic: K562 day 4

**Question.** What does the earliest time point show?

**What is compared.** The same quantities on day 4 (the authors' technical replicate 2 only; replicate 1 was excluded by
them for inadequate detection). Day 4 enters no matrix cell: the authors state that transcriptional effects are unlikely
to be complete by then.

<!-- day4_read -->
*Table: the Day-4 verdict quantities. Diagnostic only.*

**Result.** At Day 4 V1 holds for 2 of 15 targets; `same` is higher than at Day 14 for only 4 of 15, with median `same`
0.606 and median E 0.209 (Day 14: 0.824 and 0.076). Unlike the mock, E is larger rather than compressed, and the median
shift (0.057) lies, in size, between those of the combined captures and of the mock. The median knockdown over the four guides is
weaker than at Day 14 for 15 of 15 targets (Figure 3, grey). V2 holds for GNG5 and IFT25, V3 for EPB41L2, IFT25 and
STK24; PDHA1 and CTBP1 reach neither. COTL1 g2's two private z are −3.8 and −5.7.

**What it does not prove.** The authors expect transcriptional effects to be incomplete at Day 4, and Day 4 differs from
the other captures in time, replicate structure and baseline together; what lowers its `same` is not determined here,
and nothing here is a time course. Day 4 enters no cell of the matrix.

<!-- matrix_md -->
## 11. The capture columns of the verdict matrix

**Question.** What do the other captures say about each claim of the report?

**What is compared.** Rows are the 13 claims of the report's §5; columns are K562 Day 7, K562 Day 10 and A549 Day 7,
filled by the rules fixed in the protocol. Claims 3, 4 and 13 are "not tested" here; the averaging claim is an algebraic check,
not replication evidence; claim 9 is read as "no upper-range exceedance" for RPL29.

<!-- matrix_read -->
*Tables: the three capture columns of the verdict matrix with the rule that decided each cell; the dominant guide and
R_t of every target in every capture.*

**Result.**
- **In all three captures** claim 5 (COTL1 g2's two private decreases), claim 7 (the depth association) and claim 11
  are retained; claim 11 is an algebraic check, not evidence of replication.
- **K562 Day 7 and Day 10, the replication arms.** Retained at both: claim 6 (most targets undecidable) and claim 9
  (RPL29 above its own range in 0 of 20 splits at each). Mixed between the days: claim 10 (Day 7 mixed — PDHA1 yes,
  CTBP1 no; Day 10 retained), claim 8 (Day 7 lost; Day 10 mixed — PDHA1 yes), claim 1 (Day 7 lost, Day 10 retained),
  claim 12 (R_t > 4 in 2 of 15 targets at Day 7, lost; in 4 of 15 at Day 10, retained). Claim 2 is lost at Day 7 and
  unavailable at Day 10.
- **A549 Day 7, the generalization arm.** Claims 1, 2, 5, 7 and 11 retained; claims 6, 8, 9, 10 and 12 lost — RPL29
  lies above its own range in 8 of 20 splits; R_t > 4 in 3 of 15 targets.
- Claims 3, 4 and 13 are not tested here.

Per target and verdict: **PDHA1's transfer gain (V3) recurs at both additional K562 time points**; CTBP1's recurs at
Day 10 only, so claim 10 is a mixed outcome, reported without a vote. PDHA1's V2\* recurs at Day 10 only. **CTBP1's
excess over the model is lost at both additional K562 time points** — by the reading fixed in advance, its support
remains confined to Day 14. The protocol's clause for a recurrence of the named-target claims needs PDHA1 *and* CTBP1 at
both days; neither V2\* nor V3 meets it. Matching verdicts are not matching responses: CTBP1's dominant guide is g4 in
every capture, STK24's g2 and TMED4's g4, whereas PDHA1's is g2 at Day 14 and in A549 but g1 at Day 7 and Day 10.

**What it does not prove.** A verdict retained at Day 7 and Day 10 recurs in two more transductions of the same lines
and libraries, in the same design, harvested on the same calendar day — not in an independent laboratory. An A549 loss
is a limit of demonstrated generalization under this measurement, not a failed replication. A lost K562 verdict carries
the caveats stated in advance: depth at Day 7, the time after transduction, the mixed baseline. Columns do not vote.

<!-- conclusion -->
## Conclusion

**What recurs in other transductions.** The precision picture at both K562 time points (claim 6); COTL1 g2's two
guide-private decreases (claim 5) and the depth association across guides (claim 7) in all three captures. PDHA1's V3
recurs at both additional K562 time points; CTBP1's recurs at Day 10 only. This extends the descriptive evidence for
PDHA1's V3 beyond partitions of the Day-14 capture, within the same design, lines, libraries, laboratory and harvest
day; it does not meet the protocol's joint clause for PDHA1 and CTBP1, and it is recurrence of a verdict, not
demonstrated recurrence of the same response.

**What does not.** That two named targets exceed the common-direction model: CTBP1's excess is not retained at either
additional K562 time point, and PDHA1's is retained at Day 10 but not at Day 7, where it lies above every model range in
all 20 splits but the model does not reproduce its precision. Day 7 is shallower and both days are earlier after
transduction; and in the Day-14 mock, pooling the controls of the two lines (which there also differ by capture) removed
V2\* for both named targets while their V3 stayed retained — a diagnostic, not evidence that V3 is invariant to the
baseline (two other targets gained V3 there). These losses therefore cannot be attributed separately to depth, time or
the baseline. Claim 1 (knockdown) and the dominant-guide frequency are retained at Day 10 and lost at Day 7; claim 2 is
lost at Day 7 and unavailable at Day 10.

**In A549.** The knockdown heterogeneity, the same-site pairs, the private decreases and the depth association
generalize; the precision picture, the model and transfer results for PDHA1 and CTBP1, RPL29's absence of an excess and
the dominant-guide frequency do not — limits of demonstrated generalization to a second line under this measurement,
not failed replications. STK24 reaches V2\* there; it was not named in advance.

**What it does not prove.** Reproducibility is not cause, low precision is not absence of an effect, compatibility
with a model is not proven equality — and recurrence across two transductions of one design is not independent
replication. These captures weaken "one culture, one day, one capture" only for the claims they retain and only as far
as "the same lines, libraries and harvest day". A difference between days is not a time course of biology: the captures
differ in depth, baseline and time together.

<!-- questions -->
## Questions for self-study

1. Take two guides whose responses are proportional, a·u and b·u, and add the same offset vector c to both, as a
   mixed control pool does. Why does the cosine between them change? Find one case where the offset hides a
   disagreement and one where it creates one.
2. Day 7 was sequenced more shallowly than day 14. Which verdicts would you expect to be lost for that reason alone, and
   which change could a shallower capture not explain?
3. Why is a verdict that holds on day 7 and day 10 still not an independent replication of the day-14 result? List
   everything the captures share.
4. Why is a different verdict in A549 called a limit of generalization rather than a failed replication?
5. A target is "unavailable" in a capture because one of its guides has too few cells. Why must it not be counted as
   "not replicated" — and what would counting it that way do to the matrix?

<!-- sources -->
## Sources

**Data.** Drepanos et al., 2026, head-to-head CRISPRko/CRISPRi Perturb-seq: [Zenodo 20722064](https://zenodo.org/records/20722064)
(the earlier version of concept 20722063; `K562_Day4.Rds`, `K562_Day7.Rds`, `K562_Day10.Rds`, `A549_Day7.Rds`, the
combined objects) and [Zenodo 21282294](https://zenodo.org/records/21282294) (Day 14 split by modality, the report's
capture). The authors' coverage tables: GitHub `ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq` at commit `bcb9a68`.
Gene sets: MSigDB Hallmark 2025.1.Hs (Liberzon et al., 2015).

**Protocol and records:** [timecourse-replication-v1](../docs/protocol/timecourse-replication-v1.md) ·
[verdict-matrix-v1](../docs/protocol/verdict-matrix-v1.md) · [decision 020](../docs/decisions/020-timecourse-replication.md) ·
[consultation 007](../docs/consultations/007-timecourse-protocol.md) (protocol review).

**Runs read by this notebook**, pinned with manifest hashes in [timecourse_runs_v1.json](../config/timecourse_runs_v1.json):
audit [`20261017T175640Z_timecourse_audit_v1`](../results/runs/20261017T175640Z_timecourse_audit_v1/manifest.json), Day-14 bridge [`20261017T175646Z_timecourse_K562_Day14_CRISPRi`](../results/runs/20261017T175646Z_timecourse_K562_Day14_CRISPRi/manifest.json), mock
[`20261017T175811Z_timecourse_K562_Day14_mock_mixed`](../results/runs/20261017T175811Z_timecourse_K562_Day14_mock_mixed/manifest.json), [`20261017T180043Z_timecourse_K562_Day7`](../results/runs/20261017T180043Z_timecourse_K562_Day7/manifest.json),
[`20261017T180155Z_timecourse_K562_Day10`](../results/runs/20261017T180155Z_timecourse_K562_Day10/manifest.json), [`20261017T180329Z_timecourse_A549_Day7`](../results/runs/20261017T180329Z_timecourse_A549_Day7/manifest.json),
[`20261017T180543Z_timecourse_K562_Day4`](../results/runs/20261017T180543Z_timecourse_K562_Day4/manifest.json) (all Slurm job `232791`). Acquisition [`20261017T155035Z_timecourse_acquire_v1`](../results/runs/20261017T155035Z_timecourse_acquire_v1/manifest.json)
(two failed attempts kept); conversions `20261017T155100Z_…_K562_Day7`, `20261017T155236Z_…_K562_Day10`,
`20261017T155521Z_…_K562_Day4`, `20261017T155630Z_…_A549_Day7`. Superseded, kept as records: the Day-14 bridge and mock
of job `232764` (`20261017T175218Z_…`, `20261017T175342Z_…`), repeated in job `232791` after that job's audit stopped on a
deleted interim file; their verdict, part-1, knockdown and matrix tables are byte-identical to the repeats.

**Code:** [30_acquire_timecourse.py](../scripts/30_acquire_timecourse.py) ·
[31_convert_timecourse.py](../scripts/31_convert_timecourse.py) · [32_timecourse_audit.py](../scripts/32_timecourse_audit.py) ·
[33_run_timecourse.py](../scripts/33_run_timecourse.py) · [timecourse.py](../src/ogfg/timecourse.py) · build
[scripts/nb12](../scripts/nb12/build.py), execution [34_run_twelfth_notebook.py](../scripts/34_run_twelfth_notebook.py).

**Continues** the [report](../reports/report.md), §9 item 3; its verdicts enter part 3's verdict matrix.
