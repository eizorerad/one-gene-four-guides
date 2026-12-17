<!-- intro -->
# 01.6 · Where the guide sits: TSS, K562 chromatin and target knockdown depth

**CBIO7102 · K562 · CRISPRi · day 14 · between notebooks 01.5 and 02**

Notebook 01.5 showed that the guides of one target repress the gene itself to very different depths
(COTL1 g1: −0.4 log2, g4: −3.7), and knockdown depth is the first thing to account for before calling a difference between
cellular responses "biological". Here we ask: **why do the guides of one gene repress their target unequally, and do the
position of the guide and the K562 chromatin around it explain it?**

The occasion was a look at the four COTL1 guides on a UCSC map: g1 lies entirely inside the ENCODE promoter cCRE, on the most
accessible stretch of the four guides, and one could expect it to repress deepest. The data say the opposite. The notebook tests whether this is
chance or a pattern, for all 64 guides at once (16 genes × 4), and then goes through **every gene separately**.

**The main limit is in the set-up.** The four guides of a gene sit within tens of bp of one promoter, within a gene DNase and the
histone marks follow the position of the guide almost like a ruler, and guides whose breaks are 1–3 bp apart (the same position and
chromatin) also differ in knockdown. So we first look at how guides at one place differ (section 3) and only then ask whether
anything else is detectable.

| Question | Section |
|---|---|
| What does the design say about the guides and how is knockdown depth measured? | 1–2 |
| How much do guides at the same place differ? | 3 |
| Where does transcription start in K562 for each gene, what chromatin lies under each guide and what varies within a gene? | 4–6 |
| Do the guides of a gene differ by more than measurement noise allows? | 7–8 |
| Do position, chromatin and sequence explain knockdown depth within genes? Which effects could have been seen at all? | 9 |
| Do the guides sit near the real K562 TSS? | 10 |
| What can be said about each of the 16 genes? | 11 |
| How does this connect to the project question, the programme response? | 12–13 |

**Scope.** We selected the guide features after examining the earlier exploratory analysis. Associations based on four guides per gene require independent validation.

<!-- setup_note -->
## 0. Setup

The cells below read the coordinates of the 64 guides (run `20260929T183041Z_cohort_guide_coordinates_v1`: every spacer with its PAM
was matched to hg38), the tables of notebook 01.5 and the ENCODE K562 data — bigWig signals and cCREs in bigBed, downloaded by
`scripts/00_download.sh` (sizes and md5 checked, checksums in `data/raw/CHECKSUMS.txt`). The files are read by a small reader of
our own, `src/ogfg/bigwig.py`, checked on synthetic files and on UCSC API values for nine windows. The numerical functions are in
`src/ogfg/guide_context.py`, with tests.

<!-- s1 -->
## 1. Guides: coordinates and design features

For every guide we take the position of the spacer and PAM in hg38 and features from the authors' design table (CRISPick output):

* **offset** — distance from the Cas9 break to the design TSS in the direction of the gene (positive = downstream). The cell
  checks that our calculation gives all 64 values of the design table;
* **`author_id`** — the guide number in Drepanos et al. (`COTL1_2` and so on), for cross-reference with the paper. The g1–g4
  numbering in this notebook is the one of notebooks 01–09 (alphabetical by spacer);
* the **RS3seq score** (`on_target`), the **DHS flag** (`dhs`) and the **picking round** (`picking_round`). The ruleset is named
  `RS3seq-Chen2013` in the design file; we read it as the sequence-only Rule Set 3 for the Chen 2013 tracrRNA variant
  (DeWeirdt et al., 2022), a model of Cas9 sgRNA activity in CRISPR screens. Whether a score built for Cas9 transfers to dCas9-KRAB
  is exactly what hypothesis H3 asks. The round is described in the "Picking Notes" column: CRISPick first took guides in the zone
  [TSS+25, TSS+75] with DHS = 1, then relaxed the requirements (we check the exact rule in section 6).

<!-- s1_read -->
Example — COTL1: offsets 17, 91, 69 and 220 bp (the widest spread in the panel), spacer GC 60–85%. For all other genes the four
guides lie between +2 and +92 bp from the design TSS: the designer picked from the window [TSS−50, TSS+300], but almost all picked
guides ended up in a narrow band near the start. Positions differ little within a gene — a limit of the whole notebook.

<!-- s2 -->
## 2. Target knockdown depth

The definition is the one of notebooks 01 and 01.5: the mean normalised expression of the target in the guide's cells (CP10k over
all UMI of the cell) relative to the calibration controls, in log2. The cells and the control split are the same. We recompute
it from the counts and check that it matches the 01.5 table. New: 2,000 cell bootstrap resamples instead of 300, and a second
spread, `se_guide`, in which **only the guide's cells** are resampled. In a difference between guides of one gene the control
cancels, so this is the spread needed to compare guides; the interval `kd_low`–`kd_high` includes the control as well.
To check the estimate we add the within-gene ranking by the fraction of cells with the target detected and by the mean raw UMI count
(no depth normalisation), and a "floor": if 5% of the cells carry a wrong guide (the estimate of Jost et al.), the target cannot look
repressed deeper than −4.32 log2.

<!-- s2_read -->
The knockdown of all 64 guides matches notebook 01.5 (largest difference 3·10⁻⁷, float32 rounding). For COTL1 g1 the estimate is
−0.43 with a narrow interval, for the other three it is −2.70 to −3.65. The within-gene ranking by the mean ratio agrees with the
ranking by the detection rate (mean Spearman 0.85) and by raw UMI (0.88): the choice of estimator barely changes it. Four guides reach
the floor or beyond (ETHE1 g3, MPG g1, RPL29 g1, SPAG7 g2); their depths are not ranked against each other. A reminder of what this
measures: the **mean** of the target transcript over the guide's cells. A mixture of fully repressed cells and cells that escaped
looks like partial knockdown; the mean cannot tell them apart. Cell survival to day 14 and 3′ capture (a transcript cannot be
attributed to a TSS) are further limits.

<!-- s3 -->
## 3. The same place: how much do such guides differ

Pairs of guides of one gene on the same strand whose breaks are at most 3 bp apart lie at the same place: their position and
chromatin are identical, only the spacer differs (and possibly unmeasured properties of the sgRNA itself). Whatever these pairs differ by, position and chromatin cannot explain it,
so it bounds from above what they can explain. We compute the difference in knockdown (`d_depth`: positive = the guide with the higher RS3seq
score is deeper), its z against `se_guide`, and the share of within-gene variance present at a fixed site: the mean of
`(Δ² − se_a² − se_b²)/2` over pairs against the mean within-gene variance (both after noise removal, in log2²). The share is a ratio of two averages over 13 pairs from 9 genes and
does not hold still, so it is also printed with every gene counted once, with the one opposite-strand pair of the same kind added, and with the genes resampled;
the count of pairs beyond 2 SE needs no variance estimate and is the sturdier statement.


<!-- s3_read -->
There are 13 pairs with breaks at most 3 bp apart, in 9 genes; 5 of them differ in knockdown by more than 2 SE, where about 0.6 would by noise alone (NDUFV2 g1–g2: 1.44 log2,
z 4.0; TMED4 g1–g3: 1.21, z 3.9; TMED4 g2–g3, NDUFV2 g1–g3, PDHA1 g3–g4). The pairs are not independent: TMED4 gives three pairs from three guides and NDUFV2 two from three, so 5 pairs share a guide and at most 10 are independent.
The median |difference| is 0.36 log2 against a median within-gene SD of 0.65 log2. So guides at the same place often differ by more than measurement noise allows, and position and chromatin cannot explain that by construction.
**How much of the within-gene variance this is cannot be said reliably:** the headline ratio is 30%, but 7% when every gene counts once, 35% within set A (9 pairs in 5 genes) and 62% when the one opposite-strand pair within 3 bp is added
(MPG g3/g4: 2.39 log2, z 7.5), and resampling the nine genes gives −47% to 145%. A further consequence: the 64 guides are only 48 different places (breaks within 5 bp on either strand; the 13 pairs above use the stricter rule of at most 3 bp on the same strand),
and IFT25, NDUFV2, PDHA1 and TMED4 have two places per gene; the effective number of independent guides is below 64.


<!-- s4 -->
## 4. Where transcription starts in K562

The TSS in the design table comes from the Ensembl v113 annotation. In K562 a different start may be the active one. In
Horlbeck et al. (2016) the move from Ensembl annotation to TSSs found from CAGE (FANTOM) is named as an important improvement of
guide design for CRISPRi; for example the authors explain the difference in guide phenotypes for VCP by the change of TSS source
([note 16](../../docs/reading/16_horlbeck2016_crispri_v2_design.md)). So we look at K562 data: the signal of RNA 5′ ends from RAMPAGE
(ENCSR000AER, two independent cultures) and CAGE (ENCSR000CJN, two replicates), which marks the starts of transcripts.

For each gene we add the |signal| of the four tracks of the right strand within ±1 kb of the design TSS. The TSS is called
**resolved** if the total is at least 20 (the threshold was written into decision 014 before any association was viewed) **and** the RAMPAGE
and CAGE peaks separately lie within 50 bp; **ambiguous** if the signal is strong but the assays disagree; **weak** if there is little
signal. The threshold partly reflects expression level and the depth of the ENCODE libraries, not only TSS uncertainty: the peak position of
weak genes is not interpretable.

<!-- s4_read -->
**Result.** The TSS is resolved for 9 genes of 16. For 8 of them the peak lies within 34 bp of the design TSS (EPB41L2, MPG, NDUFV2, PDHA1, RPL29,
SPAG7, TMED4, TMSB10). The exception is **GNG5**: the peak is at +377 bp from the design TSS (RAMPAGE +411, CAGE +377), with a total signal of 676.0,
the strongest in the panel. None of the GENCODE v32 starts of this gene lies near that peak: they are at 0, +16 and +2748 bp. IFT25 is ambiguous
(RAMPAGE 0, CAGE +125). For six genes the signal is weak — COTL1, CTBP1, ETHE1, MGAT4B, STK24 and SH3KBP1 (the last has zero signal within ±1 kb of the design TSS).
For them we do not know where the guides sit relative to the real K562 TSS. Three genes are resolved on little signal — MPG, SPAG7 and TMED4 (pooled 37.3, 71.4 and 79.1 against the threshold of 20) —
and at such depth the agreement of the two assays within 50 bp is a weak test (MPG: RAMPAGE +33, CAGE −1). The design TSS is a GENCODE v32 start for 9 genes of 16.


<!-- s5 -->
## 5. K562 chromatin and cCREs under each guide

For every guide we read the ENCODE K562 signals in hg38: **DNase** (ENCFF414OGC, read-depth normalized signal), **H3K4me3**
(ENCFF806YEZ) and **H3K27ac** (ENCFF849TDM), both fold change over control. The track units differ, so only values of the same
track can be compared. The windows were fixed beforehand (decision 014): for DNase the mean over the guide's footprint (spacer +
PAM, 23 bp, what dCas9 covers), for the histone marks the mean over 201 bp around the break (a nucleosome scale). Horlbeck et al. also
read ENCODE signal over the bases of the site together with the PAM. From the K562-specific ENCODE4 cCRE table we take the number of
footprint bases inside an element of class Promoter (`promoter_bp`) and the class of the element at the break.

<!-- s5_read -->
All tracks cover every base of every window. A K562 promoter cCRE covers the whole footprint of 51 guides, part of it for 4, none of
it for 9; among the latter are all four IFT25 guides, which lie in the gap between two promoter cCREs, and three SH3KBP1 guides in an
element of class Low-DNase. So "inside a promoter cCRE" barely separates guides within a gene: the feature changes only for COTL1,
GNG5, MGAT4B and SH3KBP1.

<!-- s6 -->
## 6. Features: what varies within a gene and how the features relate

Only a feature that differs *within* a gene can explain differences between the guides of that gene. So every check below compares
the guides of each gene with one another: differences between genes (expression level, promoter quality) cannot create an association.
The cell shows the median range of each feature within a gene, the number of genes where it is constant, the relation of chromatin to the
offset within genes, the check of the CRISPick "picking round" rule and a look at the DHS flag.

<!-- s6_read -->
**Within a gene chromatin is a re-encoding of position.** The mean within-gene Spearman correlation of the offset with DNase is −0.75, with
H3K4me3 0.88, with H3K27ac 0.96; it is exactly ±1 in 12, 16 and 14 genes of 16; the median max/min over the four guides is 1.52, 1.19 and 1.28. So DNase and
the histone marks rank the guides within a gene almost as the offset does (edge of the nucleosome-free region and the first nucleosome), and
the difference in magnitude is small. They are not independent hypotheses; a result "DNase predicts knockdown" would be indistinguishable
from "position predicts knockdown". The distance from the preferred zone differs within a gene for only 5 genes of 16, the DHS flag and the
promoter-cCRE overlap for 4. The picking round encodes the design exactly: 1 — DHS = 1 in the zone, 2 — DHS = 0 in the zone, 3 — outside the zone but within [0, 100],
4 — beyond (one guide, COTL1 g4). **The DHS flag and DNase.** The mean DNase is 5.5 for DHS = 0 against 2.7 for DHS = 1 — a between-gene effect: 8 of the 19 guides with flag 0
are in TMED4 and NDUFV2, the most accessible promoters. Within the four genes where the flag varies the DNase of the flag-1 guides is higher in three (CTBP1 +1.68,
IFT25 +2.28, RPL29 +0.63) and lower in one (COTL1 −1.13): the design broadly agrees with K562 within genes.

<!-- s7 -->
## 7. The overall picture: where the 64 guides sit and how deeply they repress

Upper figure: each point is a guide, its position is the offset from the design TSS, its colour is the knockdown; the bar is the
dominant K562 TSS (green resolved, olive ambiguous); genes with a weak signal have no bar, because the position of a peak in a weak signal is noise. Grey bands are the design window and the preferred zone.
Lower figure: knockdown per guide with two intervals — a thin line, the 95% cell bootstrap including the shared control, and a thick line, the guide's cells only (±1.96 `se_guide`).
The thick one is what compares guides of one gene, because the control cancels in their difference: two guides can be separated although the thin lines overlap. Above the points is the share of control cells where the target is detected;
a dotted line marks the floor.


<!-- s7_read -->
The guides sit in a tight group close to the design TSS; for GNG5 the real K562 TSS lies far to the right of all four, and for the six genes with a weak signal
(COTL1, CTBP1, ETHE1, MGAT4B, SH3KBP1 and STK24) there is no bar, because the signal is too weak to place a TSS. Knockdown runs from −0.43 (COTL1 g1) to −5.48 (SPAG7 g2) log2; the weakest gene mean is GNG5, −0.94, and
the median spread within a gene is about 1.5 log2. Within one gene the depths differ several-fold, while the positions differ
by tens of bp.


<!-- s8 -->
## 8. Do the guides of one gene differ by more than noise?

If the four guides repressed the gene equally, the differences between their estimates would be explained by cell noise. We test
this with Cochran's Q with weights `1/se_guide²` (the control, shared by the four guides, cancels in a difference): homogeneity is
rejected at p < 0.05/16 (Bonferroni over 16 genes). In addition we find the guide that differs most from the weighted mean of the
others and check whether the remaining three are homogeneous, and count how many of the six pairs are separated at 2 SE. The verdict of a gene is one of:
**not resolvable** (target detection in controls below 10% or no pair separated), **uniform** (Q p ≥ 0.05), **suggestive** (0.05/16 ≤ p < 0.05),
**context constant, knockdown not** (Q significant and all four breaks within 20 bp), **one guide deviates** (the other three homogeneous, p ≥ 0.01) and
**several guides differ**. Q compares cell noise only; there are no independent cultures in the data.

<!-- s8_read -->
9 genes of 16 are heterogeneous beyond noise: COTL1, GNG5, IFT25, MPG, NDUFV2, PDHA1, RPL29, TMED4 and TMSB10 (set A of the next section). Verdicts: not resolvable —
6 (CTBP1, EPB41L2, ETHE1, MGAT4B, SH3KBP1, STK24: for three of them target detection is below 10%, for the others no pair is separated),
several guides differ — 5 (COTL1, GNG5, IFT25, MPG, RPL29), context constant, knockdown not — 3 (NDUFV2, PDHA1, TMED4),
suggestive — 1 (SPAG7, p 0.004 just above the threshold), one guide deviates — 1 (TMSB10). The phrase "one guide deviates" would be wrong for NDUFV2, PDHA1 and TMED4:
there the four guides sit next to each other, and even guides of one place are separated. The SPAG7 verdict is the one most sensitive to the floor of −8 log2 that a bootstrap resample without any molecule receives
(it truncates the SE of g2, the guide where it is active): with the floor at −12 and −20 the Q p is 0.009 and 0.023, so "suggestive" stays, and set A does not change.


<!-- s9 -->
## 9. Do position, chromatin and sequence explain knockdown depth within genes?

For each feature we compute the Spearman rank correlation with knockdown **depth** (−log2) within each gene (four points) and average over genes. Sign: a positive
value means deeper knockdown at a higher feature value. The reference distribution comes from shuffling the knockdowns between guides within each gene
(200,000 times), recomputed on the genes where the feature varies at all. Set A is the nine genes with a heterogeneous Q: it is selected on the knockdown values and their
noise, not on the association with the features; such a selection does not change the permutation reference (the multiset of (knockdown, SE) pairs of a gene does not change), so
it does not affect the type-I error. Detection ≥ 10% (13 genes) and all 16 genes are robustness checks. **Primary tests** (Holm over three): the signed offset, the RS3seq score
within genes and the same score in same-place pairs (sign test: the guide with the higher score is deeper). The other eight features are secondary (Benjamini–Hochberg q over ten),
and three are outside any correction (promoter-cCRE overlap, the guide's cell count as a reverse-causation diagnostic, design-window coverage — defined beforehand
but added to the tests after the COTL1 look). Before the tests, a power calculation; it doubles as a positive control of the pipeline.

<!-- s9_power_read -->
Set A has nine genes; the null SD of the mean correlation is 0.192, and p < 0.05 needs |mean rho| of at least 0.38. A planted within-gene correlation of 0.3 is found with
probability 0.27, 0.5 with probability 0.68, 0.7 with 0.98 (at 0.05; at the first Holm threshold 0.0167: 0.16, 0.51 and 0.94). The positive control
(a feature built from the real knockdowns with a planted correlation, through the same code): at 0.7 the mean rho is 0.60 and p 0.001; at 0.3 rho 0.38 and p 0.056; at 0.5
one random realisation gave rho 0.27 and p 0.19; at 0 rho 0.13 and p 0.53. The sign test on 13 pairs needs 11 agreeing pairs; if the guide with the higher score is deeper in
60%, 70%, 80% and 90% of pairs, it succeeds with probability 0.06, 0.20, 0.50 and 0.87 — optimistic, because the pairs are not independent (5 share a guide; at most 10 are independent).
**In short: a within-gene correlation of 0.7 is found almost always (0.98), 0.5 in about two thirds of such experiments (0.68; about half at the Holm threshold) and 0.3 in about a quarter (0.27).
The data can exclude a large effect, not a moderate or a small one.**


<!-- s9_read -->
None of the primary tests is significant: offset — mean rho −0.13 (the same sign in 7 genes of 9, p 0.53), the RS3seq score — −0.16 (p 0.46), RS3seq in same-place
pairs — 9 agreeing pairs of 13 (p 0.27, optimistic because the pairs are not independent; Spearman of the differences 0.12); after Holm correction p is 0.92, 0.92 and 0.80.
Among the secondary features the smallest q is 0.21, for the DHS flag, and that is a floor rather than a finding: the flag varies in only three genes of set A (COTL1, IFT25, RPL29), its mean rho of 0.81 is the largest that three genes can give
(each gene at its best ordering; p 0.021 equals the smallest attainable value, 0.021), and with ten tests in the family the Benjamini–Hochberg q of the best possible result cannot fall below 0.21.
The flag is also not independent of position: in COTL1 the flag-1 guide is the one 220 bp from the design TSS, in IFT25 and RPL29 the flag-1 guides are the ones closest to it. The other q are at least 0.66.
DNase, H3K4me3 and H3K27ac (recall: a re-encoded offset) are not significant. In the detection ≥ 10% set and over all 16 genes the picture is the same (offset −0.09 and −0.19; RS3seq −0.08 and 0.01).
The guide's cell count (diagnostic, outside corrections) −0.22 (p 0.28); design-window coverage (after the COTL1 look) −0.17. The promoter-cCRE overlap varies in only two genes and by construction cannot give p below 0.042.
**This is "no evidence", not "chromatin does not matter":** with these nine genes a within-gene correlation of 0.7 would be found almost always, 0.5 in about two thirds of such experiments and 0.3 in about a quarter (power above),
so a large effect of position or chromatin is not visible, while moderate and small ones are not excluded.


<!-- s9b_read -->
The single integrated test — leave-one-gene-out ridge, ten features, 8.0 effective degrees of freedom on nine genes: out-of-sample R² 0.064 against a median of −0.598 and a 95th percentile of 0.050
with shuffled labels (p 0.046). "Out-of-sample" holds for the coefficients only: features and knockdown are centred within genes using all four guides of each gene, and the features are scaled with the SD over the guides of the set;
the shuffled-label reference goes through the same steps, so the p value is valid. This is at the edge of the threshold, the effect is about 6% of the within-gene variance; in the detection ≥ 10% set and over all 16 genes R² is negative (−0.51 and −0.55).
The coefficients (H3K27ac −0.88, DHS 0.41, DNase −0.39, picking round 0.36, offset 0.33) cannot be read one by one: the re-encoded chromatin features share weight. We read the
result as weak and unstable, not as a confirmation.


<!-- s10 -->
## 10. Between genes: do the guides sit near the K562 TSS?

Features within a gene cannot see causes shared by all four guides. One is **the design missing the real K562 TSS**.
For each guide we compute the share of the K562 TSS signal (when strong) for which its break lies in the design window [TSS−50, TSS+300], and
average over the four guides. If CRISPRi silenced only starts inside such a window, knockdown could not be deeper than log2(1 − coverage): we check
whether the guides exceed this bound by more than 2 SE. This is a description, without a test; for genes with a weak signal coverage is not computed.

<!-- s10_read -->
For the 9 genes with a resolved TSS and a detectable target the Spearman correlation of coverage with mean knockdown is −0.05: no relation; most genes have coverage near 1 and do not differ on this axis. The only gene with low
coverage is **GNG5** (0.07; the K562 TSS at +377 bp, all four guides 290–330 bp upstream of it): its guides are indeed the weakest in the panel (mean −0.94). But the window bound
predicts no deeper than −0.11 log2 for it, and the observed range is −0.58 to −1.43: all four guides are deeper than the bound. So either repression reaches far beyond the design window,
or the 5′ peak in bulk libraries is not the promoter whose polyA RNA is read in Perturb-seq. The same excess holds for 3 guides of TMSB10 (coverage 0.76) and 2 guides of IFT25 (0.53–0.72), but IFT25 is softer:
its TSS is ambiguous (RAMPAGE 0, CAGE +125), so its coverage depends on which assay is believed. The design window is not a hard boundary. Conclusion: the TSS mismatch of GNG5 is consistent with weak knockdown, but quantitatively it is not enough; the weak GNG5 knockdown was known before
its TSS was looked at.


<!-- s11 -->
## 11. Genes one by one

For every gene: a **locus map**, a **table of the four guides** (with `se_guide`, and below it the six pairs), the **pairs at the same place**, **feature contrasts within the gene**, a **checklist**, **correlations of the features with depth within the gene** and a discussion.

*Map.* The x axis is the offset from the design TSS in the direction of the gene (right = downstream; the axis is flipped for genes
on the minus strand). Grey bands are the design window [−50, +300] and the preferred zone [25, 75], the dashed line is the design TSS,
the green dotted line is the K562 TSS signal peak, if resolved. Panels from the top: signal of RNA 5′ ends (RAMPAGE + CAGE), DNase,
H3K4me3, H3K27ac (units differ, compare only within a track) and the bottom panel: the strip of K562 cCREs (red — Promoter,
orange — Proximal enhancer, yellow — Distal enhancer, pink — CA-H3K4me3, blue — CA-CTCF, greys — others), arrows for GENCODE v32
transcript starts (blue — the gene itself, grey — neighbours) and the four guides: colour is knockdown depth, the black tip with a white edge is the
PAM. To the right of each: knockdown with its 95% interval and the offset.

*Tables.* `k562_offset` is the offset from the K562 TSS (only if resolved), `coverage` is the share of the K562 TSS signal for which the guide's break lies in the design window
(only for a strong signal), `zone_distance` is the distance to the preferred zone, `promoter_bp` is the number of footprint bases inside a K562 promoter cCRE, `signal` and
`private_decreases` come from notebook 01.5; `*_fold` is max/min of a feature over the four guides; `dnase_peak` and `dnase_peak_offset` are the maximum of the DNase signal within the map and where it lies, and
`guide_share_of_dnase_peak_*` is the DNase of the lowest and of the highest guide as a share of it. Checklist: `pairs_separated` — how many of the six pairs are separated at 2 SE, `outlier_*` —
where the deviating guide stands among the four for the feature, `*_separation` — the gap to the nearest sibling in units of the range of the other three (0 — inside their range) and `*_gap` — the same gap in feature units.
The last row is the Spearman correlation of the feature with depth within the gene; with four guides |ρ| = 1 has probability 1/12 under a permutation and |ρ| ≥ 0.8 has probability 1/3, so neither is evidence in one gene.

*Comparing guides.* The intervals `kd_low`–`kd_high` include the uncertainty of the shared control. In a difference between two guides of one gene the control cancels, so "deeper", "weaker" and "separated" are decided on the guide-only spread:
a pair is separated when |difference| exceeds 2·√(se_a² + se_b²) with `se_guide`, printed in the guide table; the six pairs of the gene are printed below it (a positive `d_depth` means guide_a is deeper; in the same-place table guide_a is the guide with the higher RS3seq score,
in the all-pairs table the guides are in numerical order). 8 pairs in 6 genes are separated in this sense although their printed intervals overlap; the text gives the z for them.

*Separation and contrast.* A feature "separates" the deviating guide only if the guide is the extreme of the four for that feature and the separation ratio is at least 1; a ratio between 0 and 1 puts the guide at the end of the order without separating it.
The ratio is scale-free, so it is read together with the gap and the fold. A contrast is called small when the fold is below the panel median (1.52 for DNase, 1.19 for H3K4me3, 1.28 for H3K27ac).
"Order the four guides identically" means |ρ| = 1 between two features within the gene (the direction may differ); such features count as one observation.

*Rules of the text.* Every gene follows one order: measurement; same place; position and chromatin; sequence; K562 TSS; flags of 01.5; what could decide. A feature is called
"consistent" only if it separates the deviating guide from all three siblings in the same direction; otherwise "does not separate". "Deeper" and "weaker" only for separated pairs, otherwise "not separated".
Numbers come before ranks: the size of a contrast, not only the order. The words "because", "due to", "explains" and "drives" are not used; mechanisms are not asserted.


<!-- p_COTL1 -->
* **Measurement.** Target detection in controls 0.40. Knockdown g1 −0.43 [−0.61, −0.28], g2 −3.18 [−3.73, −2.75], g3 −2.70 [−3.04, −2.42], g4 −3.65 [−4.10, −3.30];
  4 pairs of 6 separated; g1 weaker than the other three, g4 deeper than g3. Verdict: several guides differ.
* **Same place.** No pair with breaks at most 3 bp apart: offsets 17, 91, 69 and 220 (range 203 bp).
* **Position and chromatin.** g1 (offset 17) is the only guide entirely inside a K562 promoter cCRE (23 bp) and has the highest DNase of the four: 3.94 against 1.23–1.79 (3.21-fold), H3K4me3 28.75 against 44.62–79.98,
  H3K27ac 2.46 against 3.84–8.69. The DNase maximum of the map (16.43) lies at −142 bp, upstream of the design window; the guides carry 7–24% of it, so all four sit on the downstream slope of the promoter's peak (g1 highest, at 24%).
  Position, DNase, H3K4me3 and H3K27ac order the four guides identically and in the order of depth (|ρ| = 1.0 with depth): one observation — the further downstream (up to 220) and the lower the DNase, the deeper the knockdown. The order rests on g1: among g2, g3 and g4 only g3–g4 is separated.
  DNase separates g1 from all three siblings (gap 2.14, 3.8 sibling ranges), which is consistent with its weak knockdown; the offset (ratio 0.34), H3K4me3 (0.45) and H3K27ac (0.29) put g1 at the end of the order without separating it.
  But "the guide inside the promoter cCRE is the weakest" is one guide of four in one gene, probability 1/4 under any null, and over the nine genes of set A the within-gene correlation of the offset with depth is positive only in COTL1 and PDHA1 (1.0 in both; the other seven are negative, mean −0.13):
  for one gene it is an anecdote, not a pattern.
* **Sequence.** g1 has the highest RS3seq score (0.61) and the weakest knockdown; g2 has the lowest (0.03) and a deep knockdown: the order does not match (ρ −0.4). GC 0.60–0.85.
* **K562 TSS.** Weak signal (total 13.0): RAMPAGE +206, CAGE +1, the peak position is not interpretable. On the map weak signal peaks lie downstream of the design TSS, where H3K4me3 and H3K27ac also rise.
  A promoter cCRE overlaps g1 (23 bp) and g3 (9 bp), not g2 and g4.
* **Flags of 01.5.** g2 has 14 private decreases of other genes (off-target, notebook 01.5); they do not concern the COTL1 knockdown itself.
* **What could decide.** 5′-end data deeper than ENCODE RAMPAGE/CAGE for this culture, and guides on both sides of the start found; repeating g1 at another position would separate position from properties of the guide itself.


<!-- p_CTBP1 -->
* **Measurement.** Detection 0.20. Knockdown g1 −2.73 [−3.39, −2.25], g2 −3.09 [−3.76, −2.55], g3 −2.95 [−3.67, −2.44], g4 −2.96 [−4.01, −2.28]; no pair of 6 separated, Q p 0.85.
  Verdict: not resolvable (the intervals overlap, range 0.36 log2).
* **Same place.** Pair g2–g1 (breaks 3 bp apart): difference 0.36, z 0.88 — not separated.
* **Position and chromatin.** Offsets 26–53. g3 (offset 26, DHS 1) has the highest DNase, 4.22 against 2.34–2.89 (DNase fold 1.81), but its knockdown (−2.95) lies within the range of its siblings'.
  H3K4me3 and H3K27ac are nearly constant (fold 1.17 and 1.28). A promoter cCRE covers all four entirely. Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation.
  The DNase maximum of the map (6.31) lies at −50 bp, the upstream edge of the design window; the guides carry 37–67% of it.
* **Sequence.** RS3seq 0.27–0.61: the order by score would match the order of depth (ρ 0.8), but depth is not resolved, so this says nothing.
* **K562 TSS.** Weak signal (9.5): RAMPAGE +424, CAGE +4, the peak is not interpretable.
* **Flags of 01.5.** g4 has 14 private decreases of other genes and the fewest cells (382); spacers g1–g2 share 17 nt, g2–g4 12 nt.
* **What could decide.** More cells with a detectable target or a measurement at the protein level. A remark for notebooks 08–09: the knockdown of g4 (−2.96) lies among its siblings (−2.73…−3.09), so its special
  response is not consistent with an explanation by target knockdown depth; but the intervals are too wide to exclude a difference of about 1 log2, so this is a limit of the data, not a negative result.


<!-- p_EPB41L2 -->
* **Measurement.** Detection 0.22. Knockdown g1 −3.84 [−4.93, −3.11], g2 −3.17 [−3.73, −2.74], g3 −2.81 [−3.40, −2.30], g4 −3.07 [−3.49, −2.70]; no pair of 6 separated, Q p 0.29.
  Verdict: not resolvable (g1 has the deepest centre but the widest interval).
* **Same place.** Pair g4–g2 (breaks 1 bp apart): difference −0.11, z −0.34 — not separated.
* **Position and chromatin.** All four guides are in the preferred zone (offsets 37–56), with DHS 1 and picking round 1, and entirely inside a promoter cCRE. DNase 2.63–3.33 (fold 1.27), H3K4me3 fold 1.11,
  H3K27ac fold 1.28: the contrast between guides is small. g3 has the highest DNase (3.33) and the weakest knockdown (−2.81), but the intervals are not separated.
  Position, H3K4me3 and H3K27ac order the four guides identically: one observation; DNase does not (ρ with the offset −0.63). The DNase maximum of the map (3.79) lies at −55 bp, just upstream of the design window; the guides carry 70–88% of it.
* **Sequence.** RS3seq scores are low for all (0.05–0.26); GC 0.70–0.80.
* **K562 TSS.** Resolved (total 181.5): peak 0 (RAMPAGE +38, CAGE 0); coverage at least 0.99 for all four guides.
* **Flags of 01.5.** Spacers g1–g2, g1–g4 and g2–g4 share 17, 16 and 19 nt: nearly one place.
* **What could decide.** More cells or a protein-level measurement; guides with clearly different positions.


<!-- p_ETHE1 -->
* **Measurement.** Target detection in controls is only 0.06. Knockdown g1 −3.25 [−4.70, −2.40], g2 −3.10 [−4.48, −2.27], g3 −4.34 [−6.34, −3.34], g4 −3.48 [−4.89, −2.68]; no pair of 6 separated; g3 is at the floor.
  Verdict: not resolvable.
* **Same place.** Pair g4–g1 (breaks 1 bp apart): difference 0.22, z 0.28 — not separated.
* **Position and chromatin.** Offsets 39–71, all four entirely inside a promoter cCRE. DNase 0.93–1.75 (fold 1.88), H3K4me3 96.19–113.10 (fold 1.18), H3K27ac practically constant: the differences do not separate the guides by knockdown.
  Position, DNase and H3K4me3 order the four guides identically: one observation; H3K27ac does not (ρ with the offset 0.4). The DNase maximum of the map (3.98) lies at −79 bp; the guides carry 23–44% of it.
* **Sequence.** RS3seq 0.29–0.85, GC 0.60–0.80; with unresolved knockdown a comparison is meaningless.
* **K562 TSS.** Weak signal (13.3): RAMPAGE −40 and CAGE −15 agree with each other, but the strength is below the threshold.
* **Flags of 01.5.** Spacers g1 and g4 share 19 nt.
* **What could decide.** The target must be detected in more than 6% of cells; otherwise the intervals are wider than 2 log2 and depths cannot be compared.


<!-- p_GNG5 -->
* **Measurement.** Detection 0.82 (the target is well measured). All four guides are weak: g1 −1.43 [−1.54, −1.33], g2 −0.77 [−0.86, −0.68], g3 −0.58 [−0.66, −0.50], g4 −0.97 [−1.08, −0.87]; all 6 pairs separated; g1 is deeper than the others.
  Verdict: several guides differ, but at the level of weak knockdown for all.
* **Same place.** No pair with breaks at most 3 bp apart: offsets 47–87.
* **Position and chromatin.** Offsets 47–87, DNase 2.40–4.30 (fold 1.79), H3K4me3 36.98–47.00 (fold 1.27): a weak order with depth (ρ with offset −0.4, with DNase 0.4). Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation.
  The only feature that separates g1 from all three siblings is GC (0.85 against 0.55–0.60), with no expected sign. The DNase maximum of the map (14.03) lies at +301 bp, on the second promoter cCRE and near the K562 TSS peak; the guides carry 17–31% of it.
* **Sequence.** RS3seq 0.13–0.65; the order does not match depth (ρ −0.4).
* **K562 TSS.** The main finding for this gene: resolved and not equal to the design TSS. Peak at +377 (RAMPAGE +411, CAGE +377), total signal 676.0. All four guides lie 290–330 bp upstream of the peak (k562_offset −326, −330, −290, −311),
  design-window coverage 0.07 for all. On the map the four guides sit in a DNase trough between two accessible peaks, and the K562 TSS peak lies on the shoulder of the second peak, inside the second promoter cCRE. Among the GENCODE v32 starts of this gene (0, +16 and +2748) none is near the peak.
  For this coverage the window bound is −0.11 log2, the observed range is −0.58 to −1.43: all four guides are deeper than the bound. Either repression reaches far beyond the window, or the dominant 5′ peak is not the promoter of the polyA RNA that is read;
  quantitatively the TSS mismatch does not account for the weak knockdown. The weak GNG5 knockdown was known before its TSS was looked at.
* **Flags of 01.5.** The neighbour RPF1 (27.3 kb) is repressed by all four guides (z −7.8, −4.3, −4.5, −3.6). GNG5 and SPATA1 start toward each other, and all four guides lie between their starts; the target sites of all four guides also fall inside the SPATA1 promoter of the 01.5 scan (0 mismatches),
  but that table has no repression value for SPATA1, so its response cannot be checked.
* **What could decide.** Guides placed around the K562 TSS peak and 5′-end data from the same culture; only they would separate "the real TSS is elsewhere" from "broad repression".


<!-- p_IFT25 -->
* **Measurement.** Detection 0.62. Knockdown g1 −4.03 [−4.48, −3.63], g2 −1.09 [−1.45, −0.78], g3 −3.76 [−4.17, −3.40], g4 −2.04 [−2.44, −1.72]; 5 pairs of 6 separated (g1 and g3 are not); g2 is the weakest, and it has 218 cells (cell fold 5.81).
  Verdict: several guides differ.
* **Same place.** Pair g3–g1 (breaks 3 bp apart): difference −0.27, z −0.94 — not separated. Within the gene there are two "places": offsets 28 and 31 (deep) and 56 and 61 (weaker).
* **Position and chromatin.** Relative to the design TSS the guides closer to it are deeper: ρ with offset −0.8 (g3 at 28 and g1 at 31 deep, g4 at 56 and g2 at 61 weaker). DNase 8.62 and 8.63 for the deep ones against 6.26 and 6.43 for the weak ones (fold 1.38), H3K4me3 69.91 and 68.29 against 85.82 and 83.27;
  the DHS flag is 1 for g1 and g3 and 0 for g2 and g4. Position, DNase, H3K4me3 and H3K27ac order the four guides identically, and the DHS flag splits them into the same two pairs: one observation. The two pairs differ in all of these together, but g2 and g4, separated in knockdown by 0.94 log2 (z −3.8),
  are nearly indistinguishable on these features (offsets 61 and 56, DNase 6.26 and 6.43): the features do not separate g2 from g4. The direction depends on the TSS: this TSS is ambiguous, and relative to the CAGE peak (+125) and the GENCODE starts (+89, +97 and +127) all four guides lie upstream and the order reverses, the two deeper guides being the more distant ones.
  The DNase maximum of the map (12.78) lies at −81 bp; the guides carry 49–68% of it. No guide is inside a K562 promoter cCRE: all four lie in the gap between two promoter cCREs.
* **Sequence.** g2 has the highest RS3seq score (0.85) and the weakest knockdown; ρ with the score −0.4.
* **K562 TSS.** Ambiguous: RAMPAGE 0, CAGE +125 (total 249.7); the design TSS is not a GENCODE v32 start, the nearest start is 89 bp away. The window bound (coverage 0.53–0.72) is −1.09 to −1.82 log2 and two guides, g1 and g3, are deeper than it (−4.03 and −3.76), but with an ambiguous TSS this excess is softer than for TMSB10.
* **Flags of 01.5.** Shared promoter with LRRC42 (0.8 kb): its repression z −25.7 (g1), −1.9 (g2), −31.0 (g3), −11.1 (g4) ranks the guides almost as the target knockdown does (g1 and g3 exchanged); g2 is the weakest for both the target and the neighbour. g2 has 9 private decreases of other genes. Spacers g1–g3 share 17 nt, g2–g4 15 nt.
* **What could decide.** Guides with other spacers at the positions of g2 and g4 and with the same spacers at different positions; the cell count of g2 (218) limits the estimates.


<!-- p_MGAT4B -->
* **Measurement.** Target detection in controls 0.07. Knockdown g1 −3.37 [−4.97, −2.50], g2 −1.90 [−2.70, −1.30], g3 −3.22 [−5.95, −2.09], g4 −3.01 [−4.32, −2.21]; 1 pair of 6 separated, Q p 0.11.
  Verdict: not resolvable.
* **Same place.** No pair with breaks at most 3 bp apart (offsets 37–64).
* **Position and chromatin.** All four guides are antisense. A promoter cCRE overlaps g1 and g3 entirely (23 bp), g2 by 21 and g4 by 11. H3K4me3 48.74–50.35 (fold 1.03) and H3K27ac are nearly constant: the contrast between guides is small; DNase 1.62–2.10 (fold 1.29).
  Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation. The DNase maximum of the map (3.90) lies at −94 bp; the guides carry 42–54% of it.
* **Sequence.** RS3seq 0.35–0.96 (g3 is the highest, but its interval is wider than 3 log2); GC 0.5–0.6.
* **K562 TSS.** Weak signal (14.6): RAMPAGE −641, CAGE 0.
* **Flags of 01.5.** The neighbour SQSTM1 (18.8 kb) is repressed by all four guides (z −5.8…−6.4). g4 has 8 private decreases of other genes, g1 has 5; spacers g1–g2 share 14 nt.
* **What could decide.** Far more cells with a detected target.


<!-- p_MPG -->
* **Measurement.** Detection 0.33. Knockdown g1 −4.55 [−5.42, −3.93] (at the floor), g2 −3.05 [−3.63, −2.59], g3 −1.81 [−2.06, −1.59], g4 −4.20 [−4.85, −3.70]; 5 pairs of 6 separated; g3 is weaker than the other three and separated from each.
  Verdict: several guides differ.
* **Same place.** No same-strand pair with breaks at most 3 bp apart, but g3 (offset 62, antisense) and g4 (offset 65, sense) cut 3 bp apart on different strands, and their knockdown, −1.81 and −4.20, differs (z 7.5).
* **Position and chromatin.** g1 is the only guide at the TSS itself (offset 2; the K562 TSS peak is at −1, so it is 3 bp downstream of it). Its knockdown, −4.55, is at the floor and is not separated from that of g4 (−4.20); both are deeper than g2 and g3.
  DNase 4.42 against 2.08–2.56 (fold 2.13), H3K4me3 63.14 against 82.96–90.32. g3, the weakest, has the lowest DNase (2.08) but differs from g4 (2.42) and g2 (2.56) by tenths, while g4 is deep: the feature does not separate g3 from its siblings (ratio 0.17).
  The order by DNase matches the order of depth (ρ 0.8), the order by offset does not (−0.4); |ρ| ≥ 0.8 has probability 1/3 with four guides, so this is weak. Position, H3K4me3 and H3K27ac order the four guides identically: one observation; DNase almost does (ρ with the offset −0.8).
  The DNase maximum of the map (5.36) lies at −65 bp; the guides carry 39–82% of it.
* **Sequence.** The RS3seq score orders the guides almost as depth does (ρ 0.8, probability 1/3 for |ρ| ≥ 0.8 with four guides: g1 0.67, g4 0.51, g3 0.12, g2 0.03); the violation is the pair g2–g3, which differ in knockdown and have the reverse order of scores. GC is highest in g3 (0.80 against 0.65–0.70), its order with depth ρ −0.95 (one gene, no correction).
* **K562 TSS.** Resolved (peak −1; RAMPAGE +33, CAGE −1, total 37.3); design-window coverage 0.97–0.99.
* **Flags of 01.5.** g1 has 4 private decreases of other genes, g3 has 3; spacers g2–g4 share 18 nt.
* **What could decide.** Guides at the same position on different strands (the pair g3–g4) and variants of the g3 spacer at the same place.


<!-- p_NDUFV2 -->
* **Measurement.** Detection 0.75; few cells per guide (262–409). Knockdown g1 −3.56 [−4.19, −3.08], g2 −2.12 [−2.61, −1.72], g3 −2.73 [−3.23, −2.33], g4 −2.28 [−2.70, −1.94]; 3 pairs of 6 separated.
  Verdict: context constant, knockdown not (all four breaks within 16 bp).
* **Same place.** Pair g2–g1 (breaks 3 bp apart): difference −1.44 (z −4.0): the guide with the higher score (g2) is weaker; pair g1–g3 (1 bp): +0.83 (z 2.3; the printed intervals overlap). Within one place knockdown ranges from −2.12 to −3.56.
  The difference is above 2 SE, so the verdict "one guide deviates" would be wrong here.
* **Position and chromatin.** Offsets 32–48; for the trio g1–g3 (44, 45, 48) DNase 6.90–7.34 and H3K4me3 37.15–38.21 are practically identical, g4 (offset 32) with DNase 9.50 is not deeper. Position and chromatin features do not distinguish the guides by knockdown.
  The DHS flag is 0 for all four despite high K562 DNase (6.90–9.50). Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation. The DNase maximum of the map (16.75) lies at −119 bp; the guides carry 41–57% of it.
* **Sequence.** g2 has the highest RS3seq score (1.13) and a weak knockdown; g1 has a score of 0.14 and is deeper than g2 (difference 1.44, z 4.0); g3 (0.07) is deeper than g2 by 0.62 but not separated from it (z 1.9). The order of the scores is opposite to the order of depth (ρ −0.8), yet only the differences that involve g1 are resolved. GC 0.60–0.65.
* **K562 TSS.** Resolved (peak +18, RAMPAGE +9, CAGE +18; total 614.5); coverage 1.0.
* **Flags of 01.5.** Spacers g1–g2, g1–g3 and g2–g3 share 17, 19 and 16 nt — the trio is practically at one place.
* **What could decide.** Replicate guides at one place with different spacers and a measurement of sgRNA level; more cells per guide.


<!-- p_PDHA1 -->
* **Measurement.** Detection 0.50. Knockdown g1 −3.60 [−4.47, −3.02], g2 −3.44 [−4.00, −3.01], g3 −2.64 [−3.03, −2.32], g4 −2.10 [−2.41, −1.85]; 5 pairs of 6 separated.
  Verdict: context constant, knockdown not (all four breaks within 16 bp).
* **Same place.** Two places of two guides each: {g1, g2} (offsets 59 and 58) and {g3, g4} (44 and 43). Pair g1–g2: difference 0.16, z 0.35 — not separated; pair g3–g4: 0.54, z 2.36 — g3 is deeper than g4 (the printed intervals overlap).
  The places differ: g1 and g2 (−3.60 and −3.44) against g3 and g4 (−2.64 and −2.10); g1–g3 and g2–g3 are separated (z 2.32 and 2.59) although the printed intervals overlap.
* **Position and chromatin.** The deeper place lies further from the TSS: K562 offsets 25 and 24 against 10 and 9. DNase is lower at the deep place (2.65 and 2.74 against 4.16 and 4.18, fold 1.58), H3K4me3 73.73 and 73.23 against 65.94 and 65.41. Position, DNase, H3K4me3 and H3K27ac rank
  the four guides identically (|ρ| = 1.0 with depth), one observation; the direction (deeper at a larger offset and lower DNase) is the same as in COTL1 and opposite to IFT25 and RPL29. The DNase maximum of the map (9.42) lies at −87 bp; the guides carry 28–44% of it.
* **Sequence.** The RS3seq score is higher at the weaker place (g3 0.68, g4 0.63 against 0.47 and 0.41; ρ −0.6); GC 0.60–0.70.
* **K562 TSS.** Resolved (peak +34; RAMPAGE +15, CAGE +34; total 387.1); coverage 1.0 for all.
* **Flags of 01.5.** g3 and g4 have 21 private decreases of other genes each (g1 has 8, g2 has 2); the pairs g1–g2 and g3–g4 are nearly identical spacers (19 nt). The heme contrast of notebooks 03–04 is between g3 and g4, the guides of the weaker place; the deeper g1 and g2 show no such response
  (remark 2 of the 2026-09-22 review): a monotone dose model does not fit.
* **What could decide.** A titration at one place (shifted spacers) and a protein-level measurement of knockdown.


<!-- p_RPL29 -->
* **Measurement.** Detection 0.76. Knockdown g1 −4.62 [−5.25, −4.13] (at the floor), g2 −3.61 [−4.00, −3.27], g3 −3.56 [−4.03, −3.19], g4 −2.79 [−3.16, −2.50]; 5 pairs of 6 separated; g4 is weaker than the other three, and g1 is deeper than the others.
  Verdict: several guides differ (the other three are not homogeneous: p 0.005).
* **Same place.** No pair with breaks at most 3 bp apart: offsets 33, 44, 73 and 52.
* **Position and chromatin.** Offsets 33–73; DNase 1.67–3.10 (fold 1.86), H3K4me3 105.15–129.38 (fold 1.23); ρ with offset −0.8, with DNase 0.74. The deviating g4 (offset 52, DNase 2.65) lies within the range of its siblings for both offset and DNase (zero gap):
  the features do not separate it. g3 with the highest offset (73) and a knockdown of −3.56, level with g2, breaks the order. Position, H3K4me3 and H3K27ac order the four guides identically: one observation; DNase almost does (ρ with the offset −0.95).
  The DNase maximum of the map (6.63) lies at −105 bp; the guides carry 25–47% of it.
* **Sequence.** g1 has the lowest RS3seq score (0.00) and the deepest knockdown (at the floor, but separated from the other three); the scores of g2, g3 and g4 (0.33, 0.11, 0.10) do not match depth; ρ −0.2.
* **K562 TSS.** Resolved (0; RAMPAGE 0, CAGE 0; total 273.2); coverage 0.99.
* **Flags of 01.5.** The neighbour ACY1 (11.4 kb) is repressed by four guides (z −5.2, −7.8, −7.0, −2.7): weakest for g4, as is the target. Spacers g1–g2, g1–g4 and g2–g4 share 17, 15 and 12 nt. RPL29 has a common shift in cell depth (notebook 01.5), so its guide differences should be linked to target knockdown with care.
* **What could decide.** A guide at the g1 place with another spacer and a measurement of sgRNA; separately, accounting for sequencing depth.


<!-- p_SH3KBP1 -->
* **Measurement.** Target detection in controls 0.02. Knockdown g1 −1.93 [−3.64, −0.97], g2 −3.41 [−6.20, −2.22], g3 −1.59 [−3.16, −0.62], g4 −2.24 [−3.50, −1.40]; no pair of 6 separated.
  Verdict: not resolvable.
* **Same place.** Pair g4–g1 (breaks 1 bp apart): difference 0.30, z 0.36 — not separated.
* **Position and chromatin.** In K562 there is no active promoter at the annotated TSS: DNase 0.24–0.25 for all four (fold 1.05), H3K27ac 0.00, cCRE of class Low-DNase for three guides, a promoter cCRE for g2. The range of offsets is 65 bp.
  Position and H3K4me3 order the four guides identically: one observation; DNase does not (ρ with the offset 0.4) and H3K27ac is constant. The DNase maximum of the map (1.45) lies at −140 bp; the guides carry 16–17% of it.
* **Sequence.** RS3seq 0.19–0.66; a comparison is meaningless with unresolved knockdown.
* **K562 TSS.** No signal (0.0 within ±1 kb of the design TSS). Without 5′-end signal at the annotated TSS, the promoter that is active in K562, if it is another one, is not located by these data.
* **Flags of 01.5.** g3 (SH3KBP1_4 in the paper) was called promiscuous by the authors: it has 36 private decreases of other genes; spacers g1 and g4 share 19 nt.
* **What could decide.** Find the active SH3KBP1 promoter in K562 and place guides at it; with the target detected in 2% of control cells the depth cannot be estimated.


<!-- p_SPAG7 -->
* **Measurement.** Detection 0.18. Knockdown g1 −2.74 [−3.39, −2.24], g2 −5.48 [−8.00, −4.32] (at the floor), g3 −3.02 [−3.72, −2.48], g4 −4.18 [−5.31, −3.45]; 4 pairs of 6 separated; Q p 0.004 — just above the Bonferroni threshold.
  Verdict: suggestive.
* **Same place.** No pair with breaks at most 3 bp apart (offsets 27, 38, 42 and 69).
* **Position and chromatin.** The offset with depth ρ 0.2; DNase falls with offset (5.33, 4.57, 4.23, 3.07), but the order of depth differs (ρ −0.2). The contrasts are moderate (DNase fold 1.74, H3K4me3 1.18). Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation.
  The DNase maximum of the map (11.01) lies at +377 bp, downstream of the design window; the guides carry 28–48% of it.
* **Sequence.** The RS3seq score orders the four guides in the reverse of depth (ρ −1.0): g1 has the highest score (0.81) and the weakest point estimate (not separated from g3), g2 the lowest (0.11) and the deepest (at the floor, not separated from g4), so the reversed order rests on partly unresolved ranks; all four separated pairs (g1–g2, g1–g4, g2–g3, g3–g4) have the higher-scoring guide weaker, but they share guides and are not independent.
  One gene; a fully ordered ranking in either direction has probability 1/12 under a permutation; there is no expected direction.
* **K562 TSS.** Resolved (peak +4; RAMPAGE +4, CAGE +4; total 71.4); coverage 0.97–0.98.
* **Flags of 01.5.** The neighbour PFN1 (18.8 kb) is repressed by all four guides (z from −11.3 to −14.0); spacers g2 and g4 share 16 nt.
* **What could decide.** More cells with a detected target to narrow the intervals (for g2 it is −8.00 to −4.32).


<!-- p_STK24 -->
* **Measurement.** Detection 0.19. Knockdown g1 −4.28 [−5.31, −3.59], g2 −3.45 [−5.17, −2.50], g3 −3.96 [−4.61, −3.45], g4 −3.96 [−5.14, −3.16]; no pair of 6 separated, Q p 0.78.
  Verdict: not resolvable.
* **Same place.** No pair with breaks at most 3 bp apart: offsets 42, 70, 58 and 3.
* **Position and chromatin.** g4 stands 3 bp from the design TSS, g3 58; the knockdown is the same (−3.96). The promoter in K562 is weak: DNase 0.79–1.16, H3K4me3 11.24–18.02, H3K27ac 0.74–1.41. In fold terms the contrast between guides is not small (DNase 1.47, H3K4me3 1.60, H3K27ac 1.92, against panel medians of 1.52, 1.19 and 1.28),
  but at these low levels the differences are small in absolute units. Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation. The DNase maximum of the map (1.65) lies at −133 bp; the guides carry 48–70% of it.
* **Sequence.** RS3seq 0.18–0.78; with unresolved knockdown a comparison is meaningless.
* **K562 TSS.** Weak signal (4.5): RAMPAGE +290 and CAGE +335 agree with each other, but the total signal is small.
* **Flags of 01.5.** g2 (STK24_3 in the paper) was called promiscuous by the authors: it has 27 private decreases of other genes and the fewest cells (258, cell fold 6.49); spacers g1 and g3 share 18 nt.
* **What could decide.** More cells per guide and a separate check of g2.


<!-- p_TMED4 -->
* **Measurement.** Detection 0.25. Knockdown g1 −2.49 [−2.91, −2.12], g2 −2.99 [−3.50, −2.55], g3 −3.69 [−4.22, −3.27], g4 −3.55 [−4.29, −2.98]; 3 pairs of 6 separated; Q p 0.0005.
  Verdict: context constant, knockdown not (all four breaks within 17 bp).
* **Same place.** Three guides with spacers shifted by 1–2 bp (offsets 35, 34 and 33): g2–g1 difference 0.51 (z 1.63, not separated), g3–g1 1.21 (z 3.91), g3–g2 0.70 (z 2.10; the printed intervals overlap). Knockdown from −2.49 to −3.69 for three guides at one place.
  The three depths follow the 1-bp order of the cuts and the order of the RS3seq score equally well; with three guides such an order has probability 1/3 under a permutation, and 1–2 bp is far below the resolution of any feature here.
* **Position and chromatin.** For the trio DNase 10.03–10.41 and H3K4me3 52.50–53.49 are practically identical; g4 (offset 50) with DNase 7.56 and a knockdown of −3.55 does not differ from g3 in depth. The features do not distinguish the guides of the trio.
  Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation. The DNase maximum of the map (18.17) lies at −49 bp, at the upstream edge of the design window; the guides carry 42–57% of it.
* **Sequence.** The RS3seq score orders the four guides in the order of depth (ρ 1.0: g3 0.36, g4 0.19, g2 0.16, g1 0.13); the score range is small (0.23), and the three same-place pairs (g2–g1, g3–g1, g3–g2) agree, but they reuse the same guides and are not independent. One gene.
* **K562 TSS.** Resolved (peak +17; RAMPAGE +17, CAGE +17; total 79.1); coverage 0.98–0.99.
* **Flags of 01.5.** The neighbour DDX56 (8.4 kb) is repressed by all four guides (z −11.9, −10.7, −13.8, −7.9). Spacers g1–g2, g1–g3 and g2–g3 share 19, 18 and 19 nt; g4 has 8 private decreases of other genes.
* **What could decide.** A systematic 1-bp shift of the spacer at this place and a measurement of sgRNA; position and chromatin are constant here.


<!-- p_TMSB10 -->
* **Measurement.** Detection 0.48. Knockdown g1 −3.77 [−4.29, −3.35], g2 −3.58 [−3.97, −3.22], g3 −3.18 [−3.55, −2.86], g4 −2.03 [−2.27, −1.80]; 4 pairs of 6 separated; g4 is weaker than the other three (z 8.8), and the other three are homogeneous (p 0.083).
  Verdict: one guide deviates.
* **Same place.** Pair g2–g1 (breaks 1 bp apart): difference −0.19, z −0.63 — not separated. The deviation of g4 is not related to a same-place pair.
* **Position and chromatin.** g4 stands 57 bp from the design TSS against 29–37 for the others: position separates it from all three siblings (ratio 2.5). H3K4me3 63.31 against 53.00–55.71 (fold 1.19) and H3K27ac 10.12 against 7.55–8.22 also separate it (ratios 2.8 and 2.82);
  DNase does not differ (3.27–3.31, fold 1.01; ratio 0.21 for a gap of 0.01). Position, DNase, H3K4me3 and H3K27ac order the four guides identically: one observation; position, H3K4me3 and H3K27ac are consistent with the weaker knockdown of g4.
  Among the other three the order with offset does not hold (g3 at 29 is not deeper than g1 at 37; g1 is deeper, z 2.08). The DNase maximum of the map (3.34) lies at −16 bp; the guides carry 98–99% of it, so they sit at the top of a flat DNase profile.
* **Sequence.** g4 has the highest RS3seq score (0.87) and the weakest knockdown, the opposite of the direction the score is built for; ρ −0.4. GC 0.60–0.70.
* **K562 TSS.** Resolved (peak −1; RAMPAGE −1, CAGE −1; total 195.0); coverage 0.75–0.76 for all four. The window bound is −2.03 log2 and three guides (g1, g2 and g3) are deeper than it by more than 2 SE, g4 is at it (−2.03): as for GNG5 and IFT25, the design window is not a hard boundary of the knockdown.
* **Flags of 01.5.** Spacers g1–g2 share 19 nt, g1–g3 12 nt and g2–g3 13 nt. g4 has the most cells (2184).
* **What could decide.** A guide at the position of g4 with another spacer and at the position of g1 with the spacer of g4: they would separate position from sequence.


<!-- s12 -->
## 12. Link to the project question: dose and programme response

Target knockdown depth is the "dose" in the sense of the brief (§4.4): a difference in programme responses between guides of one gene
must first be set against a difference in depth. In notebook 01.5 we computed for every guide the length of its programme response
after noise removal (`signal`) and E, the excess of between-guide disagreement over re-measuring one guide. We look at how
knockdown relates to them: within the genes of set A (the same reference distribution) and between genes (16
points, a description).

<!-- s12_read -->
Within the nine genes of set A the depth of knockdown has no relation to the length of the response: mean rho −0.06 (p 0.77); over all 64 guides Spearman −0.02. Between genes the spread of knockdown
is not related to E (Spearman −0.09) nor to E after depth adjustment (−0.01). In these data the target knockdown depth does not reproduce the differences in programme response between guides:
this agrees with the 01.5 remark about PDHA1 (guides with deeper knockdown without a heme response). It remains a covariate but not the only explanation, and its spread within a gene
should not be taken for a spread of response. The reference of section 9 applies: with nine genes a correlation of about 0.38 or more in absolute value is needed for p < 0.05,
so a moderate relation between depth and response length is not excluded, only a large one.


<!-- s13 -->
## 13. Summary

The table is assembled from this run: the verdict, the deviating guide and its direction, the K562 TSS status, the design-window coverage.

<!-- s13_read -->
**What we learned.**

1. The guides of one gene sit within tens of bp, but the target knockdown differs within a gene by 1.5 log2 on average; in 9 genes of 16 beyond noise. Within a gene chromatin follows the offset (mean
   Spearman −0.75, 0.88 and 0.96), and the difference in magnitude is small (fold 1.52, 1.19, 1.28). In 14 of 16 genes the DNase maximum of the map lies upstream of the design TSS (median −80 bp): the guides sit on the downstream slope of the
   promoter's DNase peak, at 38–55% of its height (medians over genes for the lowest and the highest guide).
2. Guides at the same place often differ beyond noise: 5 of 13 same-place pairs differ by more than 2 SE, where about 0.6 would by noise alone. Position and chromatin cannot explain that by construction. What share of the within-gene variance it is cannot be said:
   30% by the headline ratio, 7% to 62% under other weightings, and the interval from resampling nine genes (−47% to 145%) says nothing.
3. Neither position (offset), nor the RS3seq score (within genes and in same-place pairs), nor DNase, H3K4me3, H3K27ac, GC, orientation, the picking round shows a relation to knockdown depth within the genes of set A
   (p after Holm correction 0.92, 0.92 and 0.80). The DHS flag has the smallest q, 0.21, but that is the floor for a feature that varies in three genes, and it is confounded with position there. The design would find a within-gene correlation of 0.7 almost always (0.98),
   0.5 in about two thirds of such experiments (0.68) and 0.3 in about a quarter (0.27): a large effect is not there, moderate and small ones are not excluded. The single ridge test is at the edge of the threshold (p 0.046) and negative in the other sets.
4. COTL1, where it started: the only guide entirely inside the promoter cCRE is the weakest; but the DNase maximum of that promoter lies at −142 bp, where no guide sits, and over the nine genes of set A the within-gene signs of offset are mixed (positive in COTL1 and PDHA1, negative in the other seven).
   It is one guide of four, probability 1/4 under any null.
5. Between genes: for GNG5 the real K562 TSS lies 290–330 bp downstream of the four guides (coverage 0.07), and they are weak; but the window bound predicts no deeper than −0.11 log2, and the observed depth reaches −1.43. The TSS mismatch is consistent with weak knockdown
   but does not account for it quantitatively.
6. Knockdown depth shows no relation to the length of the programme response (within genes of set A −0.06) nor to E (−0.09; −0.01 after depth adjustment); a moderate relation is not excluded.

**What this means for the project.** The difference between guides in knockdown depth is real and large, but in this set it cannot be attributed to position or chromatin around the guide; the programme response shows no detectable dependence on it on average. For notebooks 02–09
knockdown remains a covariate and a diagnostic (for CTBP1 g4 the knockdown lies among its siblings, for PDHA1 two places have different depths), not an explanation. The next checks that could decide the question are measuring guides
at one place with different spacers, deeper 5′-end data for the genes with a weak signal and a resolvable knockdown (COTL1, CTBP1, STK24; for ETHE1, MGAT4B and SH3KBP1 the target is detected in under 10% of control cells, so 5′-end data alone would not make their knockdown comparable) and a measurement of the sgRNA.


<!-- s14 -->
## 14. Saving the results

Tables, four overview figures and the maps of the 16 genes are written to a separate run folder; nothing from notebooks 01–01.5 is
overwritten.

<!-- sources -->
**Sources.**

- [Drepanos et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.04.736492v1.full) and the authors'
  [design and TSS tables](https://github.com/ldrepano/head-to-head-CRISPRko-CRISPRi-Perturbseq/tree/main/reference).
- Horlbeck M. A. et al., 2016, *eLife* 5:e19760, [doi 10.7554/eLife.19760](https://doi.org/10.7554/eLife.19760): position,
  chromatin and sequence determine CRISPRi activity; the move from Ensembl to CAGE-defined TSSs (FANTOM). Note
  [16](../../docs/reading/16_horlbeck2016_crispri_v2_design.md).
- DeWeirdt P. C. et al., 2022, *Nat. Commun.*, [doi 10.1038/s41467-022-33024-2](https://doi.org/10.1038/s41467-022-33024-2): Rule Set 3 (only the abstract was read).
- Gilbert L. A. et al., 2014, *Cell* 159:647, [doi 10.1016/j.cell.2014.09.029](https://doi.org/10.1016/j.cell.2014.09.029);
  Jost M. et al., 2020, *Nat. Biotechnol.* 38:355, [doi 10.1038/s41587-019-0387-5](https://doi.org/10.1038/s41587-019-0387-5) — dose, response and the estimate of 5% wrongly assigned guides.
- ENCODE Project Consortium et al., 2020, *Nature* 583:699, [doi 10.1038/s41586-020-2493-4](https://doi.org/10.1038/s41586-020-2493-4):
  the cCRE registry. K562 files: DNase ENCFF414OGC (ENCSR000EOT), H3K4me3 ENCFF806YEZ (ENCSR000EWA), H3K27ac ENCFF849TDM (ENCSR000AKP),
  RAMPAGE ENCSR000AER, CAGE ENCSR000CJN; the ENCODE4 cCRE table in bigBed at UCSC. Full list with md5 — `config/regulatory_k562_sources.json`.
- UCSC hg38 genome, GENCODE v32 annotation (as in notebook 01.5). [Decision 014](../../docs/decisions/014-notebook-01-6-guide-position-and-context.md),
  [consultation 001](../../docs/consultations/001-nb01-6-design.md).
