<!-- intro -->
# 16. Does a guide have a direction of its own? The frozen test C2, its admission and its result

This notebook closes the second test of Part 4 (C2). The question, set by the owner's directive of 25 October 2026:
**does a guide have a programme-level direction of its own — beyond strength along its gene's common direction — that
recurs with its spacer in independent strata?** It is asked in the Mixscale series, where 151 genes were measured in at
least two of 30 strata (six cell lines × five stimulations), three guides each.

The answer is reported in the form the protocol fixed **before** any real outcome was read:

- the test was **frozen** (protocol v4, decision 207) after nineteen design rounds on planted data and four reviews by
  two independent advisors;
- it was **admitted** on fresh planted panels for the composite strength-only null, while five scenarios of a wider
  null exceeded nominal size — which, by a rule fixed in advance, **narrows what a rejection may mean**;
- on the real data it **rejects**, so the reading is the narrow one: the panel exceeded the fitted reference calibrated
  for the strength-only scenarios, the source of the excess is **not identified**, and this is **not evidence of an own
  direction**.

The notebook also gives the K562 envelope behind claim 8 of the report the frequency meaning it lacked.

Everything here is read from certified runs; the only computation is a small noiseless demonstration in section 2.

<!-- setup_note -->
## Setup

The three runs are verified against their manifests; the real-data run must carry the protocol hash that decision 207
froze.

<!-- s1 -->
## 1. The question, and what the null contains

A guide's response in a stratum is a vector over 50 Hallmark programmes. The simplest account of three guides of one
gene is **strength**: each guide moves the gene's common direction by its own amount. An **own direction** would be a
part of a guide's response that is not along the gene's direction and that comes back with the same spacer in other
strata.

The directive (TASK §0) asks for size under a **composite strength-only null**: strength with gene directions that may
or may not recur across strata and guide ratios free to vary between strata, the construction-NT anchor shared by all
guides of a stratum, real residual noise, depth, three guides. Decision 205 widened the null to things that are not own
directions but can look like one: a **guide-common** component, **guide-exchangeable non-recurrent** departures, and
**shared axes** aligned across many genes. The admission measures both: Tier 1 (the directive's null) gates, Tier 2
(the wider null) is measured and decides how a rejection may be read.

<!-- s2 -->
## 2. The statistic, and why it is built this way

Per gene, one strength profile is pooled over its strata and projected out; then **each stratum's own fitted gene
direction is removed** (round 17: without this, a gene direction that recurs across strata made the reference wrong in
both directions); then residual directions aligned across genes are selected against a rotation null and removed (at
most six). What is left is compared between strata, guide by guide; a soft projection keeps the one alternative that a
hard projection would delete — a one-guide addition at equal strengths, `(av, av + r, av)`. The reference keeps the
fitted recurrent parts and flips the sign of everything else stratum by stratum, re-running the selection in every draw.

The table computes the statistic on three noiseless toy panels.

<!-- s2_read -->
The first row is TASK §0's criterion 1: the frozen statistic **sees** the one-guide addition at equal strengths, while
a hard projection would be blind to it (the value is zero to machine precision). The second and third rows are
strength-only panels: the frozen statistic is zero, **including** stratum-varying strength ratios along a recurrent
direction — the case that was negative without the own-direction removal. These are fixtures, not bounds.

<!-- s3 -->
## 3. Admission: size in every mandatory scenario

Admission ran on fresh seeds, 2,000 planted panels per scenario, in a world that reproduces the series' downstream
preprocessing from control-cell estimates. A scenario fails the size gate (S2) when its one-sided lower bound at level
1 − 0.05/25 exceeds 0.05, i.e. at 130 or more rejections out of 2,000.

<!-- s3_read -->
**All eleven Tier-1 scenarios pass** (rates from 0.015 to 0.055; recurrent gene directions make the test conservative).
This is the wording the protocol allows: the prescribed checks detected no excess above nominal size in these
scenarios — a finite grid, not proof of size ≤ 0.05 throughout the composite null; the largest pointwise 95 % upper
bound among them is 0.0659.

**Five Tier-2 scenarios exceed nominal size**: a guide-common offset at mild strength imbalance, the same with a
structured non-recurrent departure, a guide-common offset confined to a tenth of genes, a strong structured
non-recurrent departure, and a weak shared axis. The weak axis is a detection limit: its excess lies wholly in panels
where the selection did not find it (consultation 210). By the rule fixed in decision 207, the test is admitted, and a
rejection on the real data may not be read as an own direction.

<!-- s4 -->
## 4. Power

The power floor is the a-priori benchmark: equal strengths, a one-guide addition of 0.25 × the guide-mean noise norm,
carried by a quarter of genes; the lower 95 % bound must reach 0.50 (532 of 1,000 panels).

<!-- s4_read -->
The benchmark reaches 0.614, above the floor, and was stable when re-run with 4,999 reference draws. Power is lower
where strengths are mixed (0.392) and where gene directions recur (0.400; 0.268 with varying strengths) — the price of
removing each stratum's gene direction. A non-rejection would have been read with these numbers, never as absence.

<!-- s5 -->
## 5. The result on the real data

The deciding representation is depth-adjusted; the primary one is a sensitivity that cannot trigger a positive on its
own. The p-value comes from 4,999 reference draws; its Monte-Carlo interval measures simulation uncertainty given the
fitted reference, not the reference's misspecification.

<!-- s5_read -->
The test **rejects**: T = 0.00557, p = 0.0052 (25 of 4,999 draws at or above T), one shared axis selected (below the
cap of six). The primary representation gives p = 0.018. The reading, fixed before the result:

> *The residual-recurrence statistic exceeded — and at the frozen threshold rejected — the fitted reference calibrated
> for the strength-only scenarios. This is not a rejection of every possible strength-only model, and the source of the
> excess is not identified. Guide-common components at mild strength imbalance, alone or with a structured
> non-recurrent departure, guide-common components confined to a few genes, strong structured non-recurrent
> departures, and weak shared axes (technical or biological) below the selection's detection limit — each found above
> nominal size in admission — remain possible explanations. This is not evidence of an own direction.*

An own direction and a dose-graded rotation along a second axis remain possible too; neither is established, and the
rotation was never simulated. Excluded by design: anything along each stratum's fitted gene direction (and what its
estimation attenuates), anything along the selected shared axis, nuisance of rank above six.

<!-- s6 -->
## 6. Diagnostics — descriptive only

None of these can change the decision. The leave-out and equal-weight p-values use 199 reference draws (steps of
0.005) and are not further tests.

<!-- s6_read -->
Across 20 selection seeds the selection kept 0, 1 or 2 axes and T stayed positive. Leaving out any one of the six cell
lines kept p ≤ 0.010. Removing all six TNFA stimulation strata (122 genes remain) raised p to 0.060; removing the single
stratum MCF7_TNFA raised it to 0.115 (150 genes, two axes selected) — this locates part of the signal's support, it
does not identify a TNFA mechanism. Leaving out single genes kept p ≤ 0.05 for 147 of 151. The signed contributions of
the ten largest genes sum to about 95 % of the net T but only about 35 % of the positive contributions: the
decomposition names neither driver genes nor gene-level effects. The equal-weight statistic gives p = 0.005.

The recovery curve is **uninformative about sensitivity on this background**: with no planted addition the real panel
already rejects in 99 of 100 repetitions, and every planted level rejects in all 100. Power comes from section 4.

<!-- s7 -->
## 7. The K562 envelope, calibrated

Claim 8 of the report says PDHA1 and CTBP1 lie above the highest upper bound of the common-direction envelope in 20 of
20 splits. That rule had no frequency meaning. Here, complete outer datasets were generated from the common-direction
model fitted to each target — whole-programme residual vectors resampled per guide, control pools resampled with
indices shared by all 16 targets, guide residuals resampled independently per target given the controls, each outer
dataset reused across its 20 splits — and the historical procedure was re-run unchanged on each, after it reproduced
the historical panel exactly.

<!-- s7_read -->
These are **conditional plug-in frequencies under the fitted model**, not p-values; the observed-count frequencies are
upper tails at thresholds chosen with the observed counts known. In the fitted-amplitude worlds at least one target
exceeds the envelope in most panels (H 84.0 %, depth-adjusted 92.5 %); in the 200 original-norms panels none exceeded,
a sensitivity result under a different generating specification. The observed H counts — three raw and two qualified
exceedances — arise in 5 and 4 of 500 panels; the depth-adjusted observed count of four raw exceedances (none
qualified) in none of 200. MPG's exceedance arises frequently in these simulations in H (78.4 %), SH3KBP1's and STK24's
in the depth world (68.0 %, 82.0 %); PDHA1's and CTBP1's arose in none (0 of 500 in H, upper bound 0.74 %) — a secondary
figure, because those two were singled out after the panel was examined. Claim 8's counts are unusual under this fitted
model, which omits parameter and culture uncertainty and leaves stimulus non-identification untouched; this is not
evidence that PDHA1's or CTBP1's guides have directions of their own.

<!-- s8 -->
## 8. Summary

<!-- s8_static -->
C2 is done in the directive's sense: a test that sees the one-guide addition, holds size under the composite
strength-only null on the admitted grid, responds to its nulls, and reports a depth-adjusted variant beside the primary
(G = 3 here, against G = 4 in K562). On the real data it exceeds its fitted strength-only reference; what lies beyond
is not identified, and the question of an own direction stays open — now with a sharper statement of which
explanations remain.

<!-- save_note -->
## Saving

Tables and figures go to this notebook's run directory; the runner hashes them and writes the manifest.

<!-- sources -->
## Sources

Protocol `docs/protocol/p4-c2-own-direction-v4.md` and `docs/protocol/p4-c2-k562-envelope-calibration-v2.md`, frozen by
`docs/decisions/207-c2-frozen.md`; consultations 208–212 in `docs/consultations/`; runs
`20261029T062108Z_p4_c2_admission_collect`, `20261029T070018Z_p4_c2_real`, `20261029T122138Z_p4_c2_envelope_collect`
and the runs they read; code `src/ogfg/p4_c2_*.py`, `src/ogfg/p4_k562_envelope*.py`, `scripts/p4/`.
