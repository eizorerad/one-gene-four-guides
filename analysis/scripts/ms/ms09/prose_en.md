<!-- intro -->
# ms09. Does a guide's own response follow the guide

The central question of the series and the only one K562 could not ask: there each guide occurred once, while here
**the same spacer** is transduced into six lines and five stimuli. If a guide has a response of its own — not what
the target does, but what this guide does — it should recur wherever the spacer recurs.

Everything tested below was written before any Class-W response vector was computed: the statistics, the nulls, the
reading rules and the families are in protocol §7 (frozen by decision 100), their calibrations on synthetic data in
consultations 101–103, and the depth-adjusted reading category in decision 102 (also before the computation).

What this notebook does **not** claim: that a recurrent part of a response is an "off-target", or that the absence of
recurrence means a guide has no response of its own. The first is examined in ms07 (the spacer's sites), the second
is limited by the power shown in section 5.

<!-- s1_objects -->
## 1. What is compared

A unit is a gene in a stratum whose three guides each have ≥ 100 cells (Class W, §3.1): 828 units in 30 strata. A
guide's **private response** is its mean minus the mean of its two siblings in that gene, which removes the gene's
common shift. The private responses of **one spacer** are compared across strata: for every pair of strata and every
spacer, the cosine after whitening by that stratum's calibration-NT covariance.

The statistics (§7.3): **T1** — does the private response recur (N1); **T2a** — does the *strength* recur (N2a), that
is the centred triple of lengths; **T2d** — does what remains after removing span(q1, u) recur, the within-gene axis
and the NT direction (N2x, exploratory). There are two nulls: the **pairing** null (guide identities permuted within
a stratum) and the **sign-flip** null (the sign of a stratum's private responses); each statistic's p is the maximum
of the two (the intersection-union rule), so only what neither null explains can be rejected.

<!-- s1_read -->
**Reading.** 151 genes have ≥ 2 eligible strata (828 units in 30 strata); the median is 5 strata per gene and the
largest is 21 (JUN). This is what K562 could not offer: the same spacer measured in several independent
transductions.

<!-- s2_f4 -->
## 2. The confirmatory family F4

F4 is Holm over four tests: **N1** (T1), **N2a** (T2a), **N2a-KD** (recurrence of the knockdown triple) and **N3**
(T1 on pairs of one line under different stimuli). The primary representation only; by decision 102 the same is
printed with the depth adjustment beside it as a **reading category**, not a second test.

<!-- s2_read -->
**Reading.** **All four tests reject**: N1 (T1 = 0.0193 against a null SD of 0.0041), N2a (T2a = 0.146 against
0.028), N2a-KD (0.349 over 114 genes) and N3 (0.090 over 28 genes) — each reaching the 1/10,001 floor under both
nulls, Holm 0.0004. By decision 102 all three representable tests fall in the category "rejects in both" (the
depth-adjusted counterpart rejects too).

The wording this supports: **"a guide-specific component, strength included, recurs with the spacer across
independent transductions"** — under §7.2's conditions (joint invariance of the panel, not weaker statements). What
it does not mean. The four tests are not four independent replications: they are related panel quantities on the same
units. Nor is it a statement that every gene recurs. The magnitudes are small and printed beside the p-values:
T1 = 0.019 is detectable average alignment, not a large biological effect.

N2a-KD deserves its own caution: the cosine is taken over **centred** triples, so it detects recurrence of the
*relative* knockdown pattern and discards absolute level and scale. It therefore supports neither "the spacer
represses to the same depth" nor "knockdown explains N1". The defensible statement is: **recurrent guide efficacy is
a plausible explanation, consistent with the separate recurrence of the knockdown pattern and of the response-strength
pattern.** The three alternatives named in §7.3 stay beside it: a recurrent non-linear dose curve; recurrent
guide-specific depth or composition; an estimator leak.

<!-- s3_variants -->
## 3. The sensitivities of §7.4

The same statistics in eleven variants: primary, depth-adjusted, strata admitted at 60 + 60 only, stimulus
programmes dropped, Rep1 only, Rep2 only, replicate-balanced, unwhitened, with the covariance of the unit's own
cells, without the strata with reused sublibrary labels, and on the common programme membership. This is a
description of stability, not eleven tests.

<!-- s3_read -->
**Reading.** T1 and T2a reject in all eleven variants (the weakest is T1 under Rep1-only, p 0.047). T1's magnitude
ranges from 0.0086 (Rep1-only) to 0.0364 (unwhitened — the variant known to be inflated under anisotropic noise).
T2d comes nowhere near 0.05 anywhere; in two variants (60 + 60 strata only, common membership) it is slightly
negative (−0.003), which against a null SD of 0.004 is null-scale fluctuation, not evidence of anticorrelation.

The Rep1 / Rep2 pair stands out. On the 97 genes present in both: T1 = 0.0107 against 0.0246, T2a = 0.066 against
0.155. This is a descriptive gap and it cannot be called a platform effect: the variants have different thresholds
(≥ 60 against ≥ 100 cells), different eligible strata and pairs per gene (5.7 against 4.4), different UMI depth
(§4.5) and different noise covariance. Comparable median cells per guide (165 and 184) do not remove any of that.
What can be said: **with replicate means equally weighted (the balanced variant) T1 = 0.0234 against the primary
0.0238** — the result is insensitive to that weighting.

<!-- s3b_classes -->
## 3b. The other pair classes (descriptive)

Beside N3 (one line, different stimuli) the notebook prints pairs of one stimulus in different lines, pairs where
both differ, and the K562-only version (its five strata). Their gene sets differ and no difference test is applied
between the classes.

<!-- s3b_read -->
**Reading.** Pairs of one stimulus in different lines (149 genes): T1 = 0.0187, T2a = 0.154, p at the floor. Pairs
where both the line and the stimulus differ (27 genes): T1 = 0.026, T2a = 0.132. K562 only (14 genes): T1 = 0.069,
p = 0.014; T2a = −0.131. The classes rest on different gene sets (149, 27, 14) and no difference test is applied
between them: this is a description showing that the recurrence is not confined to one line.

<!-- s4_f5 -->
## 4. F5: individual genes (exploratory)

For the genes with ≥ 8 strata, T2d per gene with a BH correction (and BY beside it). The sign-flip null's resolution
with S strata is 2^(S−1), so a gene with 8 strata cannot give a p below 1/128.

<!-- s4_read -->
**Reading.** Eighteen genes have ≥ 8 strata; **none is called**. The smallest BH q is 0.686 (MAP3K14, raw
intersection-union p 0.038), and BY leaves everything at 1. That is unsurprising with 18 tests at this effect size,
and it must not be read as "no gene has a pattern of its own" — section 5 shows what the test is able to see.

<!-- s5_planted -->
## 5. What could have been seen at all (§7.5)

How strong a recurrent private residual would have to be for the test to notice it. On the real units, one pairing
permutation is applied in each stratum and then a residual is planted: the **widespread** recipe gives every guide of
every gene its own fixed vector, the **sparse** one a single guide of a random 25 % of genes. The amplitude is λ
whitened noise lengths of a guide mean, λ ∈ {0, 0.5, 1, 2}; 200 simulations, B = 1,000.

<!-- s5_read -->
**Reading.** First, what the number is: the share of **gene**-simulations in which p reaches 0.05 — not the power of
the panel test, which this simulation never forms. The baseline (pairing permutation, nothing planted) is 0.012.

**Widespread planting** (every guide its own vector): 0.34 / 0.37 / 0.37 at λ = 0.5 / 1 / 2, with F5 recovery ≈ 1.0.
**Sparse** (one guide of a quarter of the genes): 0.056 / 0.027 / 0.015, and F5 recovery 0.029 / 0.0007 / 0.0029 over
the complete family of 18 genes. The share therefore **falls** as the planted effect grows.

Why. span(q1, u) is the within-gene axis together with the gene's response direction; in a strength-plus-one-guide
-addition model both lie in the plane span(v, r), and generically that whole plane is covered by span(q1, u), so the
residual is annihilated. Checked separately on the real units with one fixed guide and one fixed vector, varying only
the amplitude: IRF1 gives T2d = +0.040 at λ = 0.5 (p 0.002) and +0.017 at λ = 20 (p 0.057); JUN +0.003 → −0.009
(p 0.31 → 0.89); FOS never leaves its null range at any amplitude. The absorption is thus partial and gene-dependent,
but its direction is unambiguous.

What follows: **a non-significant N2x cannot exclude one-guide effects — an entire strength-plus-one-guide-addition
class is removed by construction.** It does not follow that N2x is blind to one-guide effects in general: other
backgrounds, an offset NT anchor and estimation noise can leave a detectable residual. Structural blindness and
ordinary limits of power coexist here.

<!-- s6_illustrations -->
## 6. Two genes in full (§8)

The §8 rule: the gene with the smallest N2x p among those with ≥ 8 strata, and the gene with the median value — both
shown in all their strata. These are illustrations selected by result despite the rule.

<!-- s6_read -->
**Reading.** By the §8 rule: the smallest N2x intersection-union p is **MAP3K14** (p 0.038, 9 strata) and the median
value is **JUN** (T2d 0.0031, 21 strata). Both are result-selected illustrations despite the rule, and **neither is an
F5 discovery** (BH q 0.686 and 0.744). It is worth noting that MAP3K14 rejects on T1 (0.0495, p 0.010) but not on T2a
(−0.010, p 0.41), while JUN does the opposite (T2a 0.289, p 0.001; T1 0.0158, p 0.023): different genes recur in
different respects.

<!-- summary -->
## Summary

- **F4 rejects in all four tests** (Holm 0.0004 each, both nulls at the 1/10,001 floor): a guide-specific component,
  strength included, recurs with the spacer — under §7.2's joint invariances and with the three named alternatives
  beside it. The magnitudes are small (T1 = 0.019).
- **N2a-KD speaks about the relative knockdown pattern**, not about absolute depth; recurrent guide efficacy is a
  plausible but unproven explanation of N1.
- **N2x: no evidence found** (T2d = 0.0019, p 0.35), and F5 calls none of the 18 eligible genes.
- The planted sensitivity: a widespread planted residual is seen (0.34–0.37 of gene-simulations), a **sparse one is
  not**, and its share falls with amplitude because span(q1, u) absorbs a one-guide addition. A non-significant N2x
  therefore cannot exclude one-guide effects.
- The recurrence is visible between lines (149 genes), with both conditions changed (27 genes), and within K562 on
  T1.

<!-- questions -->
## Questions for self-study

1. Why is p taken as the maximum of the two nulls rather than some combination of them?
2. Why can the sign-flip null give no p below 1/128 with 8 strata, and what does that mean for F5?
3. T2d cannot see a sparse planted residual. Why, and which statistic would see it?
4. A pairing permutation within a stratum need not remove every apparent recurrence. Why not?
5. How does "the strength recurs" (N2a) differ from "the response recurs" (N1), and why can the first hold without
   the second?

<!-- sources -->
## Sources and runs

Protocol `docs/protocol/mixscale-series-v1.md` §7 (the tests, the nulls, the families), §8 (the illustrations);
decisions 100 and 102; consultations 101–103 (the calibrations) and 111. Runs: the Class-W caches —
`20261023T165524Z_ms_classw_prepare` and `20261023T171421Z_ms_classw_membership`; the tests — `20261024T052432Z_ms_recurrence`; the
§7.5 sensitivity — `20261024T053323Z_ms_planted_sensitivity`. Data: Jiang et al., Nat Cell Biol 2025, Zenodo 10520190 (CC-BY).
