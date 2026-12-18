# How far each guide's silencing reaches, and whether it reaches equally

**Five of the sixteen four-guide targets sit within 2 kb of another gene's transcription
start, and their own four guides silence that neighbour by very different amounts** — up to
2.89 log2 between siblings at IFT25/LRRC42. The spread does not track how hard each guide
hits its own target, so each guide of such a gene is measuring a different mixture of two
knockdowns.

This is label noise that no concordance check can see: the extra response is real
transcription, correctly measured, and attributed to the wrong gene.

## Why this is not already here

`analysis/scripts/nb01_6b/prose_en.md` notices the phenomenon at one locus — *"in IFT25, the
neighbour LRRC42, whose promoter holds sites of all four guides, is knocked down by g1, g3
and g4 but not by g2"*. That observation is correct and this is its panel-wide, quantified
version: every neighbour within ±100 kb of every guide, the per-guide knockdown read off
directly, and the between-sibling spread tabulated for all five affected targets.

It also corrects a geometric argument. Section 6 of the companion notebook decided cis
exposure from TSS distance alone and concluded it was all-or-none within a target, therefore
shared by all four guides, therefore cancelling in any between-guide comparison. That
reasoning is about where the guides sit, not about what they did. The per-guide fold-change
table already contains the neighbour's knockdown, so it can simply be read off — and it does
not cancel.

## Method

`scripts/05_cis_silencing_curve.py` takes the Ensembl GTF, the mapped guide coordinates and
the per-guide fold-change table, and for every guide finds each measured gene whose TSS lies
within ±100 kb. For each such (guide, neighbour) pair it records the distance and the
neighbour's log2 fold change against the construction controls. Three things come out:

- **The spreading profile** (`data/cis_silencing_curve.csv`): median fold change by distance
  bin, which is the empirical answer to how far dCas9–KRAB reaches. Within 250 bp the median
  neighbour is at −2.88 log2 and 89 % fall below −1; by 25–50 kb the median is −0.10 and
  essentially nothing falls below −1.
- **Every pair** (`data/cis_silencing_pairs.csv.gz`), so the profile can be recomputed or
  re-binned.
- **The between-guide spread** (`data/cis_per_target.csv`): for targets with a neighbour
  inside 2 kb, the minimum, maximum and range of that neighbour's knockdown across the
  target's own guides.

IFT25 is handled under its older symbol HSPB11, which is how it appears in the expression
matrix.

## Conclusion

The spreading profile is unsurprising and reassuring: silencing is steeply local, and by
10 kb it is mostly gone. The second result is the one that matters. For five of sixteen
targets the neighbour is close enough to be hit, and the four guides hit it unequally —
CTBP1's guides put CTBP1-DT anywhere between −2.77 and −5.53, IFT25's put LRRC42 between
−0.62 and −3.51.

For those genes the pooled profile is not one perturbation measured four times. It is four
different perturbations of a two-gene unit, pooled under one gene's name. That is a concrete
mechanism for between-guide disagreement which costs nothing to detect — the numbers are
already in the fold-change table — and which the distance-only argument explicitly dismissed.

It is not, however, the explanation for the disagreement overall. Across the five affected
genes the neighbour spread does not predict the excess between-guide disagreement E. With
five genes that is barely a test, so the honest statement is that this is a real source of
label noise, demonstrated, whose contribution to the headline numbers is unmeasured.

## What this does not establish

- **Five genes, and no test worth the name.** The claim that neighbour spread does not
  predict E rests on n = 5. It is not evidence of no relationship.
- **Causation is assumed, not shown.** A neighbour going down near a guide is consistent
  with direct silencing, but also with the target gene's own knockdown affecting it, or with
  shared regulatory input. Nothing here separates those.
- **The 2 kb cut is arbitrary.** It was chosen because the profile is steep there, not from
  a model of spreading.
- **The bins are thin.** The 500–1000 bp bin holds 3 pairs and the 1–2 kb bin 4, so the
  middle of the profile is poorly determined. The 5–10 kb bin reads lower than the bins on
  either side of it, which is sampling noise rather than structure.
- **One capture.** Day 14, K562, CRISPRi only.

## Data dictionary

| File | Rows | Contents |
|---|---|---|
| `data/cis_per_target.csv` | 6 | Targets with a neighbour inside 2 kb: `n_guides`, and the `min_lfc`, `max_lfc`, `range_lfc` and `median_lfc` of that neighbour across the target's guides. Five have four guides; OGFOD1 has three. |
| `data/cis_silencing_curve.csv` | 8 | Per distance bin: `n` pairs, `median` and `mean` log2 fold change, and the fraction below −0.5 and −1. |
| `data/cis_silencing_pairs.csv.gz` | 300 | Every (guide, neighbour) pair within ±100 kb: `distance_bp` (signed), `lfc_log2_vs_construction`, `n_cells`, `is_own_target`. |
| `data/run_log.txt` | — | The run's own output, including both tables as printed. |

## Reproducing it

```
python chromatin/cis_silencing/scripts/05_cis_silencing_curve.py \
    <ensembl_113.gtf.gz> <guide_coordinates.csv> <per_guide_gene_lfc.csv.gz> <outdir> 100000
```

To re-derive the two summary tables from the committed pair list, without the GTF or the
fold-change table:

```
python chromatin/cis_silencing/check.py
```
