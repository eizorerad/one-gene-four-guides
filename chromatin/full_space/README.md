# Agreement with no programme aggregation at all

**Measured over all 11,802 genes instead of 50 Hallmark programmes, 15 of 16 targets become
undecidable and the one survivor's reagent share falls from 20.6 % to 6.5 %. The gene ranking
holds (Spearman 0.70).**

> **Before reviewing this branch, read [`OVERLAP.md`](OVERLAP.md).** I could not establish
> from the public tree whether one of the lettered representations A–D already does this,
> because `src/ogfg/alt_representation.py` is not distributed. If it does, this should be
> closed rather than merged.

## Method

The same precision-relative measurement as the Hallmark run — 120 cells per guide split into
two disjoint 60-cell samples, 100 times, distance `d = 1 - cos θ`, `same` within a guide,
`other` between guides of a gene, `E = other - same` — with the projection step removed. A
guide's response is the vector of per-gene effect sizes over every measurable gene, in
control-cell standard deviation units, rather than the 50-vector of programme scores. Nothing
else changes: same cells, same control pools, same seed, same decidability rule
(`same ≤ 0.75`).

## Conclusion

This is the boundary case of the programme-space robustness question, and it answers a
different question from the other spaces. Reactome, GO biological process, transcription-factor
targets and random matched-size sets all ask whether the result depends on *which* biology the
50 axes encode. Removing aggregation entirely asks what the aggregation is doing at all.

The answer is that it buys precision, not direction. With no aggregation the within-guide
floor rises to a median `same` of 0.985 against 0.879 under Hallmark: two 60-cell samples of
one guide, compared gene by gene, point in nearly unrelated directions, because a single gene's
effect size in 60 cells is mostly sampling noise. Only CTBP1 clears the decidability bar, and
its reagent share reads 6.5 % rather than 20.6 %.

What survives is the ordering. Rank the sixteen targets by E in the full space and by E under
Hallmark and the two agree at Spearman 0.70 (p = 0.0027). So the Hallmark projection is not
manufacturing the between-guide structure; it is averaging away enough per-gene noise to make
structure that is already there measurable. That is the useful reading for anyone deciding how
to represent a Perturb-seq response: aggregation is doing work on the variance, and the choice
of 50 axes is a precision decision before it is a biological one.

The reagent share should therefore be read as specific to its representation. 13 % is not a
property of the data alone.

## What this does not establish

- **Possibly redundant.** See `OVERLAP.md`. This is the main caveat.
- **It is not a fairer measurement, just a less aggregated one.** A cosine over 11,802 mostly
  unmoved genes is dominated by genes the perturbation did nothing to, which is why `same`
  rises. Neither representation is the truth.
- **No gene filtering was varied.** The 1 %-detection filter still applies, so "all genes"
  means all measurable genes, not all 30,282 in the matrix.
- **One budget.** 60 + 60 only; the comparison was not repeated at 120 + 120, where the floor
  would fall and more targets might become decidable.
- **The rank correlation is over sixteen genes** and inherits every caveat that goes with
  that.

## Data dictionary

| File | Rows | Contents |
|---|---|---|
| `data/agreement_full_space.csv` | 16 | Per target in the full transcriptome space: `n_programmes` (here, genes), `n_cells`, `same_mean`, `other_mean`, `E_mean`, `resp_norm`. |
| `data/agreement_hallmark_60_60.csv` | 80 | The Hallmark run it is compared against, guide and target level, for the ranking comparison. |

## Reproducing it

```
python chromatin/full_space/scripts/19_agreement_full_space.py <args>
```

To check the committed tables and the comparison without recomputing:

```
python chromatin/full_space/check.py
```
