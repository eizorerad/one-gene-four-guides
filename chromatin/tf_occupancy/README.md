# Transcription-factor occupancy at every guide

**Across 502 K562 transcription factors, a median of zero distinguish the four guides of a
gene.** No gene has more than 11. This is the structural reason the feature tests in this
repository come back null: there is nothing for a coarse assay to find, at any sample size.

## Why this is not the motif analysis already here

`analysis/config/tf_motifs_inputs_v1.json` scans the guide neighbourhood for sequence
**motifs** — where a factor *could* bind, from the DNA alone. This is measured **occupancy**:
where a factor *was observed* bound in K562, from ENCODE ChIP-seq IDR peak calls. A promoter
is full of motifs that nothing occupies, and factors occupy sites whose motif is weak or
absent, so the two disagree often and neither substitutes for the other. The motif scan says
what the sequence under a guide offers; this says what the cell actually put there.

## Method

For every K562 transcription factor with an ENCODE GRCh38 IDR peak call,
`scripts/04_tf_occupancy.py` streams the peak file, intersects it with two sets of small
windows, and discards it — nothing is cached, so the whole scan runs in bounded memory:

- **Guide level**, ±250 bp around each protospacer midpoint, for all 85 targeting guides.
- **Promoter level**, ±1 kb around each target's annotated TSS, for all 25 targets.

Both outputs are boolean matrices: factor occupied that window, or did not. A factor is
**discordant** for a gene when its value is not the same for all four of that gene's guides,
which is the only quantity the headline claim rests on. Guides are joined on the 20-nt
spacer, never the `g1..g4` label, since those labels follow alphabetical spacer order within
target and are assigned independently per modality.

## Conclusion

The four guides of a gene sit a median of 32.5 bp apart, which is below the resolution of
every assay in this project — a ChIP-seq peak is hundreds of base pairs wide and an
accessibility peak wider still. The occupancy scan makes that concrete rather than leaving
it as an intuition: ask 502 proteins whether they can tell a gene's four guides apart, and
for half the genes the answer is that not one of them can.

That reframes the negative feature results. They are not underpowered tests of a real
effect, and collecting more cells would not rescue them. For a within-guide difference to be
explained by chromatin context, the context would have to differ at a scale finer than the
spacing between the guides, and the assays that define "chromatin context" do not resolve
that scale. The place to look is therefore not a finer annotation of where the guide sits,
but something that varies per reagent rather than per position.

COTL1 is the exception worth noting, with 11 discordant factors and 79 factors bound
somewhere in its guide windows. It is also the gene with the clearest private response
(g2 moves 53 genes against at most four for any sibling), so the two may be related — but
with one gene it is an observation, not a finding.

## What this does not establish

- **502 of 525, not all.** Twenty-three factors failed to download (connection resets, see
  `data/retrieval_log.txt`). The missing set is arbitrary with respect to the question, but
  it is not a complete census.
- **Binary occupancy throws away signal.** A factor bound weakly at one guide and strongly
  at another counts as concordant here. Peak calls are also thresholded, so a factor just
  under the IDR cut is recorded as absent.
- **Occupancy is not causation.** A discordant factor is a candidate, not an explanation;
  nothing here tests whether any of the 11 at COTL1 does anything.
- **K562 at steady state.** Occupancy was measured in unperturbed cells, not in cells
  carrying dCas9-KRAB, which is itself a chromatin perturbation.
- **The matrix is sparse.** Mean occupancy is 0.119 in the guide windows and 0.163 at the
  promoters, so most factor-window pairs are empty, and the median of zero is partly a
  statement about that sparsity rather than about resolution alone.

## Data dictionary

| File | Shape | Contents |
|---|---|---|
| `data/guide_tf_occupancy.csv` | 85 × 502 | Boolean. Row: guide id. Column: factor. True if an IDR peak overlaps ±250 bp of the protospacer midpoint. |
| `data/promoter_tf_occupancy.csv` | 25 × 502 | Boolean, same factors, ±1 kb of the target TSS. |
| `data/discordance_per_target.csv` | 16 rows | Per four-guide gene: `n_bound_any` factors bound at any of its guides, `n_discordant` factors differing between guides, and `discordant` naming them. |
| `data/retrieval_log.txt` | — | Which accessions were fetched and which failed. |

## Sources

| Resource | Identifier |
|---|---|
| ENCODE K562 TF ChIP-seq, IDR thresholded peaks, GRCh38 | 502 experiments, accessions in `data/retrieval_log.txt` |
| Guide coordinates, GRCh38 Ensembl 113 | `chromatin/data/guide_coordinates.csv` (companion pull request) or regenerate with `map_guides.py` |

## Reproducing it

The scan needs network access to ENCODE and takes roughly 40 minutes on 8 threads:

```
python chromatin/tf_occupancy/scripts/04_tf_occupancy.py \
    <targets.json> <guide_coordinates.csv> <target_enhancer_architecture.csv> <outdir> 8
```

To check the committed matrices rather than re-download 502 peak files:

```
python chromatin/tf_occupancy/check.py
```

That recomputes the discordance table from `data/guide_tf_occupancy.csv` and asserts the
502-factor count, the median of zero and the maximum of 11.
