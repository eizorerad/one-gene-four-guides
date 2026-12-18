# Whether this overlaps the alternate representations already here

**Read this before reviewing the branch.** I could not establish from the public tree whether
this repository already computes what the branch adds, and the honest position is that it
might.

## What I could and could not check

`analysis/config/alt_representation_runs_v1.json` defines five representations — H (bridge),
A, B, C, D — run by `analysis/scripts/27_run_alt_representation.py` under protocol
`alt-representation-v1`. That script imports `ogfg.alt_representation`, and `src/` is not in
the public tree, so **the definitions of A, B, C and D are not visible to me.** The protocol
document `docs/protocol/alt-representation-v1.md` is likewise absent, and
`docs/reproduction.md` names a depth-adjusted deciding representation and the Hallmark-50
primary without saying what the lettered alternatives are.

So one of A–D may already be the full transcriptome. If it is, this branch is **not an
addition and should be closed** — or kept only as an independently computed cross-check,
which is still worth something but is a much smaller claim than the commit message would
otherwise imply.

## What to do with it

You can settle this in a few seconds and I cannot:

- **If one of A–D is "no programme aggregation, all measurable genes":** close this branch.
  Or, if useful, tell me and I will reduce it to a short comparison of the two independent
  computations and drop the data files.
- **If none of them is:** merge it as an addition. The other four programme spaces tested on
  my side (Reactome, GO biological process, transcription-factor targets, and random sets of
  matched size) may also duplicate A–D, so the same question applies to those and I have not
  opened a branch for them.

## Why I sent it anyway

The result is a boundary case rather than another space among several, and it is the one that
tells you what the Hallmark projection is doing. With no aggregation at all, 15 of 16 targets
become undecidable and the surviving reagent share drops to 6.5 %. The gene ranking survives
(Spearman 0.70 against Hallmark), so the projection is not inventing the ordering — it is
buying the precision that makes the ordering measurable. That is a statement about the method
itself, which is why it seemed worth the risk of duplicating something.

The two branches sent alongside this one — `chromatin-tf-occupancy` and
`chromatin-cis-silencing` — do not have this problem. I verified both are absent from the
public tree by content, not by filename.
