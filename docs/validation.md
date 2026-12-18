# Reproduction check, 18 December 2026

The Linux run completed in **9 h 19 min 13 s** on one MBZUAI CPU node. Slurm recorded exit code 0 with no restarts. A separate job compared the newly computed results against the release and passed all **188 tests**, including the ENCODE track integration test.

- [Analysis timings](validation/stages.jsonl) record UTC completion times. Parallel stages overlap.
- [Comparison and test log](validation/comparison.txt) lists the checked tables, row counts and test result.
- [Run instructions](reproduction.md) describe inputs, outputs and restart commands.

## What was tested

The job used Pixi 0.82.1 on Linux x86-64 with 24 CPUs, a 100,000 MiB memory request and two R conversion workers. It began with a new working directory, new environments built from the two lockfiles, and 41 existing source files verified against SHA-256. The analysis computed new sparse matrices from 11 deposited RDS files. No archived run tables, report figures, notebook outputs or simulation checkpoints were supplied to the calculation. The static graphical abstract, supplied separately during the run, was included before typesetting.

```sh
pixi run --locked raw
pixi run --locked compare
pixi run --locked test
```

The comparison and tests ran in a separate copy with the reference tables available. The [comparison code](../scripts/compare.py) aligns rows by identifier and compares numerical fields. It checks the two recurrence variants and 25 depth-adjusted simulation settings cited in the report. It does not assert equality of unused exploratory outputs, timestamps or PDF bytes.

| Check | Result from the fresh run |
| --- | --- |
| Guide panel | 64 guide estimates, 16 heterogeneity tests, 9 targets passing the correction |
| COTL1 | g4 minus g2 was −0.47 log2 units, 95% interval [−1.09, +0.15] |
| Expression | 42,240 rows in the volcano comparison, 53 other genes changed for g2 and 2 for g4 |
| Promoter annotation | 541 guide–gene pairs, five decreased genes at four sites for g2 |
| Controls | 12 of 16 above 0.75 with matched controls, 0 of 16 after mixing |
| Transfer | 8,960 prediction rows, 8,960 decomposition rows, 320 paired changes |
| External study | 151 eligible genes, 302 gene–variant rows, mean primary similarity 0.0193 |
| Residual test | 25 exceedances in 4,999 draws, add-one p = 0.0052 |
| Omission tests | All 192 rows matched. The maximum stratum omission p was 0.115 for MCF7 under TNF stimulation |
| Calibration | 25 settings × 2,000 panels × 199 reference draws. All 11 narrow settings passed, 5 of 14 broader settings exceeded the nominal rate |

The calibration step took 31,028 seconds. Matching the false-positive estimates confirms the limitation in the article. It does not establish that the broader scenarios are calibrated. A promoter sequence match also remains a hypothesis about mechanism.

Nine figure and table notebooks and the walkthrough ran successfully. The article had eight pages and the supplement three. The extracted PDF text matched the corresponding build from saved results. The short build also passed on Apple Silicon. Its local test run skipped the real-track test because the large ENCODE files were on the cluster.

## Final article and supplement

We ran the reporting step again in a separate Linux workspace using the numerical outputs of the completed full analysis. The comparison against the release passed, as did all 188 tests with the ENCODE tracks available. The final run used the revised COTL1 schematic and rebuilt the nine figure and table notebooks plus the walkthrough.

On Apple Silicon we installed the locked environment in a clean copy and ran `pixi run --locked reproduce`. At [revision f6d596f](https://github.com/eizorerad/one-gene-four-guides/commit/f6d596f9ca4ef5eda27a787abc3ea59f68fe26e2), the text extracted from both PDFs, including the values in the tables, matched the Linux build. PDF metadata and small rendering differences can vary across systems.

After shortening the opening and the disclosure, we repeated the locked build on Apple Silicon. Only those two passages changed in the eight-page [article](article.pdf). The three-page [supplement](supplement.pdf) was unchanged.

## Scope

The public starting point is the authors' count matrices and metadata in Seurat objects. Alignment and guide assignment from sequencing reads are upstream of this project. The cold run used the cluster's existing copies of all inputs. A complete network download of all 28.44 GiB was not repeated. The URL manifest and three pinned author-reference downloads were checked separately.
