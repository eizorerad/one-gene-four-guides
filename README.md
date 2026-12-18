# One gene, four guides

**Do CRISPRi guides differ only in strength?**

Leonid Klarov and Niranjani Adikessavane · CBIO7102 · MBZUAI

[Read the article (8 pages)](docs/article.pdf) · [Supplementary material (3 pages)](docs/supplement.pdf) · [Executed walkthrough](walkthrough.ipynb)

Does pooling three guides help predict the response to a fourth? At the same cell count, pooling reduced directional error in every split for only CTBP1 and PDHA1. The walkthrough traces the COTL1 volcano plot, compares two control groups and reconstructs the prediction results.

[Verified on Linux](docs/validation.md) from the original count objects. All 188 tests passed. The full run took 9 h 19 min on 24 CPU cores, including 50,000 simulation panels.

## Choose where to start

| Starting point | Command | Output |
| --- | --- | --- |
| Saved numerical results on Linux or Apple Silicon | `pixi run --locked reproduce` | `build/main.pdf` and `build/supplement.pdf` |
| Public Seurat objects and reference files on Linux x86-64 | `pixi run --locked raw` | `analysis/work/rebuilt/build/` by default |
| A completed raw analysis | `pixi run --locked compare` | Numerical agreement with the release, grouped by table |

Read [the raw-data instructions](docs/reproduction.md) before starting the full run. The 41 downloads total 28.44 GiB. The full simulation includes 50,000 panels. A [Slurm example](examples/reproduce.sbatch) is included.

## Rebuild the paper from saved results

From the repository root, with [Pixi](https://pixi.sh/) installed, run

```sh
pixi install --locked
pixi run --locked reproduce
```

Open **build/main.pdf** (8 pages) and **build/supplement.pdf** (3 pages). On the first page, the COTL1 schematic sits to the left of the introduction text. The first installation needs a network connection for packages and TeX resources. The lockfile covers Apple Silicon and Linux x86-64.

The workflow starts from saved experimental summaries. It verifies file hashes, recalculates key statistics, executes the walkthrough and nine figure or table notebooks, then typesets the article and supplement. All generated files go to `build/`. It uses CPU only.

The [analysis map](docs/analysis.md) connects each claim to its source and calculation. The [raw driver](analysis/pipeline/workflow.py) runs the upstream computations in an isolated Linux environment.

## Choose a task

| Command | What to expect |
| --- | --- |
| `pixi run verify` | Reconcile the 16 strength tests, 42,240 adjusted p-values, contrasts, control counts, pooling and external checks |
| `pixi run test` | Run the selected statistical and data-processing tests. A test for original ENCODE files skips if the tracks are absent |
| `pixi run explore` | Validate the inputs and execute the introductory notebook |
| `pixi run -e interactive lab` | Open the walkthrough in JupyterLab in an optional environment |
| `pixi run notebooks` | Execute the notebooks and extract their outputs in a working copy |
| `pixi run tables` | Add the pooling plot and LaTeX table bodies |
| `pixi run pdf` | Typeset only, using the supplied plots and tables |
| `pixi run reproduce` | Verify, execute notebooks, regenerate tables and plots, then compile both PDFs |

## Where each result comes from

| Question | Article | Read the code |
| --- | --- | --- |
| Did guides differ in knockdown? | Fig. 1 | [All 64 guides](notebooks/fig_strength.ipynb) |
| Did guide position or CTCF predict strength? | Table 2 and Figs. S1–S2 | [Predictors](notebooks/tab_predictors.ipynb), [positions](notebooks/fig_position.ipynb), [COTL1 tracks](notebooks/figS_locator.ipynb) |
| Which guides had broad RNA changes? | Figs. 2–3 | [Screen](notebooks/fig_moved.ipynb), [volcano plot](notebooks/fig_cotl1.ipynb) |
| Can the response be measured twice? | Figs. 4 and S3 | [Same-guide comparison](notebooks/fig_direction.ipynb), [programme maps](notebooks/figS_maps.ipynb) |
| Does pooling improve prediction? | Fig. 5 and Table S2 | [Paired comparisons](scripts/results.py), [plot and tables](source/plots.py) |
| How do the targets compare? | Table S1 | [All targets](notebooks/tabS_genes.ipynb) |
| Where did 12 versus 0 come from? | §3.6 and Table 3 | [Original capture index](analysis/config/timecourse_runs_v1.json), [counts](scripts/results.py), [per-target export](checks/capture_controls.csv) |
| Did the pattern recur in the external study? | §3.6 and Supplement S3 | [Recurrence, sensitivity and calibration](scripts/results.py) |

For Table 1 and Table 3, [plots.py](source/plots.py) reads the cohort and repeatability tables in [source/data](source/data). The [numerical notes](docs/numbers.md) give the exact denominators, comparisons and limitations.

## Source files

- [Main text](source/main.tex) and [supplement](source/supplement.tex) use the same [LaTeX definitions](source/preamble.tex).
- The introduction uses a [vector PDF](source/figures/COTL1-revised.pdf) exported from the [editable SVG](source/figures/COTL1-revised.svg). The pooled profile is schematic. Both workflows use the same PDF and regenerate all quantitative figures from data. If you edit the SVG, export it again at 4 × 4 inches without margins.
- [Saved study exports](data/runs/) retain their run identifiers. [Input descriptions](notebooks/data/inputs.tsv) and [file hashes](data/SHA256SUMS) make changes detectable.
- [Original analysis](analysis/) contains the relevant project modules, tests, configurations and historical scripts. [Executable checks](scripts/verify.py) use the original Cochran and Benjamini–Hochberg functions.
- Each [notebook record](notebooks/records/) identifies its inputs, numerical checks and exported output. A fresh execution writes the new records to `build/notebooks/records/`.

The research question concerns pooled measurements in cell lines. A split reuses cells from one capture. Sequence matches are exploratory clues to possible repression. Neither is an independent biological validation.
