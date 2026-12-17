# Rebuild the study from public counts

The starting point is the authors' deposited Seurat objects containing UMI counts and cell labels. The release includes no FASTQs, alignment pipeline or guide-calling model. It reproduces the secondary analysis in the article and supplement. The published cell assignments, original reference genome and track versions are fixed inputs.

## Prepare a Linux machine

Use Linux x86-64 with [Pixi](https://pixi.sh/) on PATH. Reserve about 100 GiB of disk for original inputs, sparse exports, checkpoints and package caches. The 41 input files occupy 30,537,276,158 bytes. The largest R import alone used approximately 37 GiB. Allow 64 GiB with one conversion worker, or around 98 GiB with two workers. Use CPU nodes. The simulation is the longest step.

The [root environment](../pixi.toml) runs the paper notebooks, checks and Tectonic. A [separate environment](../analysis/pixi.toml) pins R, SeuratObject and the original numerical stack for the analysis. Both environments have lockfiles. No global Python, R, Jupyter or TeX installation is required. Initial package installation, dataset download and the first Tectonic run need network access.

## Run from scratch

From a fresh checkout, choose an empty working directory. The default is `analysis/work`. With no `OGFG_RAW` set, this command downloads missing files into `analysis/data/raw`, then runs all analyses and builds the paper.

```sh
export OGFG_CORES=8
pixi run --locked raw
pixi run --locked compare
```

The [download inventory](../analysis/config/sources.tsv) and [SHA-256 list](../analysis/config/inputs.sha256) cover the 11 RDS objects and 30 reference files. Study files remain subject to the source providers' data terms. A mismatched hash stops the run. The downloader resumes incomplete transfers in `.part` files and keeps existing complete inputs. If a provider changes the file, obtain the exact release identified by the checksum.

### Separate download and compute

Use absolute paths. The raw directory should contain subdirectories such as `zenodo_21282294/` and `msigdb/`. Once `OGFG_RAW` is set, the analysis uses that directory read-only. Fetching data becomes a separate, explicit step.

```sh
export OGFG_RAW="$HOME/guide-inputs"
export OGFG_WORK="$HOME/guide-replay"
pixi run --locked fetch --list
pixi run --locked fetch
pixi run --locked fetch --check
pixi run --locked raw
pixi run --locked compare
```

On a cluster, use the site's data transfer service or an allocated node for download. If the files are already present, skip the download. From the checkout root, submit [the example job](../examples/reproduce.sbatch) with the appropriate account and CPU partition. The script obtains the core count from Slurm, constrains numerical libraries to one thread per process and runs both analyses and comparisons. Choose a work directory on storage shared by the compute nodes. Keep it separate from the input directory.

```sh
sbatch examples/reproduce.sbatch
```

## Follow the results

All paths below are relative to `OGFG_WORK`. The archive in the checkout is read only by the optional `compare` task. The raw workflow writes new results. It uses historical run names to keep the paper's lookup paths stable.

| Step | Implementation | Output |
| --- | --- | --- |
| Check inputs and export raw counts | [RDS conversion](../analysis/pipeline/convert.py) | `data/interim/` with cell metadata, gene labels and sparse matrices |
| Main K562 analysis | [Programmes](../analysis/pipeline/programmes.py), [knockdown](../analysis/pipeline/strength.py), [maps](../analysis/pipeline/maps.py) | `rebuilt/notebooks/data/` |
| Volcano comparison | [Promoter annotations](../analysis/pipeline/sites.py), [rank tests](../analysis/pipeline/expression.py) | `rebuilt/notebooks/data/volcano_COTL1.csv.gz`, `rebuilt/checks/shared_sites.csv` |
| Chromatin and heme sensitivity | [Chromatin](../analysis/pipeline/chromatin.py), [heme scores](../analysis/pipeline/heme.py) | `rebuilt/source/data/ctcf_tests.csv`, `heme_weighted.csv` |
| Control and pooling comparisons | [Captures](../analysis/pipeline/captures.py), [transfer](../analysis/pipeline/transfer.py) | `rebuilt/checks/capture_controls.csv`, `paired_changes.csv` |
| Jiang cohort | [Strata](../analysis/pipeline/external.py), [recurrence](../analysis/pipeline/recurrence.py), [residual test](../analysis/pipeline/residual.py) | `rebuilt/data/runs/` and `rebuilt/checks/` |
| False-positive rates | [Calibration](../analysis/pipeline/calibrate.py) | `calibration/` checkpoints and `rebuilt/checks/simulation_size.csv` |
| Figures and PDFs | [Report build](../scripts/raw_report.py) | `rebuilt/notebooks/`, `rebuilt/build/main.pdf` and `rebuilt/build/supplement.pdf` |

The reporting step copies code and LaTeX templates, clears all notebook outputs and rebuilds the data figures from the new tables. The [graphical abstract](../source/figures/graphical_abstract.png) is a static cover illustration. The raw build includes this asset directly. Every notebook records the inputs it read. The separate [comparison script](../scripts/compare.py) aligns rows by scientific identifiers, checks numeric tolerances and compares results against the release. Each reported test has a fixed seed. Floating-point calculations allow small platform differences. PDF bytes and notebook execution times are outside this comparison.

## Restart or inspect a step

The [driver](../analysis/pipeline/workflow.py) runs each stage in a separate process. `progress.jsonl` records successful process completions. Reuse the same input and working directories. Change the work directory for a new cohort, input revision or incompatible conversion. The following commands are alternatives to repeating the entire run.

```sh
pixi run --locked raw convert
pixi run --locked raw panel
pixi run --locked raw figures
pixi run --locked compare panel
pixi run --locked raw external
pixi run --locked compare external
pixi run --locked raw smoke
pixi run --locked raw calibrate
pixi run --locked compare calibration
pixi run --locked raw report
```

The smoke test uses a single simulated panel in each of 25 settings. It produces no inference or article. The full depth-adjusted experiment uses 2,000 panels per setting and 199 reference draws per panel. It checkpoints every 20 panels by setting and seed, keyed to the inputs, code and lockfile. An interrupted calibration resumes from complete batches. The report requires the full calibration output.

Set `OGFG_CORES` to the allocated CPU count. Outside Slurm the default is one. Set `OGFG_CONVERT_WORKERS=2` for parallel conversion only with sufficient memory. With 12 or more cores the main and external analyses can run concurrently. The published analysis uses the primary and depth-adjusted recurrence variants. Archived exploratory variants and unreported simulation experiments are outside this workflow.
