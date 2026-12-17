# Analysis and data sources

## What can be reproduced here?

The [raw workflow](reproduction.md) rebuilds the analyses in the paper from the deposited single-cell counts and reference tracks. The short workflow reads saved outputs and runs on a laptop. The two workflows use separate output directories.

The historical modules and scripts come from the course project at revision `d45b0da3a7482e7e61ee536e1a4f4a5fd2172fc6`. The [portable entry points](../analysis/pipeline/) call the relevant statistical routines directly. Older scripts retain references to original cluster runs and protocol records for provenance. Use the Pixi tasks for execution.

## Resources

| Material | Source | Use |
| --- | --- | --- |
| Day-14 K562 CRISPRi | [Zenodo 21282294](https://doi.org/10.5281/zenodo.21282294) | Main 16-target panel |
| Additional captures | [Zenodo 20722064](https://doi.org/10.5281/zenodo.20722064) | Repeatability in K562 and A549 |
| External study | [Jiang et al.](https://doi.org/10.5281/zenodo.10520190) | 151 genes in multiple cell line and stimulus combinations |
| Hallmark gene sets | MSigDB 2025.1.Hs, [input inventory](../analysis/config/sources.tsv) | Fifty programme scores |
| Promoters | hg38, GENCODE v32, [input inventory](../analysis/config/sources.tsv) | Sequence matches near transcription starts |
| Chromatin | [K562 regulatory files](../analysis/config/regulatory_k562_sources.json), [CTCF experiments](../analysis/config/ctcf_sources_v1.json) | Guide footprints, signal and peaks |
| Software | [Pixi manifest](../pixi.toml), [lock](../pixi.lock), [original environment](../analysis/envs/environment.yml) | Article build, software tests and the historical R/Python analysis |

## Trace a result to a run

**Guide strength and CTCF.** The [guide-level table](../notebooks/data/guide_table.csv) contains log₂ ratios and guide-only standard errors. [guide_context.py](../analysis/src/ogfg/guide_context.py) implements the cell bootstrap and Cochran test. [Notebook 01.6 code](../analysis/scripts/nb01_6/code.py) defines the within-gene comparisons. [CTCF features](../analysis/scripts/ctcf/features.py) and [association tests](../analysis/scripts/ctcf/question_b.py) describe the five experiments. The two prespecified endpoints in the [test export](../source/data/ctcf_tests.csv) form one Holm family.

**COTL1.** [Notebook 01.6b](../analysis/scripts/nb01_6b/code.py) and [guide_response.py](../analysis/src/ogfg/guide_response.py) implement downsampling, depth matching, the rank test and multiplicity correction. The walkthrough reads log p-values from the [volcano export](../notebooks/data/volcano_COTL1.csv.gz), then joins genes to the [01.5 promoter table](../data/runs/20260927T202534Z_notebook01_5/promoter_sites_le3mm.csv). The earlier [promoter analysis](../analysis/scripts/nb01_5/code.py) used a different statistic for some comparisons. The article counts decreases using the 01.6b rank test.

**Day 14.** Compare the column `same` in [CRISPRi controls](../data/runs/20261017T175646Z_timecourse_K562_Day14_CRISPRi/part1.csv) and [mixed controls](../data/runs/20261017T175811Z_timecourse_K562_Day14_mock_mixed/part1.csv). The threshold is strictly greater than 0.75. Each file has 16 rows. The [capture script](../analysis/scripts/33_run_timecourse.py) holds the targeted CRISPRi cohort fixed and adds controls from the knockout library. [Notebook 12](../analysis/scripts/nb12/code.py) compares the captures. Pooling controls can introduce an offset shared across guides.

**Prediction.** [Guide transfer](../analysis/src/ogfg/guide_transfer.py) uses the [fixed budget](../analysis/config/guide_transfer_v1.yml). For each target, split and number of sources, average the [combination errors](../data/runs/20260909T151137Z_guide_transfer_v1/combination_summary.csv) over held-out guides and source choices. Subtract the one-guide result from the three-guide result. Compare with the [320 archived differences](../checks/paired_changes.csv). [Depth adjustment](../analysis/src/ogfg/depth_adjust.py) is a separate sensitivity analysis.

**External recurrence.** [Per-gene scores](../data/runs/20261024T052432Z_ms_recurrence/genes.csv) reproduce the mean for the primary variant. [Class statistics](../analysis/scripts/ms/classw_prepare.py) feed the [recurrence script](../analysis/scripts/ms/recurrence.py). The adjusted p-value in the article comes from the [saved randomisation results](../checks/recurrence_tests.csv). The separate [residual test](../analysis/scripts/p4/c2_real.py) produced the [simulation counts](../data/runs/20261029T070018Z_p4_c2_real/result.json), [omissions](../data/runs/20261029T070018Z_p4_c2_real/leave_out.csv) and [calibration checks](../data/runs/20261029T062108Z_p4_c2_admission_collect/rows.csv).

## Optional integration check

The three original ENCODE bigWig tracks total about 1.4 GiB. The [track manifest](../analysis/config/regulatory_k562_sources.json) gives URLs, sizes and checksums for ENCFF414OGC, ENCFF806YEZ and ENCFF849TDM. Set `OGFG_RAW` to the parent of `regulatory_k562/` or use `analysis/data/raw/`, then run `pixi run test` to compare those windows with the saved UCSC values. Without these large tracks that single integration test is skipped.
