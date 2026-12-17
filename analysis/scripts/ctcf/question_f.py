#!/usr/bin/env python3
"""CTCF task, question F: is CTCF at a guide's predicted off-target promoter related to whether that gene moves?

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_f.py      # inside a Slurm job (question_f.sbatch)

**Descriptive only.** Decision 300 Amendment 2 §7: rates by mismatch class x CTCF with target-clustered intervals and
**no p-values** — guide-gene pairs inside a target and a guide are not independent, and this question exists to feed
`agent/offfree`, not to duplicate its models.

Each (guide, gene) pair with a predicted promoter site in notebook 01.8's scan is read out from the recomputed panels:
is that gene decreased in that guide's own panel (q < 0.05, z < 0)? Against it stand the gene's CTCF annotations from
the feature run: a CTCF-bound promoter at support >= 2, the consensus promoter signal, and whether the predicted site
itself falls inside a CTCF region. Intervals are a cluster bootstrap over the 16 targets (the unit the project treats
as independent), reported as percentile intervals of the rate.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ctcf_features as cf
from ogfg.run_record import RunRecord, write_json

PANELS = "results/runs/20261029T190142Z_ct_panels"
ATLAS = "results/runs/20261021T204823Z_notebook01_8"
SEED = 20260908
Q = 0.05
BOOT = 2000


def latest_features() -> str:
    candidates = sorted(p for p in (ROOT / "results/runs").glob("*_ct_features")
                        if (p / "consensus_ctcf_regions_ge2.csv.gz").exists())
    return str(candidates[-1].relative_to(ROOT))


FEATURES = latest_features()


def cluster_bootstrap(frame: pd.DataFrame, column: str, clusters: str, n: int, seed) -> tuple[float, float]:
    """Percentile interval of a rate, resampling whole targets."""
    rng = np.random.default_rng(seed)
    groups = [g[column].to_numpy() for _, g in frame.groupby(clusters)]
    if not groups:
        return (float("nan"), float("nan"))
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        pooled = np.concatenate([groups[i] for i in pick])
        draws.append(pooled.mean() if len(pooled) else np.nan)
    return (float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975)))


def main():
    bulk = json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
    inputs = [f"{PANELS}/readme.json", f"{PANELS}/panel_index.csv", f"{bulk}/n_matched.npz",
              f"{ATLAS}/promoter_sites.csv", f"{FEATURES}/universe_promoter_ctcf.csv.gz",
              f"{FEATURES}/consensus_ctcf_regions_ge2.csv.gz"]
    sources = ["scripts/ctcf/question_f.py", "src/ogfg/ctcf_features.py", "src/ogfg/run_record.py",
               "src/ogfg/manifest.py"]
    with RunRecord("ct_f", inputs, sources, dict(q=Q, bootstrap=BOOT, seed=SEED, features_run=FEATURES,
                                                 atlas_run=ATLAS, reporting="descriptive rates, no p-values",
                                                 decision="docs/decisions/300-ctcf-plan.md"), seconds=3600) as run:
        panel_index = pd.read_csv(ROOT / PANELS / "panel_index.csv")
        with np.load(ROOT / bulk / "n_matched.npz", allow_pickle=True) as z:
            names = np.array(z["genes"])
            log10q, zz = z["log10q"], z["z"]
        position = {n: i for i, n in enumerate(names)}
        row_of = {(r.target, r.panel): i for i, r in panel_index.iterrows()}

        sites = pd.read_csv(ROOT / ATLAS / "promoter_sites.csv")
        sites = sites.loc[sites.matrix_gene.notna() & ~sites.is_target]
        sites["guide"] = sites.guide_id.str.split("_").str[0]          # the target the guide belongs to
        promoters = pd.read_csv(ROOT / FEATURES / "universe_promoter_ctcf.csv.gz").set_index("gene")
        regions = pd.read_csv(ROOT / FEATURES / "consensus_ctcf_regions_ge2.csv.gz")

        # one row per (guide, gene): the best (fewest-mismatch) predicted site, and whether the gene moved down
        best = (sites.sort_values("mismatches").groupby(["guide_id", "matrix_gene"], as_index=False).first())
        rows = []
        for r in best.itertuples():
            target = r.guide_id.split("_")[0]
            gene = r.matrix_gene
            if gene not in position or gene not in promoters.index:
                continue
            rows.append(dict(guide_id=r.guide_id, target=target, gene=gene, mismatches=int(r.mismatches),
                             pam_class=r.pam_class, site_chrom=r.chrom, site_start=int(r.site_start)))
        pairs = pd.DataFrame(rows)
        # attach the guide letter from the feature table, which carries both id and letter
        letters = pd.read_csv(ROOT / FEATURES / "guide_ctcf_features.csv")[["guide_id", "guide", "gene"]]
        letters = letters.rename(columns={"gene": "target"})
        pairs = pairs.merge(letters, on=["guide_id", "target"], how="inner")

        moved, zvals = [], []
        for r in pairs.itertuples():
            i = row_of[(r.target, r.guide)]
            j = position[r.gene]
            moved.append(bool(log10q[i, j] < np.log10(Q) and zz[i, j] < 0))
            zvals.append(float(zz[i, j]))
        pairs["decreased"] = moved
        pairs["z"] = zvals
        pairs["site_class"] = np.where(pairs.mismatches <= 2, "0-2", np.where(pairs.mismatches == 3, "3", "4"))
        ann = promoters.loc[pairs.gene]
        pairs["ctcf_bound_promoter"] = ann.ctcf_bound_ge2.to_numpy()
        pairs["promoter_ctcf_log2fc"] = ann.ctcf_log2fc_consensus_500.to_numpy()
        pairs["promoter_dnase"] = ann.dnase_500.to_numpy()
        pairs["site_in_ctcf_region"] = cf.any_overlap(pairs.site_chrom, pairs.site_start - 1,
                                                      pairs.site_start + 22, regions)
        print(f"{len(pairs):,} (guide, gene) pairs with a predicted promoter site; "
              f"{int(pairs.decreased.sum())} decreased at q < {Q}", flush=True)

        out_rows = []
        for cls, sub in pairs.groupby("site_class"):
            for label, mask in [("CTCF-bound promoter", sub.ctcf_bound_promoter),
                                ("promoter not CTCF-bound", ~sub.ctcf_bound_promoter),
                                ("site inside a CTCF region", sub.site_in_ctcf_region),
                                ("site outside CTCF regions", ~sub.site_in_ctcf_region)]:
                part = sub.loc[mask.to_numpy()]
                low, high = cluster_bootstrap(part, "decreased", "target", BOOT,
                                              np.random.SeedSequence([SEED, 300, 11]))
                out_rows.append(dict(site_class=cls, stratum=label, pairs=len(part),
                                     targets=int(part.target.nunique()), decreased=int(part.decreased.sum()),
                                     rate=float(part.decreased.mean()) if len(part) else np.nan,
                                     ci_low=low, ci_high=high))
        table = pd.DataFrame(out_rows)
        print(table.to_string(index=False), flush=True)

        pairs.to_csv(run.dir / "f_pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        table.to_csv(run.dir / "f_rates.csv", index=False)
        write_json(run.dir / "f_result.json", dict(
            reporting="descriptive rates with target-clustered intervals; no p-values (Amendment 2 §7)",
            pairs=int(len(pairs)), decreased=int(pairs.decreased.sum()),
            ctcf_bound_share=float(pairs.ctcf_bound_promoter.mean()),
            sites_inside_ctcf_regions=int(pairs.site_in_ctcf_region.sum()),
            feeds="agent/offfree; this run models nothing and duplicates none of its work"))
        run.finish(dict(pairs=int(len(pairs))))


if __name__ == "__main__":
    main()
