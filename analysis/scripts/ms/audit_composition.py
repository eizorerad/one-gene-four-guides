"""Mixscale series, stage 0 addendum: composition diagnostics from the audit's count tables (consultation 101, point 3),
before any response vector. Reads only cell counts of run `20261023T142046Z_ms_audit`.

1. Guide x sublibrary independence per stratum (guides with >= 100 cells): chi-square / dof and p.
2. Over-dispersion of each guide's replicate-2 share around the stratum's NT share: z = (share - NT share) /
   sqrt(q (1 - q) / n), q the NT share (strata with both replicates).
3. Does a guide's replicate composition recur with its spacer? Within gene x stratum, the guides' replicate-2 shares
   are centred; for every pair of strata of a gene (three guides each with >= 100 cells) the Pearson correlation of the
   centred triples; means by pair class (same line / same pathway / both different), with the SD of the mean.

    python scripts/ms/audit_composition.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

AUDIT = "results/runs/20261023T142046Z_ms_audit"
SOURCES = ["scripts/ms/audit_composition.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py"]


def main():
    verify_manifest(ROOT / AUDIT / "manifest.json")
    inputs = [f"{AUDIT}/manifest.json", f"{AUDIT}/guides.csv", f"{AUDIT}/guide_sublibrary.csv.gz", f"{AUDIT}/strata.csv"]
    with RunRecord("ms_audit_composition", inputs, SOURCES, dict(audit=AUDIT, min_cells=100)) as run:
        sl = pd.read_csv(ROOT / AUDIT / "guide_sublibrary.csv.gz")
        g = pd.read_csv(ROOT / AUDIT / "guides.csv")
        strata = pd.read_csv(ROOT / AUDIT / "strata.csv")
        rows = []
        for (line, pw), d in sl.groupby(["line", "pathway"]):
            tab = d.pivot_table(index="Guide", columns="orig.ident", values="cells", fill_value=0)
            tab = tab[tab.sum(axis=1) >= 100]
            chi2, p, dof, _ = stats.chi2_contingency(tab.to_numpy())
            rows.append(dict(line=line, pathway=pw, guides=len(tab), sublibraries=tab.shape[1], chi2=chi2, dof=dof,
                             chi2_over_dof=chi2 / dof, p=p))
        sublib = pd.DataFrame(rows)
        q = strata.set_index(["line", "pathway"]).nt_rep2_share
        g = g[g.cells >= 100].copy()
        g["share"] = g.cells_rep2 / g.cells
        g["nt_share"] = [q[(l, p)] for l, p in zip(g.line, g.pathway)]
        both = (g.nt_share > 0) & (g.nt_share < 1)
        g.loc[both, "share_z"] = (g.share - g.nt_share)[both] / np.sqrt(g.nt_share * (1 - g.nt_share) / g.cells)[both]
        g["key"] = g.line + "_" + g.pathway
        g["share_c"] = g.share - g.groupby(["key", "target"]).share.transform("mean")
        g = g[g.groupby(["key", "target"]).Guide.transform("size").eq(3) & both]
        pairs = []
        for gene, d in g.groupby("target"):
            for a, b in combinations(sorted(d.key.unique()), 2):
                x = d[d.key == a].set_index("Guide").share_c
                y = d[d.key == b].set_index("Guide").share_c
                x, y = x.align(y, join="inner")
                if len(x) == 3 and x.std() > 0 and y.std() > 0:
                    pairs.append(dict(target=gene, a=a, b=b, r=float(np.corrcoef(x, y)[0, 1]),
                                      pair_class=("same line" if a.split("_")[0] == b.split("_")[0] else
                                                  "same pathway" if a.split("_")[1] == b.split("_")[1] else "both different")))
        pairs = pd.DataFrame(pairs)
        recur = pairs.groupby("pair_class").r.agg(pairs="size", mean="mean", sd="std").reset_index()
        recur["sd_of_mean"] = recur["sd"] / np.sqrt(recur.pairs)
        summary = dict(sublibrary_chi2_over_dof_median=float(sublib.chi2_over_dof.median()),
                       sublibrary_strata_p_below_0_001=sublib.loc[sublib.p < 1e-3, ["line", "pathway"]].apply("_".join, axis=1).tolist(),
                       share_z_sd=float(g.share_z.std(ddof=1)), share_z_abs_gt3=float((g.share_z.abs() > 3).mean()),
                       guides=int(g.share_z.notna().sum()),
                       recurrence_all=dict(pairs=len(pairs), mean=float(pairs.r.mean()),
                                           sd_of_mean=float(pairs.r.std(ddof=1) / np.sqrt(len(pairs)))))
        save_csv(run.dir / "guide_sublibrary_independence.csv", sublib)
        save_csv(run.dir / "replicate_share_guides.csv", g[["line", "pathway", "target", "Guide", "cells", "share", "nt_share", "share_z", "share_c"]])
        save_csv(run.dir / "replicate_share_recurrence_pairs.csv", pairs)
        save_csv(run.dir / "replicate_share_recurrence.csv", recur)
        write_json(run.dir / "summary.json", summary)
        print(summary, recur.to_string(index=False), sep="\n")
        run.finish()


if __name__ == "__main__":
    main()
