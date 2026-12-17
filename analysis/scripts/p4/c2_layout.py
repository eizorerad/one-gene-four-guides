"""C2: the real Mixscale layout, read as DESIGN AND TECHNICAL KEYS ONLY, for the calibration to use.

In the preliminary checks, the planted rounds gave every gene six strata, while the series has 828 units in 30
strata (6 lines x 5 pathways) with 151 genes in at least two; the calibration must use the real availability
graph and its aggregation weights. This script records that graph.

**No response is read.** The per-guide table is loaded with `usecols` restricted to line, pathway, target,
Guide, guide_number, cells and median_log2_umi - which units exist, which guide is which spacer, and how many
cells at what sequencing depth each has. The knockdown columns (`kd`, `kd_se_guide`, `kd_informative`) and
every programme score are never opened. Cell counts and depth are technical properties of the capture that a
realistic generator needs; they are not C2's outcome, and their use is stated so that the protocol can review
it.

    python scripts/p4/c2_layout.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.run_record import RunRecord, save_csv, write_json

GUIDES = "results/runs/20261023T165524Z_ms_classw_prepare/units_index.csv"
MEMBERS = "results/runs/20261023T171421Z_ms_classw_membership/units_index.csv"
KEYS = ["line", "pathway", "target", "Guide", "guide_number", "cells", "median_log2_umi"]
SOURCES = ["scripts/p4/c2_layout.py", "src/ogfg/run_record.py"]


def main():
    with RunRecord("p4_c2_layout", [GUIDES, MEMBERS], SOURCES,
                   dict(usecols=KEYS, never_read=["kd", "kd_se_guide", "kd_informative", "any programme score"]),
                   seconds=600) as run:
        members = pd.read_csv(ROOT / MEMBERS, usecols=["line", "pathway", "target"])
        guides = pd.read_csv(ROOT / GUIDES, usecols=KEYS)
        guides["stratum"] = guides.line + "_" + guides.pathway
        members["stratum"] = members.line + "_" + members.pathway
        # restrict to the Class-W membership: the units C2 would analyse
        keep = guides.merge(members[["stratum", "target"]].drop_duplicates(), on=["stratum", "target"])
        assert len(members) == members[["stratum", "target"]].drop_duplicates().shape[0], "duplicate units"
        per_gene = keep.groupby("target").stratum.nunique()
        multi = per_gene[per_gene >= 2]
        layout = keep[keep.target.isin(multi.index)].sort_values(["target", "stratum", "guide_number"])
        # the same spacer must carry the same guide label in every stratum where its gene appears
        spacer_ok = bool((layout.groupby(["target", "guide_number"]).Guide.nunique() == 1).all())
        guides_per_unit = layout.groupby(["target", "stratum"]).size()
        pairs = sum(len(list(combinations(range(n), 2))) for n in multi.values)
        save_csv(run.dir / "layout.csv", layout[["target", "stratum", "line", "pathway", "Guide", "guide_number",
                                                  "cells", "median_log2_umi"]])
        summary = dict(units=int(len(members)), strata=int(members.stratum.nunique()),
                       genes=int(per_gene.size), genes_in_two_or_more=int(multi.size),
                       strata_per_gene=dict(sorted(multi.value_counts().astype(int).to_dict().items())),
                       guides_per_unit=dict(guides_per_unit.value_counts().astype(int).to_dict()),
                       stratum_pairs_total=int(pairs),
                       guide_label_consistent_across_strata=spacer_ok,
                       cells_per_guide=dict(zip(["min", "q25", "median", "q75", "max"],
                                                np.percentile(layout.cells, [0, 25, 50, 75, 100]).round(1).tolist())),
                       median_log2_umi=dict(zip(["min", "median", "max"],
                                                np.percentile(layout.median_log2_umi, [0, 50, 100]).round(3).tolist())))
        write_json(run.dir / "summary.json", summary)
        print(json.dumps(summary, indent=1), flush=True)
        run.finish(summary)


if __name__ == "__main__":
    main()
