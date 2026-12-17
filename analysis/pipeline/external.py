"""Rebuild the 30 Jiang strata and the design used to calibrate the recurrence test."""

from study import WORK, RAW, GMT, CORES, module
from ogfg import ms_strata as ms
from ogfg.external import gene_number
from ogfg.io import read_gmt
from ogfg.manifest import sha256_file
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

prep = module("ms/classw_prepare.py")
technical = module("p4/c2_nt_inputs.py")
PREPARE = WORK / technical.PREPARE
NPZ = WORK / "data/processed/mixscale_classw" / PREPARE.name
NT = WORK / "results/runs/20261027T104414Z_p4_c2_nt_inputs"
DESIGN = WORK / technical.LAYOUT


def one_pathway(pathway):
    hallmark = {k: set(v) for k, v in read_gmt(RAW / GMT).items()}
    parts = {
        line: ms.read_cells(WORK / ms.export_dir(line, pathway)) for line in ms.LINES
    }
    targets = sorted(set.union(*(set(frame.gene) for frame in parts.values())) - {"NT"})
    index, controls = [], []
    for line, meta in parts.items():
        units = ms.units(meta).rename(columns={"smallest": "min_guide"})
        units["gene_number"] = [gene_number(pathway, t, targets) for t in units.target]
        arrays, rows, nt = prep.stratum_arrays(line, pathway, hallmark, units)
        path = NPZ / f"{line}_{pathway}.npz"
        np.savez_compressed(path, **arrays)
        path.with_name(path.name + ".sha256").write_text(
            f"{sha256_file(path)}  {path.name}\n"
        )
        print(line, pathway, len(rows) // 3, "units", flush=True)
        index.extend(rows)
        controls.append(dict(line=line, pathway=pathway, **nt))
    return index, controls


def main():
    for d in [PREPARE, NPZ, NT, DESIGN]:
        d.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(CORES, len(ms.PATHWAYS))) as pool:
        result = list(pool.map(one_pathway, ms.PATHWAYS))
    index = pd.DataFrame([r for rows, _ in result for r in rows])
    nt = pd.DataFrame([r for _, rows in result for r in rows])
    index.to_csv(PREPARE / "units_index.csv", index=False)
    nt.to_csv(PREPARE / "strata_nt.csv", index=False)
    index["stratum"] = index.line + "_" + index.pathway
    layout = index.loc[
        index.groupby("target").stratum.transform("nunique") >= 2,
        [
            "target",
            "stratum",
            "line",
            "pathway",
            "Guide",
            "guide_number",
            "cells",
            "median_log2_umi",
        ],
    ].sort_values(["target", "stratum", "guide_number"])
    if (len(index), layout.target.nunique(), len(nt)) != (
        828 * 3,
        151,
        30,
    ) or layout.groupby(["target", "guide_number"]).Guide.nunique().max() != 1:
        raise ValueError("Unexpected guide membership")
    layout.to_csv(DESIGN / "layout.csv", index=False)
    hallmark = {k: set(v) for k, v in read_gmt(RAW / GMT).items()}
    nt["stratum"] = nt.line + "_" + nt.pathway
    nt = nt.sort_values("stratum")
    arrays, summary, guides = {}, [], []
    for k, s in enumerate(nt.itertuples()):
        a, summ, rows = technical.stratum(
            s.line, s.pathway, hallmark, layout[layout.stratum == s.stratum]
        )
        if any(summ[key] != getattr(s, key) for key in ["calibration", "construction"]):
            raise ValueError(f"Control split differs in {s.stratum}")
        arrays.update({f"s{k}_{key}": value for key, value in a.items()})
        summary.append(summ)
        guides.extend(rows)
    arrays["strata"] = nt.stratum.to_numpy(dtype=str)
    np.savez_compressed(NT / "nt_inputs.npz", **arrays)
    pd.DataFrame(summary).to_csv(NT / "strata.csv", index=False)
    pd.DataFrame(guides).to_csv(NT / "guide_depth.csv", index=False)


if __name__ == "__main__":
    main()
