"""Mixscale series, ms01 worked example (protocol mixscale-series-v1 §5 row ms01, §8: the gene FOS, chosen by rule from
counts): its Hallmark map, resamples and curves in K562 TNFA at 60 + 120, and — descriptive — its map in every stratum
admitted at 60 + 120 where it is available.

- map: per guide, the mean programme z of all its cells minus the construction-NT mean, and its SE (as notebook 01 /
  mx01); in every listed stratum, each on its own representation;
- K562 TNFA: `same` / `other` per repeat at 60 + 120 (seeds keyed to gene_number and guide_number), the 3 x 3 mean
  distance matrix, and notebook 01's curves (build N in {12, 30, 60, 120} against the 60-cell reference; `same`,
  `other`, the pool of the two other guides at N / 2; cosine and RMSE; `mx_measure.curves_numbered`).

    python scripts/ms/ms01_worked.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ms_strata as ms
from ogfg import mx_capture as cap
from ogfg import mx_measure as mm
from ogfg.io import load_yaml, read_gmt
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
PROTOCOL = "docs/protocol/mixscale-series-v1.md"
CONFIG = "config/mixscale_series_v1.yml"
DECISION = "docs/decisions/100-mixscale-series-protocol.md"
AUDIT = "results/runs/20261023T142046Z_ms_audit"
GENE, PRIMARY = "FOS", ("K562", "TNFA")
GRID = [12, 30, 60, 120]
SOURCES = ["scripts/ms/ms01_worked.py", "src/ogfg/ms_strata.py", "src/ogfg/mx_capture.py", "src/ogfg/mx_measure.py",
           "src/ogfg/alt_representation.py", "src/ogfg/io.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py",
           PROTOCOL, CONFIG, DECISION]


def main():
    cfg = load_yaml(ROOT / CONFIG)
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    verify_manifest(ROOT / AUDIT / "manifest.json")
    units = pd.read_csv(ROOT / AUDIT / "units.csv")
    strata = pd.read_csv(ROOT / AUDIT / "strata.csv").set_index(["line", "pathway"])
    rows = units[(units.target == GENE) & units.available_B120 & units.stratum_admitted_B120]
    listed = [(r.line, r.pathway) for r in rows.itertuples()]
    assert PRIMARY in listed, listed
    inputs = [f"{AUDIT}/manifest.json", f"{AUDIT}/units.csv", f"{AUDIT}/strata.csv", GMT]
    inputs += [str(ms.export_dir(l, p) / f) for l, p in listed for f in ms.EXPORT_FILES]
    n_ref, n_main = ms.BUDGETS["B120"]
    with RunRecord("ms_ms01_worked", inputs, SOURCES, dict(gene=GENE, primary=PRIMARY, strata=listed, grid=GRID,
                   budget="60 + 120"), seconds=3600) as run:
        maps, ses, info = [], [], []
        for line, pathway in listed:
            folder = ROOT / ms.export_dir(line, pathway)
            meta, symbols, X, _ = ms.load_stratum(folder, hallmark, extra_genes=[GENE])
            rep = cap.representation(meta, symbols, X, hallmark)
            z, names = cap.scores(rep, symbols, GENE, meta)
            ids = sorted(meta.loc[meta.target == GENE, "Guide"].unique(), key=mm.guide_number_of)
            d = cap.unit(meta, z, names, rep, GENE, ids)
            for g, grp in zip(ids, d["groups"]):
                maps.append(pd.DataFrame(dict(line=line, pathway=pathway, Guide=g, programme=names,
                                              z=grp.mean(axis=0) - d["build"],
                                              se=grp.std(axis=0, ddof=1) / np.sqrt(len(grp)))))
                info.append(dict(line=line, pathway=pathway, Guide=g, cells=len(grp)))
            if (line, pathway) == PRIMARY:
                number = int(units.set_index(["line", "pathway", "target"]).loc[(line, pathway, GENE), "gene_number"])
                numbers = [mm.guide_number_of(g) for g in ids]
                p1 = mm.part1_measure_numbered(d, number, numbers, n_main=n_main, n_ref=n_ref, repeats=cfg["repeats"],
                                               seed=cfg["seed"])
                save_csv(run.dir / "repeats.csv", pd.DataFrame(dict(repeat=np.arange(cfg["repeats"]),
                                                                    same=p1["same_repeats"], other=p1["other_repeats"])))
                save_csv(run.dir / "distance.csv", pd.DataFrame(p1["distance"], index=ids, columns=ids)
                         .reset_index(names="build_guide"))
                curves = mm.curves_numbered(d, number, numbers, GRID, n_ref=n_ref, repeats=cfg["repeats"], seed=cfg["seed"])
                save_csv(run.dir / "curves.csv", pd.DataFrame(curves))
                write_json(run.dir / "primary.json", dict(gene=GENE, line=line, pathway=pathway, gene_number=number,
                                                          guides=ids, same=p1["same"], other=p1["other"], E=p1["E"],
                                                          same_guides=list(map(float, p1["same_guides"])),
                                                          programmes=len(names)))
        save_csv(run.dir / "maps.csv", pd.concat(maps, ignore_index=True))
        save_csv(run.dir / "guides.csv", pd.DataFrame(info))
        run.finish()


if __name__ == "__main__":
    main()
