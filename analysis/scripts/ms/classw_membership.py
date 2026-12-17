"""Mixscale series, Class W common-membership caches (protocol mixscale-series-v1 §4.2 sensitivity and §7.4 (ii); runs
only after the freeze). For the comparison of two strata on the **intersection of their measurable Hallmark members**
per programme, programme scores must be rebuilt from gene-level quantities. Per stratum (primary representation,
y = log1p CP10k with the all-gene total): the Hallmark member genes present in the matrix, their detection fraction in
calibration NT, the calibration-NT cells' y on those genes (float32), and, per eligible unit (each guide >= 100 cells),
the guide-level mean y per gene, the construction-NT mean y per gene and the guide counts. One `allow_pickle=False` NPZ
per stratum in `data/processed/mixscale_classw_membership/<run_id>/` (Lustre) with `.sha256` siblings.

    python scripts/ms/classw_membership.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar
from ogfg import ms_strata as ms
from ogfg import mx_capture as cap
from ogfg.io import read_gmt
from ogfg.manifest import sha256_file
from ogfg.mx_measure import guide_number_of
from ogfg.run_record import RunRecord, save_csv, verify_manifest

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
PROTOCOL = "docs/protocol/mixscale-series-v1.md"
CONFIG = "config/mixscale_series_v1.yml"
DECISION = "docs/decisions/100-mixscale-series-protocol.md"
AUDIT = "results/runs/20261023T142046Z_ms_audit"
MIN_CELLS = 100
SOURCES = ["scripts/ms/classw_membership.py", "src/ogfg/ms_strata.py", "src/ogfg/mx_capture.py",
           "src/ogfg/alt_representation.py", "src/ogfg/io.py", "src/ogfg/run_record.py", "src/ogfg/manifest.py",
           PROTOCOL, CONFIG, DECISION]


def stratum_arrays(line, pathway, hallmark, audit_units):
    folder = ROOT / ms.export_dir(line, pathway)
    meta, symbols, X, _ = ms.load_stratum(folder, hallmark)          # Hallmark member genes only
    rep = cap.representation(meta, symbols, X, hallmark)
    Y = rep["Y"]                                                    # cells x genes, float32 log1p CP10k
    cal, con = rep["cal"], rep["con"]
    arrays = dict(genes=np.asarray(symbols, dtype=str),
                  detection_cal=np.asarray(X[cal].getnnz(axis=0)).ravel() / len(cal),
                  y_cal=Y[cal].toarray().astype(np.float32), mean_con=np.asarray(Y[con].mean(axis=0)).ravel())
    units = audit_units.set_index("target")
    eligible = sorted(units.index[units.n_guides.eq(3) & units.min_guide.ge(MIN_CELLS)])
    index = []
    for k, target in enumerate(eligible):
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique(), key=guide_number_of)
        rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
        arrays[f"u{k}_means"] = np.stack([np.asarray(Y[r].mean(axis=0)).ravel() for r in rows])
        arrays[f"u{k}_counts"] = np.array([len(r) for r in rows])
        index.append(dict(line=line, pathway=pathway, unit=k, target=target, guides=";".join(ids)))
    return arrays, index


def main():
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    verify_manifest(ROOT / AUDIT / "manifest.json")
    strata = pd.read_csv(ROOT / AUDIT / "strata.csv")
    audit_units = pd.read_csv(ROOT / AUDIT / "units.csv")
    keep = [tuple(x) for x in strata.loc[strata.integrity_passed.astype(bool), ["line", "pathway"]].itertuples(index=False)]
    inputs = [f"{AUDIT}/manifest.json", f"{AUDIT}/strata.csv", f"{AUDIT}/units.csv", GMT]
    inputs += [str(ms.export_dir(l, p) / f) for l, p in keep for f in ms.EXPORT_FILES]
    with RunRecord("ms_classw_membership", inputs, SOURCES, dict(audit=AUDIT, min_cells=MIN_CELLS, strata=len(keep)),
                   seconds=4 * 3600) as run:
        audit_hash = json.loads((ROOT / AUDIT / "manifest.json").read_text())["inputs_before"]
        for p in inputs:
            if p in audit_hash and run.record["inputs_before"][p] != audit_hash[p]:
                raise ValueError(f"export changed since the audit: {p}")
        out_dir = ROOT / "data/processed/mixscale_classw_membership" / run.dir.name
        out_dir.mkdir(parents=True, exist_ok=False)
        index, external = [], []
        for line, pathway in keep:
            print(line, pathway, flush=True)
            arrays, idx = stratum_arrays(line, pathway, hallmark,
                                         audit_units[(audit_units.line == line) & (audit_units.pathway == pathway)])
            path = out_dir / f"{line}_{pathway}.npz"
            np.savez_compressed(path, **arrays)
            check = np.load(path, allow_pickle=False)
            assert all(np.array_equal(check[k], v, equal_nan=v.dtype.kind in "fc") for k, v in arrays.items())
            path.with_name(path.name + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
            external.append(str(path.relative_to(ROOT)))
            index += idx
        save_csv(run.dir / "units_index.csv", pd.DataFrame(index))
        run.finish(dict(cache_dir=str(out_dir.relative_to(ROOT))), external)


if __name__ == "__main__":
    main()
