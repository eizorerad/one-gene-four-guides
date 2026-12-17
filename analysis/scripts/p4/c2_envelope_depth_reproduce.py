"""C2 envelope calibration, the depth-adjusted gate (decision 207; design v2 §4, §6): before any depth-adjusted outer
replicate, the new depth data path (`p4_k562_envelope_depth.prepare_depth_with_controls`) and the unchanged historical
procedure must reproduce the adjusted panel of run `20261017T180412Z_depth_adjusted_transfer_v1` exactly: every column
of its adjusted `comparison.csv.gz` rows (statuses exactly, numbers to 1e-10), and the claim's adjusted calls - V2 for
CTBP1, PDHA1, SH3KBP1 and STK24 (N_raw = 4), V2* for none (N_q = 0) - against its `verdicts.csv`; the NT cells' pool
means equal each target's control means. This recomputes an already reported historical procedure; no new C2 statistic.

    MS_WORKERS=4 python scripts/p4/c2_envelope_depth_reproduce.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import common_direction as cd
from ogfg import p4_k562_envelope as env
from ogfg import p4_k562_envelope_depth as envd
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

_spec = importlib.util.spec_from_file_location("repro", ROOT / "scripts/p4/c2_envelope_reproduce.py")
repro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(repro)

DEPTH = "results/runs/20261017T180412Z_depth_adjusted_transfer_v1"
K562 = "data/interim/K562_Day14_CRISPRi"
INPUTS = [f"{DEPTH}/manifest.json", f"{DEPTH}/comparison.csv.gz", f"{DEPTH}/verdicts.csv", "config/cohort.yml",
          "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"] + \
         [f"{K562}/{n}" for n in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
                                  "counts_csc_x.int32.bin")]
SOURCES = ["scripts/p4/c2_envelope_depth_reproduce.py", "scripts/p4/c2_envelope_reproduce.py",
           "src/ogfg/p4_k562_envelope_depth.py", "src/ogfg/p4_k562_envelope.py", "src/ogfg/common_direction.py",
           "src/ogfg/alt_representation.py", "src/ogfg/depth_adjust.py", "src/ogfg/io.py", "src/ogfg/run_record.py"]
CFG = cd.Settings(seed=20260908, construction=60, reference=60, repeats=100, fit_fraction=0.4, splits=20,
                  simulations=250, scenarios=("fitted", "original_norms", "zero"))
WORKERS = int(os.environ.get("MS_WORKERS", "1"))
DATA = None


def one_target(target):
    tables, _ = cd.run_target(DATA[target], CFG)
    return cd.compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])


def main():
    global DATA
    verify_manifest(ROOT / DEPTH / "manifest.json")
    with RunRecord("p4_c2_envelope_depth_reproduce", INPUTS, SOURCES, dict(depth_run=DEPTH, settings=str(CFG)),
                   seconds=3 * 3600) as run:
        t0 = time.time()
        DATA, panel = envd.prepare_depth_with_controls(ROOT)
        nt_rows = []
        for t, d in DATA.items():
            for pool, key in (("cal", "cal"), ("con", "build"), ("eva", "eval")):
                gap = float(np.max(np.abs(d["nt"][pool]["z"].mean(axis=0) - d[key])))
                assert gap < 1e-10, f"{t}/{pool}: {gap}"
                nt_rows.append(dict(target=t, pool=pool, cells=len(d["nt"][pool]["z"]), mean_gap=gap))
        with ProcessPoolExecutor(WORKERS) as pool:
            out = list(pool.map(one_target, panel))
        comparison = pd.concat([c for c, _ in out], ignore_index=True)
        summary = pd.concat([s for _, s in out], ignore_index=True)
        old = pd.read_csv(ROOT / DEPTH / "comparison.csv.gz")
        old = old[old.variant == "adjusted"].drop(columns="variant")
        worst = repro.frames_equal(comparison[old.columns], old, ["target", "split", "scenario"], "adjusted comparison")
        v = env.verdicts(comparison, summary)
        hist = pd.read_csv(ROOT / DEPTH / "verdicts.csv")
        hist = hist[hist.variant == "adjusted"].set_index("target")
        mine = v.set_index("target")
        for t in panel:
            assert int(mine.loc[t, "envelope"]) == int(hist.loc[t, "envelope"]), t
            assert bool(mine.loc[t, "V2"]) == bool(hist.loc[t, "V2"]) and bool(mine.loc[t, "V2_star"]) == bool(hist.loc[t, "V2_star"]), t
            assert abs(mine.loc[t, "same_gap"] - hist.loc[t, "same_gap_median"]) < 1e-10, t
        raw, qual = sorted(v.target[v.V2]), sorted(v.target[v.V2_star])
        assert raw == ["CTBP1", "PDHA1", "SH3KBP1", "STK24"] and qual == [], (raw, qual)
        save_csv(run.dir / "verdicts.csv", v)
        save_csv(run.dir / "nt_pools.csv", pd.DataFrame(nt_rows))
        result = dict(comparison_max_abs_diff=worst, V2=raw, V2_star=qual, n_raw=len(raw), n_qualified=len(qual),
                      seconds=time.time() - t0)
        write_json(run.dir / "reproduction.json", result)
        run.finish(result)


if __name__ == "__main__":
    main()
