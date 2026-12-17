"""C2 envelope calibration, step 0 (consultation 209, both advisors): before any outer replicate, the new data path and
the historical procedure must reproduce the historical panel exactly.

From the raw K562 Day-14 data: `p4_k562_envelope.prepare_with_controls` (prepare_data plus the NT cells), then
`common_direction.run_target` and `compare_models` for the 16 targets with the panel's own settings and seeds, then
`verdicts`. Checked against run `20260909T125657Z_panel_v1`: every column of `comparison.csv` and `panel_summary.csv`
(statuses exactly; numbers to 1e-10), the control scales and pool means of `control_scales.csv`, the NT cells' pool means
against the target's own `cal` / `build` / `eval`, and the claim's calls - V2 for CTBP1, MPG and PDHA1, V2* for CTBP1 and
PDHA1. This recomputes an already reported, historical procedure; it computes no new C2 statistic.

    MS_WORKERS=4 python scripts/p4/c2_envelope_reproduce.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import common_direction as cd
from ogfg import p4_k562_envelope as env
from ogfg.io import load_yaml
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

PANEL = "results/runs/20260909T125657Z_panel_v1"
CONFIG = "config/panel_common_direction_v1.yml"
K562 = "data/interim/K562_Day14_CRISPRi"
INPUTS = [f"{PANEL}/manifest.json", f"{PANEL}/comparison.csv", f"{PANEL}/panel_summary.csv", f"{PANEL}/control_scales.csv",
          CONFIG, "config/cohort.yml", "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"] + \
         [f"{K562}/{n}" for n in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
                                  "counts_csc_x.int32.bin")]
SOURCES = ["scripts/p4/c2_envelope_reproduce.py", "src/ogfg/p4_k562_envelope.py", "src/ogfg/common_direction.py",
           "src/ogfg/io.py", "src/ogfg/run_record.py"]
WORKERS = int(os.environ.get("MS_WORKERS", "1"))
DATA = CFG = None


def one_target(target):
    tables, _ = cd.run_target(DATA[target], CFG)
    comparison, summary = cd.compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])
    return comparison, summary


def frames_equal(new, old, keys, name):
    new = new.sort_values(keys).reset_index(drop=True)
    old = old.sort_values(keys).reset_index(drop=True)
    assert list(new.columns) == list(old.columns), f"{name}: columns differ"
    assert len(new) == len(old), f"{name}: {len(new)} rows against {len(old)}"
    worst = 0.0
    for c in new.columns:
        if new[c].dtype.kind in "fc" or old[c].dtype.kind in "fc":
            a, b = new[c].to_numpy(float), old[c].to_numpy(float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}.{c}: NaN pattern differs"
            ok = ~np.isnan(a)
            err = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
            assert err < 1e-10, f"{name}.{c}: max abs difference {err}"
            worst = max(worst, err)
        else:
            assert (new[c].astype(str) == old[c].astype(str)).all(), f"{name}.{c}: values differ"
    return worst


def main():
    global DATA, CFG
    verify_manifest(ROOT / PANEL / "manifest.json")
    spec = load_yaml(ROOT / CONFIG)
    CFG = cd.Settings(**spec["settings"])
    with RunRecord("p4_c2_envelope_reproduce", INPUTS, SOURCES, dict(panel=PANEL, settings=spec["settings"],
                   targets=spec["targets"]), seconds=3 * 3600) as run:
        t0 = time.time()
        DATA, tables, audit = env.prepare_with_controls(ROOT, spec["targets"], CFG)
        scales = pd.read_csv(ROOT / PANEL / "control_scales.csv")
        nt_rows, worst_scale = [], 0.0
        for t, d in DATA.items():
            s = scales.loc[scales.target == t].set_index("programme").loc[list(d["names"])]
            assert np.allclose(d["scale"], s.scale, rtol=1e-6, atol=0), f"{t}: scale"
            for key, col in (("cal", "calibration"), ("build", "construction"), ("eval", "evaluation")):
                worst_scale = max(worst_scale, float(np.max(np.abs(d[key] - s[col].to_numpy()))))
            for pool, key in (("cal", "cal"), ("con", "build"), ("eva", "eval")):
                gap = float(np.max(np.abs(d["nt"][pool]["z"].mean(axis=0) - d[key])))
                nt_rows.append(dict(target=t, pool=pool, cells=len(d["nt"][pool]["z"]),
                                    control_guides=len(set(d["nt"][pool]["guide"])), mean_gap=gap))
                assert gap < 1e-10, f"{t}/{pool}: NT mean differs from the target's control mean by {gap}"
        assert worst_scale < 1e-10, f"control means differ from control_scales.csv by {worst_scale}"
        print(f"prepared {len(DATA)} targets in {time.time() - t0:.0f}s", flush=True)
        with ProcessPoolExecutor(WORKERS) as pool:
            out = list(pool.map(one_target, spec["targets"]))
        comparison = pd.concat([c for c, _ in out], ignore_index=True)
        summary = pd.concat([s for _, s in out], ignore_index=True)
        e1 = frames_equal(comparison, pd.read_csv(ROOT / PANEL / "comparison.csv"), ["target", "split", "scenario"],
                          "comparison")
        e2 = frames_equal(summary, pd.read_csv(ROOT / PANEL / "panel_summary.csv"), ["target", "scenario"], "summary")
        v = env.verdicts(comparison, summary)
        raw, qual = sorted(v.target[v.V2]), sorted(v.target[v.V2_star])
        assert raw == ["CTBP1", "MPG", "PDHA1"] and qual == ["CTBP1", "PDHA1"], (raw, qual)
        save_csv(run.dir / "verdicts.csv", v)
        save_csv(run.dir / "nt_pools.csv", pd.DataFrame(nt_rows))
        result = dict(comparison_max_abs_diff=e1, summary_max_abs_diff=e2, control_mean_max_abs_diff=worst_scale,
                      V2=raw, V2_star=qual, n_raw=len(raw), n_qualified=len(qual), seconds=time.time() - t0)
        write_json(run.dir / "reproduction.json", result)
        run.finish(result)


if __name__ == "__main__":
    main()
