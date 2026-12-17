"""C2's NT-only technical inputs (decision 206), read for the admission world's truth parameters.

Per stratum: the calibration-NT cells' programme z (computed on those rows alone - set means are row-wise, so this equals
the calibration rows of the series' computation), the per-programme depth slope on centred log2 UMI and the OAS
covariances with and without that residualisation; the log2 UMI of the calibration and construction pools; per guide
of each C2 unit the mean log2 UMI offset from the calibration mean. **No programme score of a targeted, construction or
evaluation cell is computed**, no knockdown quantity is read, and no Class-W NPZ is opened.

    python scripts/p4/c2_nt_inputs.py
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
from ogfg import alt_representation as ar
from ogfg import ms_strata as ms
from ogfg.depth_adjust import residualise
from ogfg.io import read_gmt
from ogfg.manifest import sha256_file
from ogfg.ms_recurrence import oas_covariance
from ogfg.run_record import RunRecord, save_csv, verify_manifest

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
PREPARE = "results/runs/20261023T165524Z_ms_classw_prepare"
LAYOUT = "results/runs/20261026T111415Z_p4_c2_layout"
DECISION = "docs/decisions/206-c2-nt-technical-inputs.md"
SOURCES = ["scripts/p4/c2_nt_inputs.py", "src/ogfg/alt_representation.py", "src/ogfg/ms_strata.py",
           "src/ogfg/depth_adjust.py", "src/ogfg/ms_recurrence.py", "src/ogfg/io.py", "src/ogfg/run_record.py",
           "src/ogfg/manifest.py", DECISION, DECISION + ".sha256"]


def stratum(line, pathway, hallmark, guides):
    folder = ROOT / ms.export_dir(line, pathway)
    meta0 = ms.read_cells(folder)
    targets_all = sorted(set(meta0.target[~meta0.is_control]))
    meta, symbols, X, _ = ms.load_stratum(folder, hallmark, extra_genes=targets_all)    # as classw_prepare
    pools = ms.pools(meta)
    cal, con = pools["calibration"], pools["construction"]
    log2_umi = np.log2(meta.total_counts.to_numpy())
    # mx_capture.representation's operations restricted to calibration rows: measurable genes are decided on
    # calibration cells, log-normalisation and set means are row-wise, and the scale is the calibration SD.
    usable = ar.measurable(X, cal, 0.01)
    M, names = ar.membership_matrix({k: set(v) for k, v in hallmark.items()}, symbols, usable)
    Y_cal = ar.log_normalise(X[cal], meta.total_counts.to_numpy()[cal])
    z, mask = ar.set_scores(Y_cal, M, None, np.arange(len(cal)), 10)
    z = np.asarray(z, dtype=np.float64)
    resid, beta, centre = residualise(z, log2_umi[cal], np.arange(len(cal)))
    Sigma, Sigma_raw = oas_covariance(resid), oas_covariance(z)
    rows = []
    for g in guides.itertuples():
        r = np.flatnonzero(meta.Guide.to_numpy() == g.Guide)
        if len(r) != g.cells:
            raise ValueError(f"{line} {pathway} {g.Guide}: {len(r)} cells against the layout's {g.cells}")
        rows.append(dict(target=g.target, stratum=f"{line}_{pathway}", Guide=g.Guide, guide_number=g.guide_number,
                         cells=len(r), mean_log2_umi_offset=float(log2_umi[r].mean() - centre),
                         median_log2_umi=float(np.median(log2_umi[r]))))
    summary = dict(line=line, pathway=pathway, stratum=f"{line}_{pathway}", calibration=len(cal), construction=len(con),
                   cal_log2_umi_mean=float(centre), cal_log2_umi_sd=float(log2_umi[cal].std(ddof=1)),
                   con_log2_umi_mean=float(log2_umi[con].mean()), programmes=int(z.shape[1]),
                   beta_mean=float(beta.mean()), beta_min=float(beta.min()), beta_max=float(beta.max()),
                   resid_trace_per_programme=float(np.trace(Sigma) / len(Sigma)))
    return dict(beta=beta, Sigma=Sigma, Sigma_raw=Sigma_raw, names=np.asarray(names)[mask]), summary, rows


def main():
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    verify_manifest(ROOT / PREPARE / "manifest.json")
    verify_manifest(ROOT / LAYOUT / "manifest.json")
    strata = pd.read_csv(ROOT / PREPARE / "strata_nt.csv", usecols=["line", "pathway", "calibration", "construction"])
    strata["stratum"] = strata.line + "_" + strata.pathway
    strata = strata.sort_values("stratum").reset_index(drop=True)
    layout = pd.read_csv(ROOT / LAYOUT / "layout.csv", usecols=["target", "stratum", "Guide", "guide_number", "cells"])
    inputs = [f"{PREPARE}/manifest.json", f"{PREPARE}/strata_nt.csv", f"{LAYOUT}/manifest.json", f"{LAYOUT}/layout.csv",
              GMT]
    inputs += [str(ms.export_dir(l, p) / f) for l, p in zip(strata.line, strata.pathway) for f in ms.EXPORT_FILES]
    with RunRecord("p4_c2_nt_inputs", inputs, SOURCES,
                   dict(decision=DECISION, strata=len(strata), read="calibration-NT programme z; log2 UMI of NT pools "
                        "and of C2 guide cells", never_read="programme scores of targeted, construction or evaluation "
                        "cells; knockdown; Class-W NPZ"), seconds=3 * 3600) as run:
        arrays, summaries, guide_rows = {}, [], []
        for k, s in enumerate(strata.itertuples()):
            print(s.stratum, flush=True)
            a, summ, rows = stratum(s.line, s.pathway, hallmark, layout[layout.stratum == s.stratum])
            if summ["calibration"] != s.calibration or summ["construction"] != s.construction:
                raise ValueError(f"{s.stratum}: pool sizes differ from the Class-W preparation")
            for key, value in a.items():
                arrays[f"s{k}_{key}"] = value
            summaries.append(summ)
            guide_rows += rows
        arrays["strata"] = strata.stratum.to_numpy(dtype=str)
        path = run.dir / "nt_inputs.npz"
        np.savez_compressed(path, **arrays)
        path.with_name(path.name + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
        save_csv(run.dir / "strata.csv", pd.DataFrame(summaries))
        guides = pd.DataFrame(guide_rows)
        save_csv(run.dir / "guide_depth.csv", guides)
        tab = pd.DataFrame(summaries)
        run.finish(dict(strata=len(tab), guides=len(guides), programmes=sorted(set(tab.programmes.astype(int))),
                        cal_log2_umi_sd=[round(float(tab.cal_log2_umi_sd.min()), 3), round(float(tab.cal_log2_umi_sd.max()), 3)],
                        beta_mean=[round(float(tab.beta_mean.min()), 3), round(float(tab.beta_mean.max()), 3)],
                        offset_abs_max=round(float(guides.mean_log2_umi_offset.abs().max()), 3)))


if __name__ == "__main__":
    main()
