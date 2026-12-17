"""Mixscale series, Class W preparation (protocol mixscale-series-v1 §7; runs only after the freeze): per stratum and
eligible unit (integrity passed, each of the gene's three guides >= 100 cells), the guide-level sufficient statistics
every Class-W test reads, in two representations (primary; depth-adjusted).

Per unit and representation: the programme names; per guide the sum and count of z over all its cells and per
sequencing replicate; the construction-NT mean over all construction NT and per replicate; the OAS-shrunk covariance of
z over the calibration NT (the protocol's whitening) and, for consultation 102's comparison only, over the unit's own
cells centred within guide. Per guide: knockdown (notebook 13 B2's estimator) with the guide-only and total bootstrap
SEs, the median log2 UMI and the replicate-2 share. Written as one `allow_pickle=False` NPZ per stratum under
`data/processed/mixscale_classw/<run_id>/` (Lustre; too large for git), with `.sha256` siblings, and a unit index in
the run directory.

    python scripts/ms/classw_prepare.py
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
from ogfg import external as ex
from ogfg import ms_recurrence as rec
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
MIN_CELLS, SEED, N_BOOT, MIN_DETECTION = 100, 20260908, 2000, 0.10
REPS = ("Rep1", "Rep2")
SOURCES = ["scripts/ms/classw_prepare.py", "src/ogfg/ms_strata.py", "src/ogfg/ms_recurrence.py", "src/ogfg/mx_capture.py",
           "src/ogfg/external.py", "src/ogfg/alt_representation.py", "src/ogfg/depth_adjust.py", "src/ogfg/io.py",
           "src/ogfg/run_record.py", "src/ogfg/manifest.py", PROTOCOL, CONFIG, DECISION]


def stratum_arrays(line, pathway, hallmark, audit_units):
    folder = ROOT / ms.export_dir(line, pathway)
    meta0 = ms.read_cells(folder)
    targets_all = sorted(set(meta0.target[~meta0.is_control]))
    meta, symbols, X, _ = ms.load_stratum(folder, hallmark, extra_genes=targets_all)
    rep = cap.representation(meta, symbols, X, hallmark)
    rep2 = meta.Batch_info.eq("Rep2").to_numpy()
    log2_umi = np.log2(meta.total_counts.to_numpy())
    con, cal = rep["con"], rep["cal"]
    units = audit_units.set_index("target")
    eligible = units.index[units.n_guides.eq(3) & units.min_guide.ge(MIN_CELLS)]
    arrays, index = {}, []
    for k, target in enumerate(sorted(eligible)):
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique(), key=guide_number_of)
        rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
        number = int(units.loc[target, "gene_number"])
        for variant, adjust in (("primary", False), ("depth", True)):
            z, names = cap.scores(rep, symbols, target, meta, depth_adjust=adjust)
            z = np.asarray(z, dtype=np.float64)
            sums = np.stack([z[r].sum(axis=0) for r in rows])
            sums_rep = np.stack([[z[r[rep2[r] == (rr == "Rep2")]].sum(axis=0) for rr in REPS] for r in rows])
            c = z[con].mean(axis=0)
            c_rep = np.stack([z[con[rep2[con] == (rr == "Rep2")]].mean(axis=0) if (rep2[con] == (rr == "Rep2")).any()
                              else np.full(z.shape[1], np.nan) for rr in REPS])
            cov_nt = rec.oas_covariance(z[cal])
            centred = np.vstack([z[r] - z[r].mean(axis=0) for r in rows])
            cov_own = rec.oas_covariance(centred)
            for key, value in dict(sums=sums, sums_rep=sums_rep, c=c, c_rep=c_rep, cov_nt=cov_nt, cov_own=cov_own).items():
                arrays[f"u{k}_{variant}_{key}"] = value
            arrays[f"u{k}_{variant}_programmes"] = np.asarray(names, dtype=str)
        counts = np.array([len(r) for r in rows])
        counts_rep = np.array([[int((rep2[r] == (rr == "Rep2")).sum()) for rr in REPS] for r in rows])
        arrays[f"u{k}_counts"], arrays[f"u{k}_counts_rep"] = counts, counts_rep
        # knockdown (descriptive, informative >= 10 % calibration detection)
        kd = []
        if target in symbols:
            col = np.asarray(X[:, symbols.get_loc(target)].toarray()).ravel()
            cp10k = 1e4 * col / meta.total_counts.to_numpy()
            baseline = cp10k[cal]
            informative = float((col[cal] > 0).mean()) >= MIN_DETECTION
            for g, r in zip(ids, rows):
                b = ex.knockdown_vs_control(cp10k[r], baseline, N_BOOT, np.random.default_rng(
                    np.random.SeedSequence([SEED, number, guide_number_of(g) + 1, 1601])))
                kd.append((b["log2"], b["se_guide"], b["se_total"], float(informative)))
        else:
            kd = [(np.nan, np.nan, np.nan, 0.0)] * 3
        arrays[f"u{k}_kd"] = np.array(kd)
        for g, r, n, nr in zip(ids, rows, counts, counts_rep):
            index.append(dict(line=line, pathway=pathway, unit=k, target=target, Guide=g, guide_number=guide_number_of(g),
                              gene_number=number, cells=int(n), cells_rep1=int(nr[0]), cells_rep2=int(nr[1]),
                              median_log2_umi=float(np.median(log2_umi[r])), rep2_share=float(rep2[r].mean()),
                              kd=arrays[f"u{k}_kd"][ids.index(g), 0], kd_se_guide=arrays[f"u{k}_kd"][ids.index(g), 1],
                              kd_informative=bool(arrays[f"u{k}_kd"][0, 3])))
    meta_nt = dict(nt_median_log2_umi=float(np.median(log2_umi[meta.is_control.to_numpy()])),
                   calibration=len(cal), construction=len(con))
    return arrays, index, meta_nt


def main():
    hallmark = {k: set(v) for k, v in read_gmt(ROOT / GMT).items()}
    verify_manifest(ROOT / AUDIT / "manifest.json")
    strata = pd.read_csv(ROOT / AUDIT / "strata.csv")
    audit_units = pd.read_csv(ROOT / AUDIT / "units.csv")
    keep = strata.loc[strata.integrity_passed.astype(bool), ["line", "pathway"]].itertuples(index=False)
    keep = [tuple(x) for x in keep]
    inputs = [f"{AUDIT}/manifest.json", f"{AUDIT}/strata.csv", f"{AUDIT}/units.csv", GMT]
    inputs += [str(ms.export_dir(l, p) / f) for l, p in keep for f in ms.EXPORT_FILES]
    with RunRecord("ms_classw_prepare", inputs, SOURCES, dict(audit=AUDIT, min_cells=MIN_CELLS, strata=len(keep)),
                   seconds=5 * 3600) as run:
        audit_hash = json.loads((ROOT / AUDIT / "manifest.json").read_text())["inputs_before"]
        for p in inputs:
            if p in audit_hash and run.record["inputs_before"][p] != audit_hash[p]:
                raise ValueError(f"export changed since the audit: {p}")
        out_dir = ROOT / "data/processed/mixscale_classw" / run.dir.name
        out_dir.mkdir(parents=True, exist_ok=False)
        index, nt_rows, external = [], [], []
        for line, pathway in keep:
            print(line, pathway, flush=True)
            arrays, idx, nt = stratum_arrays(line, pathway, hallmark,
                                             audit_units[(audit_units.line == line) & (audit_units.pathway == pathway)])
            path = out_dir / f"{line}_{pathway}.npz"
            np.savez_compressed(path, **arrays)
            check = np.load(path, allow_pickle=False)
            assert all(np.array_equal(check[k], v, equal_nan=v.dtype.kind in "fc") for k, v in arrays.items()), \
                "NPZ round trip"     # NaN kept where a replicate has no control cells (BXPC3 TGFB: Rep2 only)
            path.with_name(path.name + ".sha256").write_text(f"{sha256_file(path)}  {path.name}\n")
            external.append(str(path.relative_to(ROOT)))
            index += idx
            nt_rows.append(dict(line=line, pathway=pathway, **nt))
        save_csv(run.dir / "units_index.csv", pd.DataFrame(index))
        save_csv(run.dir / "strata_nt.csv", pd.DataFrame(nt_rows))
        run.finish(dict(cache_dir=str(out_dir.relative_to(ROOT))), external)


if __name__ == "__main__":
    main()
