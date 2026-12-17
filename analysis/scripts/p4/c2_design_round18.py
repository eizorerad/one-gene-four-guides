"""C2 design round 18, PLANTED DATA ONLY: a dry run of protocol v4's scenario table with the `profile` statistic.

Round 17 (`20261027T192916Z_p4_c2_design17`) adopted the statistic that removes each stratum's own gene direction
(`vproj="profile"`): it held size in every row, recurrent gene directions included. Consultation 209 asked for rows the
earlier tables lacked; before an admission of about 130 CPU-hours they are run once here, beside the oracle, on design
seeds: further amplitudes of the guide-common, one-hot and Gaussian classes; an intermediate strength imbalance
(0.75, 1, 1.25); a weak shared axis (0.05) and eight axes (above the selection cap of six: a stress row, expected to
fail, which is why the protocol declares data with a selected rank at the cap outside its scope); a guide-common
component in 10 % of genes at 1.5 (Kimi's sparse case); multivariate-t calibration cells (df = 5) alone and with a
recurrent gene direction; and the NT truth's between-stratum covariance heterogeneity doubled. The production wrapper's
settings (`src/ogfg/p4_c2_test.Settings`) are used for the statistic and the selection. No real response vector is read.

    MS_WORKERS=8 python scripts/p4/c2_design_round18.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import p4_c2_generator as gen
from ogfg import p4_c2_reference as ref
from ogfg import p4_c2_statistic as st
from ogfg import p4_c2_test as c2
from ogfg import p4_c2_world as world
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

_spec = importlib.util.spec_from_file_location("c2r12", ROOT / "scripts/p4/c2_design_round12.py")
r12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r12)

NT = "results/runs/20261027T104414Z_p4_c2_nt_inputs"
ROUND17 = "results/runs/20261027T192916Z_p4_c2_design17"
SOURCES = ["scripts/p4/c2_design_round18.py", "scripts/p4/c2_design_round12.py", "src/ogfg/p4_c2_generator.py",
           "src/ogfg/p4_c2_reference.py", "src/ogfg/p4_c2_statistic.py", "src/ogfg/p4_c2_test.py",
           "src/ogfg/p4_c2_world.py", "src/ogfg/ms_recurrence.py", "src/ogfg/run_record.py"]
INPUTS = r12.INPUTS + [f"{NT}/manifest.json", f"{NT}/nt_inputs.npz", f"{NT}/strata.csv", f"{NT}/guide_depth.csv",
                       f"{ROUND17}/manifest.json"]

# Fixed before any output of this script was seen.
PANELS, INNER, ALPHA = 200, 99, 0.05
SEED, TAG = 20260908, 18000
S = c2.Settings()
WORKERS = int(os.environ.get("MS_WORKERS", "1"))
P, G = r12.P, r12.G
LAY = TRUTHS = W_GENE = None


def init(root=ROOT):
    global LAY, TRUTHS, W_GENE
    nt, LAY = world.nt_truth(NT, world.with_calibration(gen.Layout(root), root), root)
    mean = nt.Sigma.mean(axis=0)
    het = []
    for Sg in nt.Sigma:                               # between-stratum deviations doubled, kept positive definite
        vals, vecs = np.linalg.eigh(mean + 2.0 * (Sg - mean))
        het.append((vecs * np.maximum(vals, 0.05 * vals.max())) @ vecs.T)
    TRUTHS = {"nt": nt, "nt_t5": replace(nt, df=5.0), "nt_het2": world.Strata(np.stack(het), nt.beta, nt.sd)}
    W_GENE = (LAY.S_g - 1).astype(float)


def draw(rng, sc):
    p = r12.draw(rng, dict(sc, amps="equal") if sc["amps"] == "intermediate" else sc, LAY)
    if sc["amps"] == "intermediate":
        p["amps"] = np.tile([0.75, 1.0, 1.25], (len(LAY.genes), 1))
    ax = rng.normal(size=(8, P))
    q, _ = np.linalg.qr(ax.T)
    p["axes8"], p["lam8"] = q.T, rng.normal(size=(8, len(LAY.genes), G))
    p["sparse"] = rng.random(len(LAY.genes)) < sc.get("sparse_share", 0.0)
    return p


def signal(p, sc, rng, with_own=True):
    out = r12.signal(p, dict(sc, n_axes=0), LAY, rng, with_own=with_own)
    nn = p["noise_norm"]
    for g, X in enumerate(out):
        for j in range(sc["n_axes"]):
            X += (sc["nuisance"] * nn * p["lam8"][j][g])[None, :, None] * p["axes8"][j]
        if p["sparse"][g]:
            X += sc["sparse_offset"] * nn * p["u"][g]
    return out


def T_with(genes, B, sig2):
    _, pg = st.soft_recurrence_settings(genes, [{"lam": S.lam}], B=B, sigma2=sig2, vproj=S.vproj, cells=LAY.cells)
    return float(pg[0] @ W_GENE / W_GENE.sum())


def select(genes, rng):
    return st.select_recurrent_axes(genes, LAY.stratum_idx, len(LAY.strata), rng, k_max=S.k_max, n_rot=S.n_rot, q=S.q,
                                    vproj=S.vproj, cells=LAY.cells)[0]


def one_panel(args):
    si, panel, sc = args
    truth = TRUTHS[sc["truth"]]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, si, panel]))
    p = draw(rng, sc)
    X, sig2, _ = world.generate(LAY, truth, world.to_raw(signal(p, sc, rng), truth), rng, adjust=True, metric="panel")
    sel = np.random.default_rng(np.random.SeedSequence([SEED, TAG, si, panel, 2]))
    inner = np.random.default_rng(np.random.SeedSequence([SEED, TAG, si, panel, 1]))
    B = select(X, sel)
    obs = T_with(X, B, sig2)
    orc = []
    for _ in range(INNER):
        Y, s2, _ = world.generate(LAY, truth, world.to_raw(signal(p, sc, inner, with_own=False), truth), inner,
                                  adjust=True, metric="panel")
        orc.append(T_with(Y, select(Y, inner), s2))
    R = ref.SignFlipReference(X, LAY.stratum_idx, len(LAY.strata), axes=B, common=S.common, fit=S.fit)
    refd = [T_with(Y, select(Y, inner), sig2) for Y in (R.draw(inner) for _ in range(INNER))]
    return dict(scenario_index=si, panel=panel, axes=len(B), rank_at_cap=len(B) >= S.k_max,
                p_oracle=(1 + int((np.asarray(orc) >= obs).sum())) / (1 + INNER),
                p_reference=(1 + int((np.asarray(refd) >= obs).sum())) / (1 + INNER),
                centre_gap_sd=(np.mean(refd) - np.mean(orc)) / np.std(orc))


def main():
    verify_manifest(ROOT / NT / "manifest.json")
    verify_manifest(ROOT / ROUND17 / "manifest.json")
    base = dict(amps="mixed", scale=0.15, rho=0.0, own=0.0, carriers=0.0, onehot=0.0, gauss0=0.0, offset=0.0,
                nuisance=0.0, n_axes=0, strength_cv=0.0, recurrent_dir=False, truth="nt", sparse_share=0.0,
                sparse_offset=0.0, kind="mandatory")
    scen = [("clean_mixed", {}), ("clean_mild", dict(amps="mild")), ("clean_unequal", dict(amps="unequal")),
            ("clean_intermediate", dict(amps="intermediate")),
            ("clean_mixed_scale0.05", dict(scale=0.05)), ("clean_mixed_scale0.30", dict(scale=0.30)),
            ("offset_0.4_mild", dict(amps="mild", offset=0.4)), ("offset_0.8_mild", dict(amps="mild", offset=0.8)),
            ("offset_0.4_intermediate", dict(amps="intermediate", offset=0.4)), ("offset_0.4_mixed", dict(offset=0.4)),
            ("offset_0.25_plus_onehot_0.4_mild", dict(amps="mild", offset=0.25, onehot=0.4)),
            ("sparse_offset_1.5_in_10pct_mild", dict(amps="mild", sparse_share=0.10, sparse_offset=1.5)),
            ("onehot_0.5_mixed", dict(onehot=0.5)), ("onehot_0.5_mild", dict(amps="mild", onehot=0.5)),
            ("onehot_1.0_mixed", dict(onehot=1.0)),
            ("gauss_zero_mean_0.4_mixed", dict(gauss0=0.4)), ("gauss_zero_mean_0.8_mixed", dict(gauss0=0.8)),
            ("weak_axis_0.05", dict(nuisance=0.05, n_axes=1)), ("one_axis_0.10", dict(nuisance=0.10, n_axes=1)),
            ("three_axes_0.25", dict(nuisance=0.25, n_axes=3)),
            ("recurrent_direction_mixed", dict(recurrent_dir=True)),
            ("recurrent_direction_equal", dict(amps="equal", recurrent_dir=True)),
            ("recurrent_direction_varying_cv0.3", dict(strength_cv=0.3, recurrent_dir=True)),
            ("t5_cells_clean_mixed", dict(truth="nt_t5")),
            ("t5_cells_recurrent_direction_mixed", dict(truth="nt_t5", recurrent_dir=True)),
            ("stress_eight_axes_0.25", dict(nuisance=0.25, n_axes=8, kind="stress")),
            ("stress_five_axes_0.25", dict(nuisance=0.25, n_axes=5, kind="stress")),
            ("stress_covariance_heterogeneity_x2", dict(truth="nt_het2", kind="stress")),
            ("power_equal_0.25", dict(amps="equal", own=0.25, carriers=0.25, kind="power")),
            ("power_mixed_0.25", dict(own=0.25, carriers=0.25, kind="power")),
            ("power_equal_0.25_on_recurrent_direction", dict(amps="equal", own=0.25, carriers=0.25,
                                                             recurrent_dir=True, kind="power")),
            ("power_equal_0.25_t5_cells", dict(amps="equal", own=0.25, carriers=0.25, truth="nt_t5", kind="power"))]
    scen = [(n, {**base, **kw}) for n, kw in scen]
    with RunRecord("p4_c2_design18", INPUTS, SOURCES,
                   dict(panels=PANELS, inner=INNER, alpha=ALPHA, settings=asdict(S), statistic="profile (each stratum's own gene direction removed)", reference="shrunk pooled "
                        "sign flip, axes re-selected in every draw", world="p4_c2_world: NT truth (decision 206); t5 "
                        "calibration cells; between-stratum heterogeneity x2", variant="depth-adjusted",
                        weighting="S_g - 1", seed=SEED, tag=TAG, scenarios={n: sc["kind"] for n, sc in scen},
                        planted_only="no real response vector or outcome is read"), seconds=12 * 3600) as run:
        t0 = time.time(); per_panel = []
        with ProcessPoolExecutor(WORKERS, initializer=init) as pool:
            for si, (name, sc) in enumerate(scen):
                res = list(pool.map(one_panel, [(si, q, sc) for q in range(PANELS)], chunksize=2))
                per_panel += [dict(scenario=name, kind=sc["kind"], **r) for r in res]
                print(f"{name} done {time.time() - t0:.0f}s", flush=True)
        panels = pd.DataFrame(per_panel)
        save_csv(run.dir / "per_panel.csv.gz", panels)
        rows = []
        for name, g in panels.groupby("scenario", sort=False):
            for design in ("oracle", "reference"):
                h = int((g[f"p_{design}"] <= ALPHA).sum()); lo, hi = r12.clopper_pearson(h, len(g))
                rows.append(dict(scenario=name, kind=g.kind.iloc[0], design=design, panels=len(g), fires=h,
                                 rate=h / len(g), ci_low=lo, ci_high=hi, centre_gap_sd=float(g.centre_gap_sd.mean()),
                                 mean_axes=float(g["axes"].mean()), share_rank_at_cap=float(g["rank_at_cap"].mean())))
        table = pd.DataFrame(rows); save_csv(run.dir / "round18.csv", table)
        summary = dict(rates={f"{r.design}|{r.scenario}": round(r.rate, 4) for r in table.itertuples()},
                       seconds=time.time() - t0)
        write_json(run.dir / "summary.json", summary); run.finish(summary)


if __name__ == "__main__":
    main()
