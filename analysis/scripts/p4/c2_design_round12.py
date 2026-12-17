"""C2 design round 12, PLANTED DATA ONLY: the sign-flip reference (`src/ogfg/p4_c2_reference.py`) against the scenario
table both advisors asked for in consultation 208, in the generator world with the corrected depth sign.

Each variant gets its OWN reference fitted on its own data: the depth-adjusted variant (k_score = 2, proposed to
decide) and the unadjusted (k_score = 3, a sensitivity). K_fit = 6. Beside the oracle on the same panels.

New null scenarios, from 208: **stratum-varying strength ratios with a RECURRENT gene direction** (Codex: one pooled
strength profile is an extra restriction; a recurrent direction makes stratum-to-stratum strength fluctuation look
recurrent); a **zero-mean** exchangeable departure (Kimi: `0.4 + 0.6 N` has a nonzero mean); a **guide-common component
together with a non-recurrent departure** (decision 205); **rank-3 nuisance** (now inside K_fit); **weak and strong main
responses** (0.05 and 0.40 SD per programme beside 0.15). Size cells at 400 panels (a screen, not admission), power at
300, 199 inner replicates. No real response vector is read.

    MS_WORKERS=8 python scripts/p4/c2_design_round12.py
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
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import p4_c2_generator as gen
from ogfg import p4_c2_reference as ref
from ogfg import p4_c2_statistic as st
from ogfg.run_record import RunRecord, save_csv, write_json

SOURCES = ["scripts/p4/c2_design_round12.py", "src/ogfg/p4_c2_generator.py", "src/ogfg/p4_c2_reference.py",
           "src/ogfg/p4_c2_statistic.py", "src/ogfg/run_record.py"]
INPUTS = [gen.LAYOUT, gen.STRATA_NT, "results/runs/20261027T001041Z_p4_c2_design11/manifest.json",
          "docs/consultations/208-c2-protocol-v2.md"]

# Fixed before any output of this script was seen.
P, G = 50, 3
SIZE_PANELS, POWER_PANELS, INNER, ALPHA = 400, 300, 199, 0.05
SEED, TAG = 20260908, 12000
LAMBDA, K_FIT = 1e-4, 6
VARIANTS = [("depthadj_k2", True, 2), ("unadjusted_k3", False, 3)]
FIXED = dict(equal=np.ones(G), mild=np.array([0.9, 1.0, 1.1]), unequal=np.array([0.6, 1.0, 1.4]))
WORKERS = int(os.environ.get("MS_WORKERS", "1"))


def clopper_pearson(k, n):
    return (0.0 if k == 0 else float(sps.beta.ppf(0.025, k, n - k + 1)),
            1.0 if k == n else float(sps.beta.ppf(0.975, k + 1, n - k)))


def draw(rng, sc, lay):
    n = len(lay.genes)
    amps = (np.clip(1.0 + 0.25 * rng.normal(size=(n, G)), 0.3, 2.0) if sc["amps"] == "mixed"
            else np.tile(FIXED[sc["amps"]], (n, 1)))
    ax = st.unit_rows(rng.normal(size=(3, P)))
    for j in range(1, 3):
        for i in range(j):
            ax[j] -= (ax[j] @ ax[i]) * ax[i]
    v_rec = st.unit_rows(rng.normal(size=(n, P)))
    return dict(amps=amps, noise_norm=np.sqrt(P / np.median(np.concatenate([c.ravel() for c in lay.cells]))),
                v=[st.unit_rows(rng.normal(size=(S, P))) if not sc["recurrent_dir"]
                   else st.unit_rows(v_rec[g][None] + 0.3 * rng.normal(size=(S, P)) / np.sqrt(P))
                   for g, S in enumerate(lay.S_g)],
                u=st.unit_rows(rng.normal(size=(n, P))), r=st.unit_rows(rng.normal(size=(n, P))),
                who=np.where(rng.random(n) < sc["carriers"], rng.integers(G, size=n), -1),
                lam=rng.normal(size=(3, n, G)), axes=st.unit_rows(ax))


def signal(p, sc, lay, rng, with_own=True):
    out = []
    for g, S in enumerate(lay.S_g):
        amps = p["amps"][g][None, :] * (1.0 + sc["strength_cv"] * rng.normal(size=(S, G)))   # per-stratum ratios
        X = (sc["scale"] * np.sqrt(P) * amps)[:, :, None] * p["v"][g][:, None, :]
        nn = p["noise_norm"]
        if with_own and sc["own"] and p["who"][g] >= 0:
            X[:, p["who"][g]] += sc["own"] * nn * p["r"][g]
        if sc["onehot"]:
            X[np.arange(S), rng.integers(G, size=S)] += sc["onehot"] * nn * p["u"][g]
        if sc["gauss0"]:
            X += sc["gauss0"] * nn * rng.normal(size=(S, G))[..., None] * p["u"][g]
        if sc["offset"]:
            X += sc["offset"] * nn * p["u"][g]
        for j in range(sc["n_axes"]):
            X += (sc["nuisance"] * nn * p["lam"][j][g])[None, :, None] * p["axes"][j]
        out.append(X)
    return out


def depth_shift(lay):
    return [gen.DEPTH_SLOPE_PER_LOG2 * d[..., None] * np.ones(P) for d in lay.depth]       # corrected sign


def one_panel(args):
    si, panel, sc, lay, sig2_gene, w_strata = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, si, panel]))
    chol = np.linalg.cholesky((1 - sc["rho"]) * np.eye(P) + sc["rho"] * np.ones((P, P)))
    p = draw(rng, sc, lay)
    shift = depth_shift(lay)
    adj = gen.generate(lay, signal(p, sc, lay, rng), rng, chol, depth_slope=0.0)
    data = {True: adj, False: [X + d for X, d in zip(adj, shift)]}

    def T(genes, k):
        _, pg = st.soft_recurrence_settings(genes, [{"lam": LAMBDA}], k=k, sigma2=sig2_gene)
        return pg[0] @ w_strata / w_strata.sum()

    inner = np.random.default_rng(np.random.SeedSequence([SEED, TAG, si, panel, 1]))
    orc = []
    for _ in range(INNER):
        a = gen.generate(lay, signal(p, sc, lay, inner, with_own=False), inner, chol, depth_slope=0.0)
        orc.append({True: a, False: [X + d for X, d in zip(a, shift)]})
    res = {}
    for name, adjusted, k in VARIANTS:
        obs = T(data[adjusted], k)
        o = np.array([T(d[adjusted], k) for d in orc])
        R = ref.SignFlipReference(data[adjusted], lay.stratum_idx, len(lay.strata), k_max=K_FIT)
        b = np.array([T(R.draw(inner), k) for _ in range(INNER)])
        res[f"{name}_oracle"] = bool((1 + int((o >= obs).sum())) / (1 + INNER) <= ALPHA)
        res[f"{name}_signflip"] = bool((1 + int((b >= obs).sum())) / (1 + INNER) <= ALPHA)
        res[f"_{name}_axes"] = R.axes_planted
    return res


def main():
    lay = gen.Layout()
    sig2_gene = np.array([np.mean(1.0 / c) for c in lay.cells])
    w_strata = (lay.S_g - 1).astype(float)
    base = dict(amps="mixed", scale=0.15, rho=0.0, own=0.0, carriers=0.0, onehot=0.0, gauss0=0.0, offset=0.0,
                nuisance=0.0, n_axes=0, strength_cv=0.0, recurrent_dir=False)
    scen = [("clean_mixed", {}), ("clean_mild", dict(amps="mild")), ("clean_unequal", dict(amps="unequal")),
            ("clean_mixed_rho0.3", dict(rho=0.3)),
            ("offset_0.4_mild", dict(amps="mild", offset=0.4)), ("offset_0.4_mixed", dict(offset=0.4)),
            ("onehot_0.5_mixed", dict(onehot=0.5)), ("onehot_0.5_mild", dict(amps="mild", onehot=0.5)),
            ("gauss_zero_mean_0.4_mixed", dict(gauss0=0.4)),
            ("offset_0.25_plus_onehot_0.4_mild", dict(amps="mild", offset=0.25, onehot=0.4)),
            ("nuisance_0.10_mixed", dict(nuisance=0.10, n_axes=1)), ("two_axes_0.25_mixed", dict(nuisance=0.25, n_axes=2)),
            ("three_axes_0.25_mixed", dict(nuisance=0.25, n_axes=3)),
            ("varying_strength_cv0.3_recurrent_direction", dict(strength_cv=0.3, recurrent_dir=True)),
            ("weak_response_0.05", dict(scale=0.05)), ("strong_response_0.40", dict(scale=0.40)),
            ("power_equal_0.15", dict(amps="equal", own=0.15, carriers=0.25)),
            ("power_equal_0.25", dict(amps="equal", own=0.25, carriers=0.25)),
            ("power_equal_0.40", dict(amps="equal", own=0.40, carriers=0.25)),
            ("power_mixed_0.25", dict(own=0.25, carriers=0.25)),
            ("power_unequal_0.25", dict(amps="unequal", own=0.25, carriers=0.25)),
            ("power_equal_0.25_with_onehot_0.4", dict(amps="equal", own=0.25, carriers=0.25, onehot=0.4))]
    scen = [(n, {**base, **kw}) for n, kw in scen]
    with RunRecord("p4_c2_design12", INPUTS, SOURCES,
                   dict(size_panels=SIZE_PANELS, power_panels=POWER_PANELS, inner=INNER, alpha=ALPHA, lam=LAMBDA,
                        k_fit=K_FIT, variants=[v[0] for v in VARIANTS], reference="SignFlipReference",
                        weighting="S_g - 1", depth_sign="corrected (+0.743 x offset)", seed=SEED, tag=TAG,
                        scenarios=[n for n, _ in scen],
                        planted_only="no real response vector or outcome is read"), seconds=10 * 3600) as run:
        t0 = time.time(); rows, axes = [], []
        for si, (name, sc) in enumerate(scen):
            kind = "power" if name.startswith("power") else "size"
            panels = POWER_PANELS if kind == "power" else SIZE_PANELS
            with ProcessPoolExecutor(WORKERS) as pool:
                res = list(pool.map(one_panel, [(si, q, sc, lay, sig2_gene, w_strata) for q in range(panels)],
                                    chunksize=2))
            axes.append(dict(scenario=name, **{k: float(np.mean([r[k] for r in res])) for k in res[0] if k.startswith("_")}))
            for design in [k for k in res[0] if not k.startswith("_")]:
                h = int(sum(r[design] for r in res)); lo, hi = clopper_pearson(h, panels)
                rows.append(dict(kind=kind, design=design, scenario=name, panels=panels, fires=h,
                                 rate=h / panels, ci_low=lo, ci_high=hi))
            print(f"[{kind}] {name} done {time.time() - t0:.0f}s", flush=True)
        table = pd.DataFrame(rows); save_csv(run.dir / "round12.csv", table)
        save_csv(run.dir / "axes_planted.csv", pd.DataFrame(axes))
        summary = dict(rates={f"{r.design}|{r.scenario}": round(r.rate, 4) for r in table.itertuples()},
                       seconds=time.time() - t0)
        write_json(run.dir / "summary.json", summary); run.finish(summary)


if __name__ == "__main__":
    main()
