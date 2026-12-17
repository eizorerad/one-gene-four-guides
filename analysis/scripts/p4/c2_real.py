"""C2 on the REAL data (protocol v4 §6-§8), under decision 207, after the admission (`*_p4_c2_admission_collect`).

Refuses to run unless decision 207's recorded sha256 matches the protocol and a certified admission collect run says
`admitted: true`. Then, from the Class-W summaries of run `20261023T165524Z_ms_classw_prepare` through the frozen adapter
(`p4_c2_data.real_vectors`, programmes aligned by name, stopping on any inconsistency):

- **the decision**: the depth-adjusted representation with the production `run_test` and `Settings()` (B = 4,999); the
  scope rule (a selection reaching k_max = 6 puts the data outside the admitted scope); p with its Monte-Carlo interval;
  the selected axes and their loadings; the reading category fixed by decision 207 and the admission ("outside scope",
  "rejection, narrow reading" or "no evidence found");
- **the primary representation** with the same procedure (B = 4,999) — a sensitivity that cannot trigger a positive;
- **selection stability**: the selection and T under 20 selection seeds (descriptive);
- **influence diagnostics** (descriptive): per-gene contributions to T; leave-one-gene-out, -stratum-out, -line-out and
  -pathway-out T and p (B = 199; a gene left with fewer than two strata drops out of that recomputation); the
  equal-weight statistic (B = 199);
- **the recovery curve** on the real background (v4 §8): a one-guide addition planted into the real depth-adjusted guide
  means at 0, 0.15, 0.25 and 0.40 x sqrt(P / median cells), carriers Bernoulli 0.25, a random guide and unit direction,
  the same addition in every stratum of the carrier gene, 100 repetitions per level, `SeedSequence([20261028, 17000,
  level, rep])`, the whole procedure re-run at B = 199.

Seeds the frozen protocol leaves to the implementation, declared here before execution: the decision
`SeedSequence([20261028, 19100, 0])`, the primary `[.., 19100, 1]`, selection stability `[.., 19200, s]`, leave-one-gene
`[.., 19300, i]`, -stratum `[.., 19400, s]`, -line `[.., 19500, l]`, -pathway `[.., 19600, k]`, equal weights
`[.., 19700, 0]`.

    MS_WORKERS=8 python scripts/p4/c2_real.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import p4_c2_data as data
from ogfg import p4_c2_generator as gen
from ogfg import p4_c2_statistic as st
from ogfg import p4_c2_test as c2
from ogfg.io import read_gmt
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

_spec = importlib.util.spec_from_file_location("adm", ROOT / "scripts/p4/c2_admission.py")
adm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adm)

PREPARE = "results/runs/20261023T165524Z_ms_classw_prepare"
NPZ = "data/processed/mixscale_classw/20261023T165524Z_ms_classw_prepare"
GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
SOURCES = ["scripts/p4/c2_real.py", "scripts/p4/c2_admission.py", "src/ogfg/p4_c2_data.py", "src/ogfg/p4_c2_test.py",
           "src/ogfg/p4_c2_statistic.py", "src/ogfg/p4_c2_reference.py", "src/ogfg/p4_c2_world.py",
           "src/ogfg/p4_c2_generator.py", "src/ogfg/ms_recurrence.py", "src/ogfg/run_record.py", adm.PROTOCOL, adm.DECISION]
SEED, RECOVERY_LEVELS, RECOVERY_REPS, CARRIER_SHARE, DIAG_B = 20261028, (0.0, 0.15, 0.25, 0.40), 100, 0.25, 199
FULL = c2.Settings()
DIAG = replace(FULL, B=DIAG_B)
WORKERS = int(os.environ.get("MS_WORKERS", "1"))
G = {}


def admission():
    found = sorted(d for d in (ROOT / "results/runs").glob("*_p4_c2_admission_collect") if (d / "manifest.json.sha256").exists())
    if not found:
        raise SystemExit("no certified admission collect run")
    verify_manifest(found[-1] / "manifest.json")
    decision = json.loads((found[-1] / "admission.json").read_text())
    if not decision["admitted"]:
        raise SystemExit("the test was not admitted: decision 207 forbids the real-data step")
    return found[-1], decision


def subpanel(keep_gene, keep_stratum):
    """Genes and strata of a leave-out recomputation: per gene the kept strata; genes left with < 2 strata drop out."""
    lay, X, sig2 = G["lay"], G["X"], G["sig2"]
    genes, strata_of, cells, s2, w = [], [], [], [], []
    for g in range(len(lay.genes)):
        if not keep_gene[g]:
            continue
        rows = np.flatnonzero(keep_stratum[lay.stratum_idx[g]])
        if len(rows) < 2:
            continue
        genes.append(X[g][rows]); strata_of.append(lay.stratum_idx[g][rows]); cells.append(lay.cells[g][rows])
        s2.append(sig2[g]); w.append(len(rows) - 1.0)
    return genes, strata_of, cells, np.array(s2), np.array(w)


def task(args):
    kind, key, seed = args
    lay = G["lay"]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    n_strata = len(lay.strata)
    if kind in ("decision", "primary"):
        X, s2 = (G["X"], G["sig2"]) if kind == "decision" else (G["Xp"], G["sig2p"])
        res = c2.run_test(X, lay.stratum_idx, n_strata, s2, lay.cells, G["w"], rng, FULL)
        return kind, key, res
    if kind == "stability":
        T, axes = c2.statistic(G["X"], lay.stratum_idx, n_strata, G["sig2"], lay.cells, G["w"], rng, FULL)
        return kind, key, dict(T=T, rank=len(axes))
    if kind == "equal_weight":
        res = c2.run_test(G["X"], lay.stratum_idx, n_strata, G["sig2"], lay.cells, np.ones(len(G["X"])), rng, DIAG)
        return kind, key, dict(T=res["T"], p=res["p"], rank=res["rank"], at_cap=res["rank_at_cap"])
    if kind.startswith("loo_"):
        keep_gene, keep_stratum = np.ones(len(lay.genes), bool), np.ones(n_strata, bool)
        if kind == "loo_gene":
            keep_gene[key] = False
        elif kind == "loo_stratum":
            keep_stratum[key] = False
        else:
            part = 0 if kind == "loo_line" else 1
            keep_stratum = np.array([s.split("_", 1)[part] != key for s in lay.strata])
        genes, strata_of, cells, s2, w = subpanel(keep_gene, keep_stratum)
        res = c2.run_test(genes, strata_of, n_strata, s2, cells, w, rng, DIAG)
        return kind, key, dict(T=res["T"], p=res["p"], rank=res["rank"], at_cap=res["rank_at_cap"], genes=len(genes))
    if kind == "recovery":
        level, rep = key
        P = G["X"][0].shape[2]
        norm = np.sqrt(P / np.median(np.concatenate([c.ravel() for c in lay.cells])))
        X = []
        for g, Xg in enumerate(G["X"]):
            Xg = Xg.copy()
            carrier, guide = rng.random() < CARRIER_SHARE, rng.integers(3)
            r = rng.normal(size=P); r /= np.linalg.norm(r)
            if carrier and level > 0:
                Xg[:, guide] += level * norm * r
            X.append(Xg)
        res = c2.run_test(X, lay.stratum_idx, n_strata, G["sig2"], lay.cells, G["w"], rng, DIAG)
        return kind, key, dict(T=res["T"], p=res["p"], rank=res["rank"], at_cap=res["rank_at_cap"])
    raise ValueError(kind)


def cp(k, n):
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def assemble(results, lay, names, X, sig2, decision, out_dir, t0):
    """Every output file and the result dict from the task results (separate from `main` so it can be smoke-tested)."""
    out = {}
    for kind, key, res in results:
        out.setdefault(kind, []).append((key, res))
    main_res = {}
    for kind in ("decision", "primary"):
        res = out[kind][0][1]
        k, nB = int((res["null"] >= res["T"]).sum()), len(res["null"]); lo, hi = cp(k, nB)
        main_res[kind] = dict(T=res["T"], p=res["p"], exceedances=k, B=nB, p_mc_interval=[lo, hi],
                              rank=res["rank"], rank_at_cap=res["rank_at_cap"])
        save_csv(out_dir / f"{kind}_axes.csv", pd.DataFrame(res["axes"], columns=names))
        np.save(out_dir / f"{kind}_null.npy", res["null"])
    d = main_res["decision"]
    reading = ("outside scope" if d["rank_at_cap"] else
               ("rejection, " + ("broad" if decision["reading"] == "broad" else "narrow") + " reading")
               if d["p"] <= 0.05 else "no evidence found")
    _, per_gene = st.soft_recurrence_settings(X, [{"lam": FULL.lam}], B=out["decision"][0][1]["axes"], sigma2=sig2,
                                              vproj=FULL.vproj, cells=lay.cells)
    w = G["w"]
    contrib = pd.DataFrame(dict(gene=lay.genes, strata=lay.S_g, weight=w, per_gene=per_gene[0],
                                contribution=per_gene[0] * w / w.sum()))
    save_csv(out_dir / "per_gene_contributions.csv", contrib.sort_values("contribution", ascending=False))
    save_csv(out_dir / "selection_stability.csv", pd.DataFrame([dict(seed=k, **r) for k, r in out["stability"]]))
    loo = []
    for kind in ("loo_gene", "loo_stratum", "loo_line", "loo_pathway"):
        for key, r in out[kind]:
            label = lay.genes[key] if kind == "loo_gene" else lay.strata[key] if kind == "loo_stratum" else key
            loo.append(dict(left_out=kind[4:], unit=label, **r))
    save_csv(out_dir / "leave_out.csv", pd.DataFrame(loo))
    rec = pd.DataFrame([dict(level=k[0], rep=k[1], **r) for k, r in out["recovery"]])
    rec["rejected"] = (rec.p <= 0.05) & ~rec.at_cap.astype(bool)
    save_csv(out_dir / "recovery.csv", rec)
    curve = []
    for lv, g in rec.groupby("level"):
        k, n = int(g.rejected.sum()), len(g); lo, hi = cp(k, n)
        curve.append(dict(level=lv, rejected=k, reps=n, rate=k / n, ci_low=lo, ci_high=hi))
    save_csv(out_dir / "recovery_curve.csv", pd.DataFrame(curve))
    ew = out["equal_weight"][0][1]
    result = dict(reading=reading, admission_reading=decision["reading"], decision=main_res["decision"],
                  primary=main_res["primary"], equal_weight=ew,
                  selection_ranks=[r["rank"] for _, r in out["stability"]], seconds=time.time() - t0)
    write_json(out_dir / "result.json", result)
    return result


def main():
    frozen = adm.check_frozen()
    collect_dir, decision = admission()
    lay = gen.Layout()
    names = sorted(read_gmt(ROOT / GMT).keys())
    index = pd.read_csv(ROOT / PREPARE / "units_index.csv")
    npz = sorted(str(p.relative_to(ROOT)) for p in (ROOT / NPZ).glob("*.npz"))
    inputs = [f"{PREPARE}/manifest.json", f"{PREPARE}/units_index.csv", GMT, gen.LAYOUT,
              f"{collect_dir.relative_to(ROOT)}/manifest.json", f"{collect_dir.relative_to(ROOT)}/admission.json"] + npz
    with RunRecord("p4_c2_real", inputs, SOURCES, dict(protocol_sha256=frozen, settings=asdict(FULL), diag_B=DIAG_B,
                   admission=collect_dir.name, admission_reading=decision["reading"], seed=SEED,
                   recovery=dict(levels=list(RECOVERY_LEVELS), reps=RECOVERY_REPS, carriers=CARRIER_SHARE)),
                   seconds=10 * 3600) as run:
        verify_manifest(ROOT / PREPARE / "manifest.json")
        t0 = time.time()
        X, sig2, cells = data.real_vectors(ROOT / NPZ, index, lay, "depth", names)
        Xp, sig2p, _ = data.real_vectors(ROOT / NPZ, index, lay, "primary", names)
        G.update(lay=lay, X=X, sig2=sig2, Xp=Xp, sig2p=sig2p, w=(lay.S_g - 1).astype(float))
        tasks = [("decision", 0, [SEED, 19100, 0]), ("primary", 0, [SEED, 19100, 1])]
        tasks += [("stability", s, [SEED, 19200, s]) for s in range(20)]
        tasks += [("equal_weight", 0, [SEED, 19700, 0])]
        tasks += [("loo_gene", i, [SEED, 19300, i]) for i in range(len(lay.genes))]
        tasks += [("loo_stratum", s, [SEED, 19400, s]) for s in range(len(lay.strata))]
        lines = sorted({s.split("_", 1)[0] for s in lay.strata}); paths = sorted({s.split("_", 1)[1] for s in lay.strata})
        tasks += [("loo_line", l, [SEED, 19500, i]) for i, l in enumerate(lines)]
        tasks += [("loo_pathway", k, [SEED, 19600, i]) for i, k in enumerate(paths)]
        tasks += [("recovery", (lv, rep), [SEED, 17000, li, rep]) for li, lv in enumerate(RECOVERY_LEVELS)
                  for rep in range(RECOVERY_REPS)]
        with ProcessPoolExecutor(WORKERS) as pool:
            results = list(pool.map(task, tasks, chunksize=1))
        result = assemble(results, lay, names, X, sig2, decision, run.dir, t0)
        reading, d = result["reading"], result["decision"]
        run.finish(dict(reading=reading, p=d["p"], T=d["T"], rank=d["rank"]))


if __name__ == "__main__":
    main()
