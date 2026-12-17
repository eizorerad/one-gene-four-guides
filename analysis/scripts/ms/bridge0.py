"""Mixscale series, bridge B0 (protocol mixscale-series-v1 §9): the series' runner on our K562 Day-14 data (G = 4).

1. Part 1 through `ms`'s path (`mx_capture`, `mx_measure`; guide numbers 0-3, the K562 frozen seeds): notebook 01's
   panel at 60 + 120 (`same`, `other`, E; 1e-5), notebook 01.5's closed form per guide (1e-5), r = 0.9945 (1e-4), and the
   depth-adjusted `same` / E (1e-5).
2. The common-direction model at 60 + 60 after the 40 % reserve (`mx_model`): notebook 07's `comparison.csv` of run
   `20260909T125657Z_panel_v1` (observed statistics, model means and quantiles per target x split x scenario; 1e-10).
3. The transfer at 60 source cells (`mx_transfer`): notebook 08's `combination_summary.csv` and `decomposition.csv` of
   run `20260909T151137Z_guide_transfer_v1` (1e-10).
4. The **K562 references** every Mixscale comparison uses: Tests 1-2 at B120 and B60 (primary, depth-adjusted); the
   three-guide sensitivity (mean over the four leave-one-guide-out subsets) at B120 and B60; L5a (|D| among 16), L3
   (the gain set at k = 3 and at k = 2, the latter comparable with G = 3), L4 (identity, MSE improvement share).
A failure of 1-3 stops the series: nothing of the Mixscale data may be measured.

    MS_WORKERS=4 python scripts/ms/bridge0.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import common_direction as cd
from ogfg import external as ex
from ogfg import mx_capture as mc
from ogfg import mx_measure as mm
from ogfg import mx_model as mo
from ogfg import mx_transfer as mt
from ogfg.io import load_yaml, read_gmt
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

GMT = "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"
DAY14 = "data/interim/K562_Day14_CRISPRi"
PROTOCOL = "docs/protocol/mixscale-series-v1.md"
CONFIG = "config/mixscale_series_v1.yml"
DECISION = "docs/decisions/100-mixscale-series-protocol.md"
REFERENCES = {"part1": "results/runs/20260909T062126Z_notebook01/panel_overview.csv",
              "signal_noise": "results/runs/20260927T202534Z_notebook01_5/guide_signal_noise.csv",
              "depth_panel": "results/runs/20260927T202534Z_notebook01_5/depth_adjusted_panel.csv"}
PANEL_RUN = "results/runs/20260909T125657Z_panel_v1"
TRANSFER_RUN = "results/runs/20260909T151137Z_guide_transfer_v1"
FILES = ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin", "counts_csc_p.float64.bin")
BUDGETS = {"B120": (60, 120), "B60": (60, 60)}
VARIANTS = {"primary": dict(depth_adjust=False), "depth-adjusted": dict(depth_adjust=True)}
SOURCES = ["scripts/ms/bridge0.py", "src/ogfg/mx_capture.py", "src/ogfg/mx_measure.py", "src/ogfg/mx_model.py",
           "src/ogfg/mx_transfer.py", "src/ogfg/common_direction.py", "src/ogfg/external.py",
           "src/ogfg/alt_representation.py", "src/ogfg/depth_adjust.py", "src/ogfg/io.py", "src/ogfg/run_record.py",
           "src/ogfg/manifest.py", PROTOCOL, CONFIG, DECISION]
TASKS = []


def part1(meta, symbols, rep, panel):
    rows, guides, three = [], [], []
    for number, target in enumerate(panel):
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
        for variant, how in VARIANTS.items():
            z, names = mc.scores(rep, symbols, target, meta, **how)
            d = mc.unit(meta, z, names, rep, target, ids)
            cal_trace = np.asarray(z[rep["cal"]], dtype=np.float64).var(axis=0, ddof=1).sum()
            for budget, (n_ref, n_main) in BUDGETS.items():
                p1 = mm.part1_measure_numbered(d, number, range(4), n_main=n_main, n_ref=n_ref)
                cf = ex.closed_form(d["groups"], d["build"], z[rep["con"]], z[rep["eva"]], calibration_trace=cal_trace,
                                    n_main=n_main, n_ref=n_ref)
                rows.append(dict(target=target, variant=variant, budget=budget, same=p1["same"], other=p1["other"],
                                 E=p1["E"], programmes=len(names)))
                guides.append(cf.assign(target=target, variant=variant, budget=budget, Guide=ids,
                                        same_observed=p1["same_guides"]))
                sub = []
                for drop in range(4):                     # the three-guide sensitivity (§4.3)
                    keep = [i for i in range(4) if i != drop]
                    q = mm.part1_measure_numbered(dict(d, groups=[d["groups"][i] for i in keep]), number, keep,
                                                  n_main=n_main, n_ref=n_ref)
                    sub.append((q["same"], q["other"], q["E"]))
                sub = np.array(sub).mean(axis=0)
                three.append(dict(target=target, variant=variant, budget=budget, same=sub[0], other=sub[1], E=sub[2]))
    return pd.DataFrame(rows), pd.concat(guides, ignore_index=True), pd.DataFrame(three)


def work(i):
    d = TASKS[i]
    cfg = mo.Settings(construction=60, reference=60)
    t0 = time.time()
    tables = mo.run_target(d, cfg)
    comparison, _ = mo.compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])
    transfer = mt.run_target(d, cd.Settings(construction=60, reference=60))
    offset = float(((d["eval"] - d["build"]) ** 2).mean())
    identity = mt.identity_check(transfer["decomposition"], {d["target"]: offset})
    return i, comparison, transfer, identity, time.time() - t0


def max_error(mine, ref, keys, columns):
    m = ref.merge(mine, on=keys, suffixes=("_ref", ""), validate="one_to_one")
    if len(m) != len(ref):
        return np.inf, len(m), len(ref)
    a, b = m[columns].to_numpy(dtype=float), m[[c + "_ref" for c in columns]].to_numpy(dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    return float(np.nanmax(np.where(np.isnan(diff), np.inf, diff))), len(m), len(ref)


def main():
    workers = int(os.environ.get("MS_WORKERS", "1"))
    inputs = [f"{DAY14}/{f}" for f in FILES] + [GMT, "config/cohort.yml", *REFERENCES.values(),
              f"{PANEL_RUN}/manifest.json", f"{PANEL_RUN}/comparison.csv", f"{TRANSFER_RUN}/manifest.json",
              f"{TRANSFER_RUN}/combination_summary.csv", f"{TRANSFER_RUN}/decomposition.csv"]
    verify_manifest(ROOT / PANEL_RUN / "manifest.json")
    verify_manifest(ROOT / TRANSFER_RUN / "manifest.json")
    with RunRecord("ms_bridge0_k562", inputs, SOURCES, dict(budgets=BUDGETS, variants=list(VARIANTS), workers=workers,
                   model_budget="60 + 60 after floor(0.4 n)"), seconds=4 * 3600) as run:
        hallmark = read_gmt(ROOT / GMT)
        panel = sorted(load_yaml(ROOT / "config/cohort.yml")["genes"])
        meta, symbols, X, _ = mc.load_capture(ROOT / DAY14, hallmark, panel)
        rep = mc.representation(meta, symbols, X, hallmark)
        p1, guides, three = part1(meta, symbols, rep, panel)
        ref1 = pd.read_csv(ROOT / REFERENCES["part1"]).set_index("target")
        refg = pd.read_csv(ROOT / REFERENCES["signal_noise"]).set_index("Guide")
        refd = pd.read_csv(ROOT / REFERENCES["depth_panel"]).set_index("target")
        k = p1[p1.budget == "B120"]
        prim, adj = k[k.variant == "primary"].set_index("target"), k[k.variant == "depth-adjusted"].set_index("target")
        gk = guides[(guides.budget == "B120") & (guides.variant == "primary")].set_index("Guide")
        t2 = ex.test2(gk.same_predicted, gk.same_observed)
        checks = [
            ("same vs notebook 01", float((prim.same - ref1.same.reindex(prim.index)).abs().max()), 1e-5),
            ("other vs notebook 01", float((prim.other - ref1.other.reindex(prim.index)).abs().max()), 1e-5),
            ("E vs notebook 01", float((prim.E - ref1.E.reindex(prim.index)).abs().max()), 1e-5),
            ("same_predicted vs notebook 01.5", float((gk.same_predicted - refg.same_predicted.reindex(gk.index)).abs().max()), 1e-5),
            ("same_observed vs notebook 01.5", float((gk.same_observed - refg.same_observed.reindex(gk.index)).abs().max()), 1e-5),
            ("r vs notebook 01.5", abs(t2["r"] - float(np.corrcoef(refg.same_predicted, refg.same_observed)[0, 1])), 1e-4),
            ("depth-adjusted same vs notebook 01.5", float((adj.same - refd.same_adj.reindex(adj.index)).abs().max()), 1e-5),
            ("depth-adjusted E vs notebook 01.5", float((adj.E - refd.E_adj.reindex(adj.index)).abs().max()), 1e-5)]
        # model and transfer at the K562 budget, all 16 targets, primary representation
        for number, target in enumerate(panel):
            ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
            z, names = mc.scores(rep, symbols, target, meta)
            d = mc.unit(meta, z, names, rep, target, ids)
            d.update(target_index=number, guide_numbers=list(range(4)))
            d.pop("rows")
            TASKS.append(d)
        del X
        with mp.get_context("fork").Pool(workers) as pool:
            results = sorted(pool.imap_unordered(work, range(len(TASKS))), key=lambda r: r[0])
        comparison = pd.concat([r[1] for r in results], ignore_index=True)
        combos = pd.concat([r[2]["combination_summary"] for r in results], ignore_index=True)
        decomposition = pd.concat([r[2]["decomposition"] for r in results], ignore_index=True)
        partitions = pd.concat([r[2]["partitions"] for r in results], ignore_index=True)
        identity = pd.concat([r[3] for r in results], ignore_index=True)
        ref_cmp = pd.read_csv(ROOT / PANEL_RUN / "comparison.csv")
        cmp_cols = ["model_E", "E_q05", "E_q95", "model_same", "observed_same", "observed_other", "observed_E"]
        err, n, nref = max_error(comparison, ref_cmp, ["target", "split", "scenario"], cmp_cols)
        checks.append((f"notebook 07 comparison ({n} of {nref} rows)", err, 1e-10))
        # notebook 08 labels a target's guides g1-g4 in sorted guide-ID (spacer) order; mx_transfer uses the IDs
        label = {gid: f"g{i + 1}" for d in TASKS for i, gid in enumerate(d["ids"])}
        for frame in (combos, decomposition):
            frame["heldout"] = frame.heldout.map(label)
            frame["sources"] = frame.sources.map(lambda x: "+".join(label[g] for g in x.split("+")))
        ref_combo = pd.read_csv(ROOT / TRANSFER_RUN / "combination_summary.csv")
        err, n, nref = max_error(combos, ref_combo, ["target", "split", "heldout", "k", "sources"],
                                 ["cosine", "mse", "rmse", "same_cosine", "excess_cosine"])
        checks.append((f"notebook 08 combinations ({n} of {nref} rows)", err, 1e-10))
        ref_dec = pd.read_csv(ROOT / TRANSFER_RUN / "decomposition.csv")
        err, n, nref = max_error(decomposition, ref_dec, ["target", "split", "heldout", "k", "sources"],
                                 ["mean_mismatch", "source_sampling", "reference_sampling", "expected_mse"])
        checks.append((f"notebook 08 decomposition ({n} of {nref} rows)", err, 1e-10))
        bridge = pd.DataFrame(checks, columns=["check", "difference", "tolerance"])
        bridge["passed"] = bridge.difference <= bridge.tolerance
        # the K562 references
        references = {}
        for (budget, variant), g in guides.groupby(["budget", "variant"]):
            p = p1[(p1.budget == budget) & (p1.variant == variant)]
            t = three[(three.budget == budget) & (three.variant == variant)]
            references.setdefault(budget, {})[variant] = dict(
                test1=ex.test1(p.same.to_numpy()), test2=ex.test2(g.same_predicted, g.same_observed),
                three_guide_test1=ex.test1(t.same.to_numpy()), same_median=float(p.same.median()),
                E_median=float(p.E.median()), three_guide_E_median=float(t.E.median()))
            references[budget][variant]["law"] = None
        for budget in BUDGETS:
            pv = (references[budget]["primary"]["test1"]["verdict"], references[budget]["primary"]["test2"]["verdict"])
            av = (references[budget]["depth-adjusted"]["test1"]["verdict"],
                  references[budget]["depth-adjusted"]["test2"]["verdict"])
            references[budget]["law"] = ex.law_verdict(pv, av)
        envelope = mo.envelope_table(comparison)
        stats = mt.split_statistics(partitions)
        gains = {f"k{kk}": mt.gain_sets(stats, {t: kk for t in panel}) for kk in (2, 3)}
        mse = stats.loc[stats.k == 3].groupby("target").delta_mse_median.median() if "delta_mse_median" in stats else None
        references["B60m"] = dict(
            D=sorted(envelope.loc[envelope.above_every_split_range == 20, "target"]),
            gain_k3=sorted(gains["k3"].loc[gains["k3"].in_gain_set.astype(bool), "target"]) if "in_gain_set" in gains["k3"] else None,
            gain_k2=sorted(gains["k2"].loc[gains["k2"].in_gain_set.astype(bool), "target"]) if "in_gain_set" in gains["k2"] else None,
            identity_max_error=float(identity.filter(like="error").abs().max().max()) if len(identity) else None,
            mse_improves_k3=int((mse < 0).sum()) if mse is not None else None)
        for name, frame in dict(bridge0=bridge, k562_part1=p1, k562_guides=guides, k562_three_guide=three,
                                k562_model_comparison=comparison, k562_envelope=envelope, k562_identity=identity,
                                k562_gain_k2=gains["k2"], k562_gain_k3=gains["k3"]).items():
            save_csv(run.dir / f"{name}.csv", frame)
        save_csv(run.dir / "k562_split_statistics.csv.gz", stats)
        write_json(run.dir / "k562_references.json", references)
        print(bridge.to_string(), flush=True)
        if not bridge.passed.all():
            raise RuntimeError("B0 failed: nothing of the Mixscale data may be measured")
        run.finish(dict(bridge0_passed=True))


if __name__ == "__main__":
    main()
