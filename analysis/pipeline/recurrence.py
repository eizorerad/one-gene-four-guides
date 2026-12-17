"""Recompute the primary and depth-adjusted recurrence tests using the original seed indices."""

import multiprocessing as mp
import numpy as np
import pandas as pd
from study import WORK, CORES, CHECKS, RUNS, module
from external import PREPARE, NPZ
from ogfg import ms_strata as ms, ms_recurrence as rec

engine = module("ms/recurrence.py")
VARIANTS = ("primary", "depth")
TASKS = engine.TASKS
build_unit = engine.build_unit


def main():
    index = pd.read_csv(PREPARE / "units_index.csv")
    cache = NPZ
    targets = set()
    for p in ms.PATHWAYS:
        for line in ms.LINES:
            targets.update(ms.read_cells(WORK / ms.export_dir(line, p)).gene)
    all_targets = sorted(targets - {"NT"})
    assert len(all_targets) == 218, len(all_targets)
    gene_global = {g: i for i, g in enumerate(all_targets)}
    units_by_gene = {}
    for (line, pathway), idx in index.groupby(["line", "pathway"]):
        z = np.load(cache / f"{line}_{pathway}.npz", allow_pickle=False)
        key = ms.LINES.index(line) * 5 + ms.PATHWAYS.index(pathway)
        for (k, target), g in idx.groupby(["unit", "target"]):
            g = g.sort_values("guide_number")
            entry = units_by_gene.setdefault(
                target, dict(variants={v: ({}, {}, {}) for v in VARIANTS}, kd={})
            )
            for variant in VARIANTS:
                built = build_unit(z, k, variant, pathway)
                if built is None:
                    continue
                units, progs, lines = entry["variants"][variant]
                units[key], progs[key], lines[key] = built[0], built[1], line
            if g.kd_informative.all():
                entry["kd"][key] = g.kd.to_numpy()
    for gene, entry in units_by_gene.items():
        if len(entry["variants"]["primary"][0]) >= 2:
            TASKS[gene] = dict(entry, gene_global=gene_global[gene])
    print(len(TASKS), "eligible genes", flush=True)
    with mp.get_context("fork").Pool(CORES) as pool:
        results = dict(pool.imap_unordered(engine.work, sorted(TASKS)))
    rows, panel = [], {}
    for variant in VARIANTS:
        res = [
            results[g][variant]["all"] for g in sorted(results) if variant in results[g]
        ]
        n3 = [
            results[g][variant]["same_line"]
            for g in sorted(results)
            if variant in results[g] and results[g][variant]["same_line"] is not None
        ]
        entry = {stat: rec.panel_test(res, stat) for stat in rec.STATISTICS}
        entry["N3_T1"] = rec.panel_test(n3, "T1") if n3 else dict(genes=0, p=np.nan)
        entry["N3_T2d"] = rec.panel_test(n3, "T2d") if n3 else dict(genes=0, p=np.nan)
        entry["N3_T2a"] = rec.panel_test(n3, "T2a") if n3 else dict(genes=0, p=np.nan)
        if variant == "primary":
            kd = [
                dict(T=results[g]["primary"]["kd"])
                for g in sorted(results)
                if results[g]["primary"]["kd"]["pairs"]
            ]
            entry["N2a_KD"] = rec.panel_test(kd, "T") if kd else dict(genes=0, p=np.nan)
            for name in ("DLSP", "BD", "K562"):
                sets = [
                    results[g]["primary"]["classes"][name]
                    for g in sorted(results)
                    if results[g]["primary"]["classes"].get(name) is not None
                ]
                for stat in ("T1", "T2a", "T2d"):
                    entry[f"{name}_{stat}"] = (
                        rec.panel_test(sets, stat) if sets else dict(genes=0, p=np.nan)
                    )
        panel[variant] = entry
        for g in sorted(results):
            if variant not in results[g]:
                continue
            r = results[g][variant]
            row = dict(variant=variant, target=g, strata=r["strata"])
            for stat in rec.STATISTICS:
                x = r["all"][stat]
                row[f"{stat}_obs"], row[f"{stat}_pairs"] = x["obs"], x["pairs"]
                row[f"{stat}_p"] = rec.permutation_p(x["obs"], x["null"])
                if "null_flip" in x:
                    row[f"{stat}_p_flip"] = rec.permutation_p(x["obs"], x["null_flip"])
                    row[f"{stat}_p_iut"] = max(row[f"{stat}_p"], row[f"{stat}_p_flip"])
            rows.append(row)
    genes_table = pd.DataFrame(rows)
    # confirmatory family F4 (primary variant): Holm over N1, N2a, N2a-KD, N3
    prim = panel["primary"]
    f4 = rec.f4_holm(
        {
            "N1": prim["T1"],
            "N2a": prim["T2a"],
            "N2a_KD": prim["N2a_KD"],
            "N3": prim["N3_T1"],
        }
    )
    dep = panel["depth"]
    primary_tests = {
        "N1": prim["T1"],
        "N2a": prim["T2a"],
        "N2a_KD": prim["N2a_KD"],
        "N3": prim["N3_T1"],
    }
    counterpart = {
        "N1": dep["T1"],
        "N2a": dep["T2a"],
        "N2a_KD": prim["N2a_KD"],
        "N3": dep["N3_T1"],
    }
    f4_depth = rec.f4_holm(counterpart)
    for k, e in counterpart.items():
        f4_depth[k]["available"] = bool(e.get("genes", 0)) and bool(
            np.isfinite(e.get("p_iut", np.nan))
        )
        f4_depth[k]["genes"], f4[k]["genes"] = (
            e.get("genes", 0),
            primary_tests[k].get("genes", 0),
        )
    depth_reading = rec.depth_reading(f4, f4_depth)
    dest = RUNS / "20261024T052432Z_ms_recurrence"
    dest.mkdir(exist_ok=True)
    genes_table.to_csv(dest / "genes.csv", index=False)
    pd.DataFrame(
        [dict(statistic="T1", variant=v, **panel[v]["T1"]) for v in VARIANTS]
    ).to_csv(CHECKS / "recurrence_similarity.csv", index=False)
    tests = []
    for name, r in f4.items():
        sensitivity = {
            k + "_depth": f4_depth[name][k] for k in ["p_iut", "p_holm", "rejects"]
        }
        tests.append(
            dict(
                test=name, **r, **sensitivity, category=depth_reading[name]["category"]
            )
        )
    pd.DataFrame(tests).to_csv(CHECKS / "recurrence_tests.csv", index=False)
    print(pd.DataFrame(tests))


if __name__ == "__main__":
    main()
