"""Run both representation tests and all 192 leave-one-out diagnostics on the observed data."""

from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from study import ROOT, CORES, CHECKS, RUNS, RAW, GMT, module
from external import PREPARE, NPZ
from ogfg import p4_c2_data as data, p4_c2_generator as gen
from ogfg.io import read_gmt
from ogfg.run_record import write_json

engine = module("p4/c2_real.py")
SEED, G, cp = engine.SEED, engine.G, engine.cp


def main():
    names = sorted(read_gmt(RAW / GMT).keys())
    index = pd.read_csv(PREPARE / "units_index.csv")
    lay = gen.Layout(ROOT)
    out_dir = RUNS / "20261029T070018Z_p4_c2_real"
    out_dir.mkdir(exist_ok=True)
    X, sig2, cells = data.real_vectors(NPZ, index, lay, "depth", names)
    Xp, sig2p, _ = data.real_vectors(NPZ, index, lay, "primary", names)
    G.update(lay=lay, X=X, sig2=sig2, Xp=Xp, sig2p=sig2p, w=(lay.S_g - 1).astype(float))
    tasks = [("decision", 0, [SEED, 19100, 0]), ("primary", 0, [SEED, 19100, 1])]
    tasks += [("stability", s, [SEED, 19200, s]) for s in range(20)]
    tasks += [("equal_weight", 0, [SEED, 19700, 0])]
    tasks += [("loo_gene", i, [SEED, 19300, i]) for i in range(len(lay.genes))]
    tasks += [("loo_stratum", s, [SEED, 19400, s]) for s in range(len(lay.strata))]
    lines = sorted({s.split("_", 1)[0] for s in lay.strata})
    paths = sorted({s.split("_", 1)[1] for s in lay.strata})
    tasks += [("loo_line", l, [SEED, 19500, i]) for i, l in enumerate(lines)]
    tasks += [("loo_pathway", k, [SEED, 19600, i]) for i, k in enumerate(paths)]
    with ProcessPoolExecutor(max_workers=CORES) as pool:
        results = list(pool.map(engine.task, tasks))
    out = {}
    for kind, key, res in results:
        out.setdefault(kind, []).append((key, res))
    main_res = {}
    for kind in ("decision", "primary"):
        res = out[kind][0][1]
        k, nB = int((res["null"] >= res["T"]).sum()), len(res["null"])
        lo, hi = cp(k, nB)
        main_res[kind] = dict(
            T=res["T"],
            p=res["p"],
            exceedances=k,
            B=nB,
            p_mc_interval=[lo, hi],
            rank=res["rank"],
            rank_at_cap=res["rank_at_cap"],
        )
    loo = []
    for kind in ("loo_gene", "loo_stratum", "loo_line", "loo_pathway"):
        for key, r in out[kind]:
            label = (
                lay.genes[key]
                if kind == "loo_gene"
                else lay.strata[key]
                if kind == "loo_stratum"
                else key
            )
            loo.append(dict(left_out=kind[4:], unit=label, **r))
    frame = pd.DataFrame(loo)
    frame.to_csv(out_dir / "leave_out.csv", index=False)
    write_json(
        out_dir / "result.json",
        dict(
            **main_res,
            equal_weight=out["equal_weight"][0][1],
            selection_ranks=[r["rank"] for _, r in out["stability"]],
        ),
    )
    pd.DataFrame(
        [
            dict(
                analysis=k,
                **{f: v for f, v in d.items() if f != "p_mc_interval"},
                p_mc_low=d["p_mc_interval"][0],
                p_mc_high=d["p_mc_interval"][1],
            )
            for k, d in main_res.items()
        ]
    ).to_csv(CHECKS / "simulation_results.csv", index=False)
    frame.groupby("left_out").p.agg(
        units="size", p_min="min", p_max="max", p_above_005=lambda x: (x > 0.05).sum()
    ).to_csv(CHECKS / "simulation_sensitivity.csv")
    print(main_res, flush=True)


if __name__ == "__main__":
    main()
