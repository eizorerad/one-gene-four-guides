"""C2 envelope calibration (frozen design v2, decision 207): outer replicates of the K562 panel under the fitted
common-direction model, each through the unchanged historical procedure.

Per outer replicate: one draw of control indices (pool x control Guide, from all NT cells of each Guide; shared by the 16
targets; `SeedSequence([20261028, 18000 + w, replicate])`), and per target and guide the guide cells - the population mean
(NT baseline + strength x axis of the target's generating model) plus the guide's residual vectors resampled with
replacement at its real count, each guide on its own stream `[20261028, 18000 + w, replicate, target_index, guide]`
(design v2 §7; the same formula as the frozen `p4_k562_envelope.outer_dataset`, pinned by a test). Then
`common_direction.run_target` with the panel's settings, `compare_models`, `verdicts`. World w: 0 primary (H, fitted
amplitudes), 1 S1 (H, original norms), 2 depth-adjusted (fitted amplitudes; only after its reproduction gate passed).
`ENVELOPE_INTEGRATION=1` runs the single integration replicate of design v2 §6 on its own tag (18900 + w) - a check of
the wiring, recorded but never part of the calibration. Nothing here reads a C2 response vector.

    ENVELOPE_WORLD=primary ENVELOPE_REPS=0-99 MS_WORKERS=8 python scripts/p4/c2_envelope_calibration.py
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

DECISION = "docs/decisions/207-c2-frozen.md"
DESIGN = "docs/protocol/p4-c2-k562-envelope-calibration-v2.md"
CONFIG = "config/panel_common_direction_v1.yml"
REPRO = {"primary": "results/runs/20261027T224810Z_p4_c2_envelope_reproduce", "norms": "results/runs/20261027T224810Z_p4_c2_envelope_reproduce"}
WORLDS = {"primary": (0, "fitted"), "norms": (1, "norms"), "depth": (2, "fitted")}
K562 = "data/interim/K562_Day14_CRISPRi"
SOURCES = ["scripts/p4/c2_envelope_calibration.py", "src/ogfg/p4_k562_envelope.py", "src/ogfg/p4_k562_envelope_depth.py",
           "src/ogfg/common_direction.py", "src/ogfg/alt_representation.py", "src/ogfg/depth_adjust.py", "src/ogfg/io.py",
           "src/ogfg/run_record.py", DECISION, DESIGN]
SEED = 20261028
WORKERS = int(os.environ.get("MS_WORKERS", "1"))
DATA = MODELS = CFG = None


def guide_cells(model, i, rng, strengths):
    """Guide i's outer cells: `outer_dataset`'s formula on guide i's own stream."""
    a = model["amplitudes"] if strengths == "fitted" else model["norms"]
    mean = model["mu"] + (a[i] * model["axis"] if model["identified"] else 0.0)
    res = model["residuals"][i]
    return mean + res[rng.integers(0, len(res), size=len(res))]


def outer_target(d, model, indices, w, rep, strengths, tag_base):
    groups = [guide_cells(model, i, np.random.default_rng(np.random.SeedSequence([SEED, tag_base + w, rep, d["target_index"], i])),
                          strengths) for i in range(len(model["residuals"]))]
    out = dict(d, groups=groups)
    for k, key in env.POOLS:
        out[key] = model["nt"][indices[k]].mean(axis=0)
    return out


def one_task(args):
    w, rep, target, strengths, tag_base = args
    d, model = DATA[target], MODELS[target]
    indices = env.control_indices(np.random.default_rng(np.random.SeedSequence([SEED, tag_base + w, rep])), d)
    tables, _ = cd.run_target(outer_target(d, model, indices, w, rep, strengths, tag_base), CFG)
    comparison, summary = cd.compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])
    return rep, target, comparison, summary


def main():
    global DATA, MODELS, CFG
    world = os.environ["ENVELOPE_WORLD"]
    w, strengths = WORLDS[world]
    integration = os.environ.get("ENVELOPE_INTEGRATION") == "1"
    tag_base = 18900 if integration else 18000
    lo, hi = (0, 0) if integration else map(int, os.environ["ENVELOPE_REPS"].split("-"))
    if not (ROOT / DECISION).exists() or not (ROOT / (DECISION + ".sha256")).exists():
        raise SystemExit("decision 207 is required")
    spec = load_yaml(ROOT / CONFIG)
    CFG = cd.Settings(**spec["settings"])
    gate = sorted((ROOT / "results/runs").glob("*_p4_c2_envelope_depth_reproduce")) if world == "depth" else [ROOT / REPRO[world]]
    gate = [g for g in gate if (g / "manifest.json.sha256").exists()]
    if not gate:
        raise SystemExit(f"world {world}: its reproduction gate has no certified run")
    verify_manifest(gate[-1] / "manifest.json")
    inputs = [f"{gate[-1].relative_to(ROOT)}/manifest.json", CONFIG, "config/cohort.yml",
              "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt"] + \
             [f"{K562}/{n}" for n in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
                                      "counts_csc_x.int32.bin")]
    name = f"p4_c2_envelope_{'integration' if integration else 'calibration'}_{world}"
    with RunRecord(name, inputs, SOURCES, dict(world=world, w=w, strengths=strengths, replicates=[lo, hi], seed=SEED,
                   tag_base=tag_base, integration=integration, settings=spec["settings"], gate=gate[-1].name),
                   seconds=10 * 3600) as run:
        t0 = time.time()
        if world == "depth":
            from ogfg import p4_k562_envelope_depth as envd
            DATA, panel = envd.prepare_depth_with_controls(ROOT)
        else:
            DATA, _, _ = env.prepare_with_controls(ROOT, spec["targets"], CFG)
            panel = spec["targets"]
        MODELS = {t: env.generating_model(DATA[t]) for t in panel}
        status = pd.DataFrame([dict(target=t, identified=MODELS[t]["identified"],
                                    **{f"amplitude_g{i + 1}": a for i, a in enumerate(MODELS[t]["amplitudes"])},
                                    **{f"norm_g{i + 1}": a for i, a in enumerate(MODELS[t]["norms"])}) for t in panel])
        save_csv(run.dir / "generating_models.csv", status)
        tasks = [(w, rep, t, strengths, tag_base) for rep in range(lo, hi + 1) for t in panel]
        rows = []
        by_rep = {}
        with ProcessPoolExecutor(WORKERS) as pool:
            for rep, target, comparison, summary in pool.map(one_task, tasks, chunksize=1):
                by_rep.setdefault(rep, []).append((comparison, summary))
                if len(by_rep[rep]) == len(panel):
                    comp = pd.concat([c for c, _ in by_rep[rep]], ignore_index=True)
                    summ = pd.concat([s for _, s in by_rep[rep]], ignore_index=True)
                    v = env.verdicts(comp, summ)
                    if len(v) != len(panel):
                        raise RuntimeError(f"replicate {rep}: {len(v)} targets in the verdicts")
                    rows += [dict(world=world, replicate=rep, **r) for r in v.to_dict("records")]
                    del by_rep[rep]
                    print(f"replicate {rep} done {time.time() - t0:.0f}s", flush=True)
        per = pd.DataFrame(rows)
        save_csv(run.dir / "per_replicate_targets.csv.gz", per)
        counts = per.groupby("replicate").agg(N_raw=("V2", "sum"), N_q=("V2_star", "sum"),
                                              incomplete=("available", lambda a: int((a < 20).sum()))).reset_index()
        save_csv(run.dir / "per_replicate_counts.csv", counts)
        write_json(run.dir / "summary.json", dict(replicates=int(len(counts)), seconds=time.time() - t0,
                                                   integration=integration))
        run.finish(dict(replicates=int(len(counts)), integration=integration))


if __name__ == "__main__":
    main()
