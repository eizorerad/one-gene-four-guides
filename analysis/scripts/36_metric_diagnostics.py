"""Protocol metric-diagnostics-v1: the norm gate (A1) and the shared reference (A2).

Run inside an active Slurm allocation from the project root:
    python scripts/36_metric_diagnostics.py [--stages bridge,gate,budget,offsets,model] [--workers 4]
Every stage re-uses the frozen builders of scripts/27_run_alt_representation.py (H, A, B, C, D) and the frozen
depth residual; the bridges must reproduce the saved results before any new number is written.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import multiprocessing as mp
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar                                      # noqa: E402
from ogfg import metric_diagnostics as md                                       # noqa: E402
from ogfg import verdict_matrix as vm                                           # noqa: E402
from ogfg.common_direction import (LABELS, METRICS, Settings, compare_models, evaluate_real, fit_common,  # noqa: E402
                                   sample_weights, split_cells)
from ogfg.depth_adjust import residualise                                       # noqa: E402
from ogfg.io import load_yaml                                                   # noqa: E402
from ogfg.manifest import git_info, sha256_file                                 # noqa: E402

_spec = importlib.util.spec_from_file_location("alt27", ROOT / "scripts/27_run_alt_representation.py")
alt27 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(alt27)

COLUMNS = ("H", "A", "B", "C", "D", "depth")
COLUMN_CODE = {c: i for i, c in enumerate(COLUMNS)}
NAMED = ("CTBP1", "PDHA1", "RPL29")
SETUPS = {}
VALIDATION_OK = {}
PANEL_SIZES = []


# ---------------------------------------------------------------- features
def setup(rep, draw=None):
    key = (rep, draw)
    if key not in SETUPS:
        SETUPS[key] = alt27.representation_setup(rep, draw)
    return SETUPS[key]


def features(column, target, draw=None):
    """The frozen per-target dict of a column and the calibration cells' features (float64)."""
    G = alt27.G
    meta, cal, con, eva, Y, symbols, panel = (G[k] for k in ("meta", "cal", "con", "eva", "Y", "symbols", "panel"))
    rep = "H" if column == "depth" else column
    s = setup(rep, draw)
    if s["kind"] == "fixed":
        z, names = s["z"], s["names"]
    elif s["kind"] == "sets":
        column_index = symbols.get_loc(target) if target in symbols else None
        z, mask = ar.set_scores(Y, s["M"], column_index, cal, G["spec"]["programme_min_genes"])
        names = np.asarray(s["names"])[mask]
    else:                                                    # genes: as alt27.target_data
        column_index = symbols.get_loc(target) if target in symbols else None
        sub = Y[:, s["columns"]]
        drop = (int(np.flatnonzero(s["columns"] == column_index)[0])
                if column_index is not None and column_index in s["columns"] else None)
        ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
        rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
        allrows = np.concatenate([cal, con, eva, *rows])
        zz, mask = ar.gene_scores(sub, drop, cal, allrows)
        edges = np.cumsum([0, len(cal), len(con), len(eva), *[len(r) for r in rows]])
        part = [zz[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]
        d = {"target": target, "target_index": panel.index(target), "ids": ids,
             "cells": [meta.cell.iloc[r].to_numpy() for r in rows], "groups": part[3:],
             "names": s["names"][mask], "cal": part[0].mean(axis=0), "build": part[1].mean(axis=0),
             "eval": part[2].mean(axis=0)}
        return d, part[0], None
    if column == "depth":
        z, slope, _ = residualise(z, np.log2(meta.total_counts.to_numpy().astype(np.float64)), cal)
    else:
        slope = None
    d = ar.target_dict(target, panel, meta, z, names, cal, con, eva)
    return d, np.asarray(z[cal], dtype=np.float64), (z, slope)


# ---------------------------------------------------------------- tasks
def task_gate(args):
    column, target, draw = args
    t0 = time.monotonic()
    cfg = G_CFG["gate"]
    d, zcal, _ = features(column, target, draw)
    seed = ([G_CFG["seed"], G_CFG["seed_tags"]["placebo_gate"], d["target_index"]] if column == "H" else
            [G_CFG["seed"], G_CFG["seed_tags"]["placebo_gate"], d["target_index"], COLUMN_CODE[column], (draw or 0) + 1])
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    table = md.gate_guides(d, zcal, cfg["min_norm_z"], cfg["placebos_per_size"], rng,
                           len(alt27.G["con"]), len(alt27.G["eva"]))
    table.insert(0, "target", target)
    table.insert(0, "draw", -1 if draw is None else draw)
    table.insert(0, "column", column)
    table["calibration_cells"] = len(zcal)
    validation = None
    spec = cfg["validation"].get(column)
    if spec and (spec["targets"] == "all" or target in spec["targets"]):
        sizes = ([len(g) for g in d["groups"]] if spec["sizes"] == "all_guides" else
                 [PANEL_SIZES[0], PANEL_SIZES[len(PANEL_SIZES) // 2], PANEL_SIZES[-1]])
        vrng = np.random.default_rng(np.random.SeedSequence(
            [G_CFG["seed"], G_CFG["seed_tags"]["null_validation"], d["target_index"], COLUMN_CODE[column]]))
        validation = md.validate_null(zcal, sizes, spec["draws"], vrng, len(alt27.G["con"]), len(alt27.G["eva"]))
        validation.insert(0, "target", target)
        validation.insert(0, "column", column)
    return (table, validation), dict(task="gate", column=column, target=target, draw=draw, seconds=time.monotonic() - t0)


def part1_distances(d, n_main=120, n_ref=60, repeats=100, seed=20260908):
    """The notebook-01 design (ar.part1_measure) with the full 4 x 4 matrix of 1 - cos per repeat."""
    out = np.empty((repeats, 4, 4))
    for repeat in range(repeats):
        builds, refs = [], []
        for i, g in enumerate(d["groups"]):
            order = np.random.default_rng(np.random.SeedSequence([seed, d["target_index"], repeat, i])).permutation(len(g))
            refs.append(g[order[:n_ref]].mean(axis=0) - d["eval"])
            builds.append(g[order[n_ref:][:n_main]].mean(axis=0) - d["build"])
        a, b = np.vstack(builds), np.vstack(refs)
        norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
        out[repeat] = 1 - np.clip(np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0), -1, 1)
    return out


def task_part1(args):
    column, target = args
    t0 = time.monotonic()
    d, _, _ = features(column, target)
    dist = part1_distances(d)
    return (column, target, dist), dict(task="part1", column=column, target=target, seconds=time.monotonic() - t0)


def task_budget(args):
    target, = args
    t0 = time.monotonic()
    d, zcal, _ = features("H", target)
    frames = []
    for j, (name, spec) in enumerate(G_CFG["budget_placebo"]["designs"].items()):
        design = {"observed_part1": "observed", "observed_model": "observed", "shared_reference": "shared",
                  "model_zero": "model_zero"}[name]
        rng = np.random.default_rng(np.random.SeedSequence(
            [G_CFG["seed"], G_CFG["seed_tags"]["placebo_budget"], d["target_index"], j]))
        frame = md.budget_placebo(zcal, d["build"], d["eval"], spec["construction"], spec["reference"], design,
                                  G_CFG["budget_placebo"]["rounds"], rng, len(alt27.G["con"]), len(alt27.G["eva"]))
        frames.append(frame.assign(construction_name=name, target=target))
    return pd.concat(frames, ignore_index=True), dict(task="budget", target=target, seconds=time.monotonic() - t0)


def task_offsets(args):
    """Pool offsets (protocol §4.3) in H and the depth-slope bound (§4.4) in the depth column."""
    target, = args
    t0 = time.monotonic()
    G = alt27.G
    d, zcal, _ = features("H", target)
    tr = float(np.trace(np.cov(zcal, rowvar=False)))
    c, k, e = d["cal"], d["build"], d["eval"]
    n_c, n_k, n_e = len(G["cal"]), len(G["con"]), len(G["eva"])
    tr2 = md.trace_sigma2(zcal)
    r_eff = tr ** 2 / tr2
    across = np.sqrt(tr2 * (2 / n_c ** 2 + 1 / (n_c * n_k) + 1 / (n_c * n_e) + 1 / (n_k * n_e)))
    row = dict(target=target, features=len(c), tr_sigma=tr, tr_sigma2=tr2, r_eff=r_eff,
               noise_scale_120=tr / 120, noise_scale_60=tr / 60,
               predicted_shift_shared_cal_60_60=float(np.sqrt(r_eff) * 60 / n_c),
               predicted_shift_shared_con_120_60=float(np.sqrt(r_eff) * np.sqrt(120 * 60) / n_k),
               across_pool_sd_conditional_mean=float(across),
               across_pool_sd_in_null_sd_60_60=float(across / md.inner_null_sd(tr2, 60, 60, n_k, n_e)),
               cal_minus_con2=float((c - k) @ (c - k)), expected_cal_con2=tr * (1 / n_c + 1 / n_k),
               cal_minus_eva2=float((c - e) @ (c - e)), expected_cal_eva2=tr * (1 / n_c + 1 / n_e),
               con_minus_eva2=float((k - e) @ (k - e)), expected_con_eva2=tr * (1 / n_k + 1 / n_e),
               shared_term=float((c - k) @ (c - e)), expected_shared_term=tr / n_c,
               cosine_offsets=float((c - k) @ (c - e) / np.linalg.norm(c - k) / np.linalg.norm(c - e)))
    # depth: the shared term from the estimation error of the calibration-only slope
    dd, zcal_adj, (z_adj, slope) = features("depth", target)
    u = np.log2(G["meta"].total_counts.to_numpy().astype(np.float64))
    centred = u - u[G["cal"]].mean()
    ss = float(((centred[G["cal"]] - centred[G["cal"]].mean()) ** 2).sum())
    residual_var = zcal_adj.var(axis=0, ddof=2).sum()
    slope_error2 = residual_var / ss
    terms = []
    meta = G["meta"]
    for gid in dd["ids"]:
        rows = np.flatnonzero(meta.Guide.to_numpy() == gid)
        ug = centred[rows].mean()
        terms.append((ug - centred[G["con"]].mean()) * (ug - centred[G["eva"]].mean()) * slope_error2)
    row.update(depth_slope_error2=float(slope_error2), depth_shared_term_max=float(np.max(np.abs(terms))),
               depth_shared_term_median=float(np.median(np.abs(terms))))
    return pd.DataFrame([row]), dict(task="offsets", target=target, seconds=time.monotonic() - t0)


def task_model(args):
    """The frozen model of one target under the three placements (protocol §4.5)."""
    column, target = args
    t0 = time.monotonic()
    G = alt27.G
    cfg = Settings()
    d, _, extra = features(column, target)
    z = extra[0]
    mask = md.calibration_halves(G["meta"].Guide.to_numpy()[G["cal"]],
                                 np.random.default_rng(np.random.SeedSequence([G_CFG["seed"], G_CFG["seed_tags"]["calibration_halves"]])))
    cal_a = np.asarray(z[G["cal"][mask]], dtype=np.float64).mean(axis=0)
    cal_b = np.asarray(z[G["cal"][~mask]], dtype=np.float64).mean(axis=0)
    guides = G["meta"].Guide.to_numpy()
    zcal = np.asarray(z[G["cal"]], dtype=np.float64)
    roots = tuple(md.matrix_root(md.stratified_pool_cov(zcal, guides[G["cal"]], guides[G[pool]])) for pool in ("con", "eva"))
    weights = [sample_weights(len(g) - int(np.floor(cfg.fit_fraction * len(g))), d["target_index"], i, cfg)
               for i, g in enumerate(d["groups"])]
    observed, status, simulated = [], [], {p: [] for p in G_CFG["model_placements"]}
    for split in range(cfg.splits):
        fitting, assessment, _ = split_cells(d, split, cfg)
        model = fit_common(d, fitting, cfg.scenarios)
        real = evaluate_real(d, assessment, weights)
        observed.append(real.mean().to_frame().T.assign(split=split))
        status.extend(dict(split=split, scenario=s, status=model["reasons"][s]) for s in cfg.scenarios)
        if model["means"]:
            for placement in simulated:
                sim = md.simulate_split_placed(d, model, assessment, weights, cfg, placement, cal_a, cal_b, roots, split,
                                               G_CFG["seed_tags"]["matched_reference"])
                simulated[placement].append(sim.assign(split=split))
    observed = pd.concat(observed, ignore_index=True).assign(target=target)
    status = pd.DataFrame(status).assign(target=target)
    out = {}
    for placement, frames in simulated.items():
        sim = (pd.concat(frames, ignore_index=True).assign(target=target) if frames else
               pd.DataFrame(columns=["scenario", "simulation", "split", "target", *METRICS]))
        comparison, summary = compare_models(observed, sim, status)
        if len(sim):
            se = (sim.loc[sim.scenario == "original_norms"].groupby("split").same
                  .agg(lambda x: x.std(ddof=1) / np.sqrt(len(x))))
            summary["model_same_mc_se_median"] = np.where(summary.scenario == "original_norms", se.median(), np.nan)
        out[placement] = (comparison.assign(column=column, placement=placement),
                          summary.assign(column=column, placement=placement))
    return out, dict(task="model", column=column, target=target, seconds=time.monotonic() - t0)


def init_worker(cfg):
    global G_CFG
    G_CFG = cfg


def run_pool(function, tasks, workers, label):
    results, timings = [], []
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=init_worker, initargs=(G_CFG,)) as pool:
        for i, (result, timing) in enumerate(pool.imap_unordered(function, tasks), start=1):
            results.append(result)
            timings.append(timing)
            if i % 8 == 0 or i == len(tasks):
                print(f"{label}: {i}/{len(tasks)}", flush=True)
    return results, timings


# ---------------------------------------------------------------- assembly
def close(new, old, keys, columns, label, tol):
    a = new.set_index(keys).sort_index()[columns]
    b = old.set_index(keys).sort_index().loc[a.index, columns]
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    both_nan = np.isnan(av) & np.isnan(bv)
    diff = np.where(both_nan, 0.0, np.abs(av - bv))
    error = float(np.nanmax(diff)) if diff.size else 0.0
    ok = bool(np.isfinite(diff).all() and error <= tol and len(a) == len(b))
    return dict(bridge=label, records=len(a), maximum_absolute_error=error, tolerance=tol, passed=ok)


def gated_cells(gate, matrix, depth_targets, cfg):
    """Cells of rows 6, 8, 9, 10, 12 under the gate (protocol §3.5), per column."""
    rows = {6: "For most targets the question is undecidable",
            8: "The difference exceeds the common-direction model — for two targets",
            9: "There is a gene whose four guides agree",
            10: "Budget spreading improves direction for two targets",
            12: "Within a target the difference is often carried by one guide"}
    frozen = matrix.set_index("claim")
    out = []
    for column, key in [("H", "H"), ("A", "A"), ("B", "B"), ("C", "C"), ("D", "D"), ("depth", "depth-adjusted")]:
        g = gate.loc[gate.column == column]
        if g.empty:
            continue
        passes_target = g.groupby(["target", "draw"]).passes_used.all().groupby("target").all()
        unresolved = not bool(VALIDATION_OK.get(column, True))
        for number, claim in rows.items():
            old = frozen.loc[claim, key]
            note = ""
            if unresolved:
                out.append(dict(row=number, claim=claim, column=key, frozen=old, gated="unresolved calibration check",
                                changed=True, note="validation of the null failed (Amendment 1.3(a))"))
                continue
            if number in (8, 10):
                named = cfg["named"][f"row{number}"]
                failing = [t for t in named if not passes_target.get(t, True)]
                new = "unavailable" if failing else old
                note = ("failing named targets: " + ", ".join(failing)) if failing else "all named-target guides pass"
            elif number == 9:
                failing = [t for t in cfg["named"]["row9"] if not passes_target.get(t, True)]
                new = "unavailable" if failing else old
                note = ("RPL29 has a failing guide" if failing else "all RPL29 guides pass")
            elif number == 6:
                if column == "B":
                    new, note = "gate not evaluated", "B is gated only for CTBP1, PDHA1 and RPL29 (Amendment 1.4)"
                else:
                    if column == "depth":
                        frozen_v1 = depth_targets.loc[:, ("V1", "adjusted")].astype(str).eq("True")
                    else:
                        frozen_v1 = REP_VERDICTS[("V1", column)].astype(str).eq("True")
                    gated = [bool(frozen_v1[t]) if passes_target[t] else "unavailable" for t in passes_target.index]
                    new, detail = vm.at_least(gated, cfg["claim_minimum"]["row6"])
                    broader = sum(bool(frozen_v1[t]) or not passes_target[t] for t in passes_target.index)
                    note = (f"gated V1 {detail}; frozen V1 {int(frozen_v1.sum())} of 16; "
                            f"targets failing four-guide eligibility {int((~passes_target).sum())}; "
                            f"'V1 or not eligible' {broader} of 16")
            elif number == 12:
                if column not in ("H", "depth"):
                    new, note = old, "not tested in A–D"
                else:
                    ratio = depth_targets.loc[:, ("dominant_ratio", "unadjusted" if column == "H" else "adjusted")].astype(float)
                    verdicts = [(ratio[t] > 4) if passes_target[t] else "unavailable" for t in passes_target.index]
                    new, detail = vm.at_least(verdicts, cfg["claim_minimum"]["row12"])
                    single = int((g.groupby("target").passes_used.sum() == 1).sum())
                    note = f"R_t > 4: {detail}; targets with exactly one passing guide: {single}"
            out.append(dict(row=number, claim=claim, column=key, frozen=old, gated=new, changed=old != new, note=note))
    return pd.DataFrame(out)


def model_verdicts(summaries, cfg):
    rows = []
    for (column, placement), s in summaries.groupby(["column", "placement"]):
        envelope = s.set_index("target")
        for target, e in envelope.iterrows():
            v2 = bool(e.above_every_split_range == 20 and e.available_splits == 20)
            rows.append(dict(column=column, placement=placement, target=target, envelope=int(e.above_every_split_range),
                             above_own_range=int(e.above_own_range), same_gap_median=float(e.same_gap_median),
                             highest_upper_bound=float(e.highest_upper_bound), available_splits=int(e.available_splits),
                             V2=v2, V2_star=bool(v2 and abs(e.same_gap_median) < cfg["precision_gap"]),
                             row9_no_upper=bool(e.above_own_range == 0 and e.available_splits == 20)))
    table = pd.DataFrame(rows)
    frozen = table.loc[table.placement == "frozen"].set_index(["column", "target"])
    for placement in ("matched_reference", "split_calibration", "no_offset"):
        alt = table.loc[table.placement == placement].set_index(["column", "target"])
        for verdict in ("V2", "V2_star", "row9_no_upper"):
            frozen[f"{verdict}_{placement}"] = alt.loc[frozen.index, verdict]
            frozen[f"{verdict}_changed_{placement}"] = frozen[verdict] != alt.loc[frozen.index, verdict]
        frozen[f"same_gap_{placement}"] = alt.loc[frozen.index, "same_gap_median"]
    for verdict in ("V2", "V2_star", "row9_no_upper"):
        primary = frozen[f"{verdict}_changed_matched_reference"]
        any_other = frozen[f"{verdict}_changed_split_calibration"] | frozen[f"{verdict}_changed_no_offset"]
        frozen[f"{verdict}_reading"] = np.where(primary, "changed under the reference correction",
                                                np.where(any_other, "placement-sensitive", "robust to these placements"))
    frozen["gap_distance_to_threshold"] = frozen.same_gap_median.abs() - cfg["precision_gap"]
    return table, frozen.reset_index()


def main():
    global G_CFG, REP_VERDICTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/metric_diagnostics_v1.yml"))
    parser.add_argument("--stages", default="bridge,gate,budget,offsets,model")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job or "JobState=RUNNING" not in subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True):
        raise RuntimeError("Run inside an active Slurm allocation.")
    G_CFG = load_yaml(ROOT / args.config)
    stages = args.stages.split(",")
    workers = args.workers or G_CFG["workers"]
    spec27 = load_yaml(ROOT / "config/alt_representation_v1.yml")
    started, t0 = datetime.now(timezone.utc), time.monotonic()
    git = git_info()
    sources = [str(args.config), G_CFG["protocol"], G_CFG["decision"], "src/ogfg/metric_diagnostics.py",
               "scripts/36_metric_diagnostics.py", "scripts/27_run_alt_representation.py", "src/ogfg/alt_representation.py",
               "src/ogfg/common_direction.py", "src/ogfg/depth_adjust.py", "src/ogfg/verdict_matrix.py",
               "config/alt_representation_v1.yml"]
    for relative in sources:
        committed = subprocess.check_output(["git", "show", git["commit"] + ":./" + relative], cwd=ROOT)
        assert committed == (ROOT / relative).read_bytes(), f"Commit source first: {relative}"
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_metric_diagnostics_v1"
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True)
    inputs = {}
    for name in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin", "counts_csc_p.float64.bin"):
        relative = f"data/interim/K562_Day14_CRISPRi/{name}"
        digest = sha256_file(ROOT / relative)
        sibling = ROOT / (relative + ".sha256")
        assert not sibling.exists() or sibling.read_text().split()[0] == digest, relative
        inputs[relative] = digest
    bridge_files = {
        "H_part1": G_CFG["bridges"]["H_run"] + "/part1.csv", "H_comparison": G_CFG["bridges"]["H_run"] + "/comparison.csv",
        "depth_part1": G_CFG["bridges"]["depth_run"] + "/part1.csv",
        "depth_comparison": G_CFG["bridges"]["depth_run"] + "/comparison.csv.gz",
        "signal_noise": G_CFG["bridges"]["signal_noise"],
        "matrix": G_CFG["bridges"]["part3_matrix"] + "/t8_matrix.csv",
        "rep_verdicts": G_CFG["bridges"]["part3_matrix"] + "/t2_representation_verdicts.csv",
        "depth_targets": G_CFG["bridges"]["part3_matrix"] + "/t4_depth_targets.csv"}
    for relative in bridge_files.values():
        digest = sha256_file(ROOT / relative)
        sibling = ROOT / (relative + ".sha256")
        assert not sibling.exists() or sibling.read_text().split()[0] == digest, relative
        inputs[relative] = digest
    for s in spec27["representations"].values():
        if s.get("source"):
            inputs[s["source"]] = sha256_file(ROOT / s["source"])
    inputs.update({s: sha256_file(ROOT / s) for s in sources + ["config/cohort.yml"]})
    record = dict(run_id=run_id, analysis=G_CFG["analysis_id"], status="running", git=git, command=[sys.executable, *sys.argv],
                  stages=stages, parameters=G_CFG, inputs=inputs, started_utc=started.isoformat(),
                  environment=dict(python=sys.version, packages={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "pyyaml"]},
                                   lock_sha256=sha256_file(ROOT / "envs/lock-2026-09-08.txt")),
                  resources=dict(cluster="MBZUAI", slurm_job_id=job, node=socket.gethostname(), workers=workers,
                                 partition=os.environ.get("SLURM_JOB_PARTITION")))
    alt27.write_json(out / "manifest.json", record)

    audit = alt27.prepare(spec27)
    print("prepared", audit, flush=True)
    panel = alt27.G["panel"]
    meta = alt27.G["meta"]
    PANEL_SIZES[:] = sorted(int(n) for n in meta.loc[meta.target.isin(panel)].groupby("Guide").size())
    assert len(PANEL_SIZES) == 64
    timings, bridges = [], []
    saved = {k: (pd.read_csv(ROOT / v, header=[0, 1], index_col=0) if k in ("rep_verdicts", "depth_targets") else
                 pd.read_csv(ROOT / v)) for k, v in bridge_files.items()}
    REP_VERDICTS = saved["rep_verdicts"]
    depth_targets = saved["depth_targets"]

    # ---- bridges and the per-guide part-1 matrices (H and depth)
    results, t = run_pool(task_part1, [(c, tg) for c in ("H", "depth") for tg in panel], workers, "part1")
    timings += t
    dist = {(c, tg): m for c, tg, m in results}
    p1 = pd.DataFrame([dict(column=c, target=tg, **{k: v for k, v in md.available_arms(m, [True] * 4).items()})
                       for (c, tg), m in dist.items()])
    old = saved["H_part1"].loc[saved["H_part1"].representation == "H"]
    bridges.append(close(p1.loc[p1.column == "H"], old, ["target"], ["same", "other", "E"], "H part 1 = alt_representation_v1_H", 1e-9))
    old = saved["depth_part1"].loc[saved["depth_part1"].variant == "adjusted"]
    bridges.append(close(p1.loc[p1.column == "depth"], old, ["target"], ["same", "other", "E"], "depth part 1 = depth run (adjusted)", 1e-9))
    per_guide = pd.DataFrame([dict(target=tg, guide=LABELS[i], same_observed=float(np.diagonal(m, axis1=1, axis2=2)[:, i].mean()))
                              for (c, tg), m in dist.items() if c == "H" for i in range(4)])
    bridges.append(close(per_guide, saved["signal_noise"], ["target", "guide"], ["same_observed"],
                         "H per-guide same = two_for_all part 1 signal_noise", 1e-5))     # Amendment 3 (consultation 011)
    rows = per_guide.merge(saved["signal_noise"][["target", "guide", "same_observed"]], on=["target", "guide"],
                           suffixes=("_harness", "_notebook"), validate="one_to_one")
    rows["absolute_difference"] = (rows.same_observed_harness - rows.same_observed_notebook).abs()
    rows["worst"] = rows.absolute_difference.eq(rows.absolute_difference.max())
    rows.to_csv(out / "bridge_per_guide_same.csv", index=False)
    pd.DataFrame(bridges).to_csv(out / "bridges.csv", index=False)
    if not all(b["passed"] for b in bridges):
        record.update(status="failed", reason="bridge failed", finished_utc=datetime.now(timezone.utc).isoformat())
        alt27.write_json(out / "manifest.json", record)
        raise SystemExit("Bridge failed: " + str([b for b in bridges if not b["passed"]]))

    tables = {}
    if "gate" in stages:
        tasks = [(c, tg, None) for c in ("H", "A", "C", "D", "depth") for tg in panel]
        tasks += [("B", tg, draw) for draw in range(spec27["representations"]["B"]["draws"]) for tg in NAMED]
        for c in ("A", "B", "C", "D"):              # shared setups are built once, before the fork
            if c == "B":
                for draw in range(spec27["representations"]["B"]["draws"]):
                    setup("B", draw)
            else:
                setup(c)
        setup("H")
        results, t = run_pool(task_gate, tasks, workers, "gate")
        timings += t
        gate = pd.concat([r[0] for r in results], ignore_index=True).sort_values(["column", "draw", "target", "guide"]).reset_index(drop=True)
        validation = pd.concat([r[1] for r in results if r[1] is not None], ignore_index=True)
        vcfg = G_CFG["gate"]["validation"]
        check_rows = []
        for column, v in validation.groupby("column"):
            check_rows.append(dict(column=column, **md.validation_verdict(v, vcfg["se_multiple"],
                                                                         vcfg["pooled_variance_floor"], vcfg["per_size_sd_floor"])))
        check = pd.DataFrame(check_rows)
        VALIDATION_OK.update(dict(zip(check.column, check.passed)))
        se_limit = G_CFG["gate"]["conditional_placebo_check_se"]
        gate["placebo_check_passed"] = gate.placebo_mean_check_z.abs() <= se_limit
        gate["passes_used"] = gate.passes
        gate["status_differs_emp"] = gate.passes != gate.passes_emp
        conditional = (gate.groupby("column").agg(units=("placebo_check_passed", "size"),
                                                   placebo_checks_passed=("placebo_check_passed", "sum"),
                                                   max_abs_check_z=("placebo_mean_check_z", lambda x: x.abs().max()),
                                                   status_differs_emp=("status_differs_emp", "sum")).reset_index())
        tables.update(gate_guides=gate, null_validation=check, null_validation_draws=validation,
                      placebo_conditional_check=conditional)
        targets = (gate.groupby(["column", "draw", "target"])
                   .agg(guides_passing=("passes_used", "sum"), all_pass=("passes_used", "all"),
                        min_z=("z", "min")).reset_index())
        tables["gate_targets"] = targets
        cells = gated_cells(gate, saved["matrix"], depth_targets, G_CFG)
        tables["matrix_gated"] = cells
        # signal-to-noise relation over passing / failing guides of H
        sn = saved["signal_noise"].merge(gate.loc[gate.column == "H", ["target", "guide", "passes_used", "z"]],
                                         on=["target", "guide"], validate="one_to_one")
        rel = []
        for label, part in [("all", sn), ("passing", sn.loc[sn.passes_used]), ("failing", sn.loc[~sn.passes_used])]:
            defined = len(part) >= 3 and part.same_predicted.std() > 0 and part.same_observed.std() > 0
            r = float(np.corrcoef(part.same_predicted, part.same_observed)[0, 1]) if defined else np.nan
            rel.append(dict(guides=label, n=len(part), r=r if defined else "unavailable",
                            predicted_min=part.same_predicted.min(), predicted_max=part.same_predicted.max(),
                            signed_mean_error=float((part.same_predicted - part.same_observed).mean()),
                            mean_abs_difference=float((part.same_predicted - part.same_observed).abs().mean())))
        rel = pd.DataFrame(rel)
        rel["correlation_survives"] = [("unavailable" if not isinstance(r, float) else bool(r >= G_CFG["sn_relation_min_r"]))
                                       if g == "passing" else "" for g, r in zip(rel.guides, rel.r)]
        tables["sn_relation"] = rel
        # part 1 over passing guides (H and depth)
        rows = []
        for (column, target), m in dist.items():
            g = gate.loc[(gate.column == column) & (gate.target == target)].sort_values("guide")
            available = g.passes_used.to_numpy()
            gated = md.available_arms(m, available)
            full = md.available_arms(m, [True] * 4)
            rows.append(dict(column=column, target=target, passing=int(available.sum()), same=full["same"], E=full["E"],
                             same_passing=gated["same"], other_passing=gated["other"], E_passing=gated["E"],
                             same_passing_above_075=bool(gated["same"] > 0.75) if np.isfinite(gated["same"]) else np.nan))
        tables["part1_gated"] = pd.DataFrame(rows)

    if "budget" in stages:
        results, t = run_pool(task_budget, [(tg,) for tg in panel], workers, "budget")
        timings += t
        units = pd.concat(results, ignore_index=True)
        tables["budget_placebo_units"] = units
        summary = []
        for (name, target), u in units.groupby(["construction_name", "target"]):
            summary.append(dict(construction=name, target=target, **md.summarise_placebo(u)))
        for name, u in units.groupby("construction_name"):
            summary.append(dict(construction=name, target="panel", **md.summarise_placebo(u)))
        summary = pd.DataFrame(summary)
        tol = G_CFG["budget_placebo"]["tolerance"]
        summary["no_departure_detected"] = ((summary.mean_z.abs() <= tol["abs_mean_z"])
                                            & (summary.fraction_above_1645 <= tol["max_fraction_above_1645"]))
        tables["budget_placebo_summary"] = summary

    if "offsets" in stages:
        results, t = run_pool(task_offsets, [(tg,) for tg in panel], workers, "offsets")
        timings += t
        tables["pool_offsets"] = pd.concat(results, ignore_index=True)

    if "model" in stages:
        results, t = run_pool(task_model, [(c, tg) for c in ("H", "depth") for tg in panel], workers, "model")
        timings += t
        comparisons = pd.concat([v[0] for r in results for v in r.values()], ignore_index=True)
        summaries = pd.concat([v[1] for r in results for v in r.values()], ignore_index=True)
        numeric = ["model_E", "E_q05", "E_q95", "model_same", "model_other", "observed_E", "observed_same", "same_gap"]
        for column, old, label in [("H", saved["H_comparison"].loc[saved["H_comparison"].representation == "H"], "H model = alt_representation_v1_H"),
                                   ("depth", saved["depth_comparison"].loc[saved["depth_comparison"].variant == "adjusted"], "depth model = depth run (adjusted)")]:
            new = comparisons.loc[(comparisons.column == column) & (comparisons.placement == "frozen")]
            bridges.append(close(new, old, ["target", "split", "scenario"], numeric, label, 1e-10))
        pd.DataFrame(bridges).to_csv(out / "bridges.csv", index=False)
        if not all(b["passed"] for b in bridges):
            record.update(status="failed", reason="model bridge failed", finished_utc=datetime.now(timezone.utc).isoformat())
            alt27.write_json(out / "manifest.json", record)
            raise SystemExit("Model bridge failed: " + str([b for b in bridges if not b["passed"]]))
        envelopes = []
        for (column, placement), c in comparisons.groupby(["column", "placement"]):
            e = ar.envelope(c).reset_index().assign(column=column, placement=placement)
            envelopes.append(e)
        verdicts, readings = model_verdicts(pd.concat(envelopes, ignore_index=True), G_CFG)
        tables.update(model_comparison=comparisons, model_summary=summaries, model_verdicts=verdicts, model_readings=readings)
        zero = (comparisons.loc[comparisons.scenario == "zero"].groupby(["column", "placement", "target"]).model_same.median()
                .unstack("placement").reset_index())
        tables["model_zero_same"] = zero
        # rows 8 and 9 recomputed under each placement (named-target rule)
        cell_rows = []
        for (column, placement), v in verdicts.groupby(["column", "placement"]):
            v = v.set_index("target")
            row8, d8 = vm.named_targets({t: v.loc[t, "V2_star"] for t in G_CFG["named"]["row8"]})
            row9, d9 = vm.named_targets({t: v.loc[t, "row9_no_upper"] for t in G_CFG["named"]["row9"]})
            cell_rows += [dict(column=column, placement=placement, row=8, cell=row8, detail=d8),
                          dict(column=column, placement=placement, row=9, cell=row9, detail=d9)]
        tables["model_cells"] = pd.DataFrame(cell_rows)

    big = {"budget_placebo_units", "model_comparison", "null_validation_draws"}
    for name, table in tables.items():
        path = out / (f"{name}.csv.gz" if name in big else f"{name}.csv")
        table.to_csv(path, index=False)
    pd.DataFrame(bridges).to_csv(out / "bridges.csv", index=False)
    pd.DataFrame(timings).to_csv(out / "timings.csv", index=False)
    outputs = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".sha256"):
            digest = sha256_file(path)
            path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
            outputs[path.name] = digest
    assert {s: sha256_file(ROOT / s) for s in inputs} == inputs, "Inputs changed during execution."
    record.update(status="complete", outputs=outputs, audit=audit, bridges=bridges,
                  finished_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - t0)
    alt27.write_json(out / "manifest.json", record)
    (out / "manifest.json.sha256").write_text(f"{sha256_file(out / 'manifest.json')}  manifest.json\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
