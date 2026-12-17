"""Protocol alt-representation-v1: the unchanged criterion in representations H (bridge), A, B, C, D.

Run inside an active Slurm allocation from the project root, one or more representations per call:
    python scripts/27_run_alt_representation.py --representations H
Each call writes its own run directory with a manifest. H must reproduce the saved notebook-01, panel_v1 and
guide_transfer_v1 results before any alternative is read.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import alt_representation as ar
from ogfg.common_direction import Settings, run_target as model_target, compare_models
from ogfg.guide_transfer import run_target as transfer_target, summaries as transfer_summaries
from ogfg.io import load_cells, load_counts_csc, load_genes, load_yaml, read_gmt
from ogfg.manifest import git_info, sha256_file

G = {}          # state shared with the forked workers


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def prepare(spec):
    """Cells, pools and log-normalised expression of all transcriptome-measurable genes (selected cells only)."""
    source = ROOT / "data/interim/K562_Day14_CRISPRi"
    metadata = load_cells(source)
    genes = load_genes(source)["gene"]
    cohort = load_yaml(ROOT / "config/cohort.yml")["genes"]
    panel = sorted(cohort)
    for target in panel:
        observed = metadata.loc[metadata.target == target].groupby("Guide").size().to_dict()
        assert observed == {g["guide_id"]: g["cells_published"] for g in cohort[target]["guides"]}
    pool_all = ar.control_pools(metadata, spec["seed"])
    selected = (metadata.is_control | metadata.target.isin(panel)).to_numpy()
    meta = metadata.loc[selected].reset_index(drop=True)
    pool = pool_all.loc[selected].reset_index(drop=True)
    cal, con, eva = [np.flatnonzero(pool == p) for p in ("calibration", "construction", "evaluation")]
    counts = load_counts_csc(source)
    X = counts[:, selected].T.tocsr()
    del counts
    assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), meta.total_counts.to_numpy())
    usable = ar.measurable(X, cal, spec["detection_fraction"])
    columns = np.flatnonzero(usable)
    Y = ar.log_normalise(X[:, columns], meta.total_counts.to_numpy())
    del X
    symbols = pd.Index(genes.iloc[columns])
    capture_targets = sorted(metadata.loc[~metadata.is_control, "target"].unique())
    G.update(meta=meta, cal=cal, con=con, eva=eva, Y=Y, symbols=symbols, panel=panel,
             capture_targets=capture_targets, spec=spec)
    return dict(source_cells=len(metadata), selected_cells=len(meta), genes=len(genes),
                transcriptome_measurable=int(usable.sum()), calibration=len(cal), construction=len(con),
                evaluation=len(eva), capture_targets=len(capture_targets))


def hallmark_sets():
    return {p: set(m) for p, m in read_gmt(ROOT / G["spec"]["representations"]["H"]["source"]).items()}


def representation_setup(rep, draw=None):
    """Feature definition shared by all targets of one representation (and one draw for B)."""
    spec, symbols = G["spec"]["representations"][rep], G["symbols"]
    all_measurable = np.ones(len(symbols), dtype=bool)
    if rep == "H":
        M, names = ar.membership_matrix(hallmark_sets(), symbols, all_measurable)
        return dict(kind="sets", M=M, names=names)
    if rep == "B":
        H, hnames = ar.membership_matrix(hallmark_sets(), symbols, all_measurable)
        sizes = dict(zip(hnames, H.sum(axis=0).astype(int)))
        universe = np.asarray(symbols[H.any(axis=1)])
        sets = ar.random_sets(sizes, universe, draw, G["spec"]["seed"])
        M, names = ar.membership_matrix(sets, symbols, all_measurable)
        assert (M.sum(axis=0) == np.array([sizes[n] for n in names])).all()
        return dict(kind="sets", M=M, names=names, universe=len(universe))
    if rep == "C":
        sets = ar.size_filtered(read_gmt(ROOT / spec["source"]), set(symbols), spec["min_members"], spec["max_members"])
        M, names = ar.membership_matrix(sets, symbols, all_measurable)
        return dict(kind="sets", M=M, names=names, sets_after_filter=len(names))
    if rep == "D":
        H, _ = ar.membership_matrix(hallmark_sets(), symbols, all_measurable)
        genes = np.flatnonzero(H.any(axis=1))
        return dict(kind="genes", columns=genes, names=np.asarray(symbols[genes]))
    if rep == "A":
        keep = ~np.asarray(symbols.isin(G["capture_targets"]))
        Ycal = G["Y"][G["cal"]][:, keep].toarray().astype(np.float64)
        nonconstant = Ycal.std(axis=0, ddof=1) > 0
        keep[np.flatnonzero(keep)[~nonconstant]] = False
        axes = ar.pca_axes(Ycal[:, nonconstant], spec["components"])
        scores = ar.project(G["Y"][:, keep], axes)
        z = scores / scores[G["cal"]].std(axis=0, ddof=1)
        names = [f"PC{i + 1:02d}" for i in range(spec["components"])]
        return dict(kind="fixed", z=z, names=names, genes=int(keep.sum()),
                    explained=axes["explained"], loadings=pd.DataFrame(axes["loadings"], index=G["symbols"][keep], columns=names))
    raise ValueError(rep)


def target_data(setup, target):
    meta, cal, con, eva, Y, symbols = (G[k] for k in ("meta", "cal", "con", "eva", "Y", "symbols"))
    panel = G["panel"]
    if setup["kind"] == "fixed":
        return ar.target_dict(target, panel, meta, setup["z"], setup["names"], cal, con, eva)
    column = symbols.get_loc(target) if target in symbols else None
    if setup["kind"] == "sets":
        z, mask = ar.set_scores(Y, setup["M"], column, cal, G["spec"]["programme_min_genes"])
        return ar.target_dict(target, panel, meta, z, np.asarray(setup["names"])[mask], cal, con, eva)
    # genes: densify only the controls and this target's cells
    sub = Y[:, setup["columns"]]
    drop = int(np.flatnonzero(setup["columns"] == column)[0]) if column is not None and column in setup["columns"] else None
    ids = sorted(meta.loc[meta.target == target, "Guide"].unique())
    rows = [np.flatnonzero(meta.Guide.to_numpy() == g) for g in ids]
    allrows = np.concatenate([cal, con, eva, *rows])
    z, mask = ar.gene_scores(sub, drop, cal, allrows)
    edges = np.cumsum([0, len(cal), len(con), len(eva), *[len(r) for r in rows]])
    part = [z[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]
    return {"target": target, "target_index": panel.index(target), "ids": ids,
            "cells": [meta.cell.iloc[r].to_numpy() for r in rows], "groups": part[3:],
            "names": setup["names"][mask], "cal": part[0].mean(axis=0), "build": part[1].mean(axis=0),
            "eval": part[2].mean(axis=0)}


def run_one(task):
    """One representation (and draw) x one target: part 1, model, transfer; returns small tables."""
    rep, draw, target = task
    t0 = time.monotonic()
    setup = G["setups"][(rep, draw)]
    d = target_data(setup, target)
    cfg = G["cfg"]
    p1 = ar.part1_measure(d, d["target_index"], **{k: v for k, v in zip(("n_main", "n_ref", "repeats"),
                                                                       (G["spec"]["part1"]["construction"], G["spec"]["part1"]["reference"], G["spec"]["part1"]["repeats"]))})
    tables, orders = model_target(d, cfg)
    comparison, summary = compare_models(tables["observed_summary"], tables["simulations"], tables["model_status"])
    # the transfer reads the model's cell order, partitions and split orders from files; keep them node-local
    with tempfile.TemporaryDirectory(prefix=f"alt_{rep}_{target}_") as tmp:
        folder = Path(tmp)
        tables["cell_index"].to_csv(folder / "cell_index.csv", index=False)
        tables["observed_partitions"].to_csv(folder / "observed_partitions.csv", index=False)
        np.savez(folder / "split_orders.npz", **orders)
        transfer = transfer_target(d, cfg, folder)
    partitions = transfer["partitions"].assign(target=target)
    heldout, target_split, tsummary = transfer_summaries(partitions)
    tag = dict(representation=rep, draw=-1 if draw is None else draw)
    part1 = pd.DataFrame([dict(target=target, features=len(d["names"]), same=p1["same"], other=p1["other"], E=p1["E"])])
    out = {"part1": part1, "comparison": comparison, "model_summary": summary,
           "transfer_target_split": target_split, "transfer_summary": tsummary,
           "transfer_heldout_split": heldout,
           "panel_bridge": transfer["panel_bridge"].assign(target=target)}
    out = {k: v.assign(**tag) for k, v in out.items()}
    return out, dict(**tag, target=target, features=len(d["names"]), seconds=time.monotonic() - t0)


def bridge(results, spec):
    """H against the saved notebook-01, panel_v1 and guide_transfer_v1 tables."""
    checks = []
    old = pd.read_csv(ROOT / spec["bridge"]["part1"]).set_index("target")
    new = results["part1"].set_index("target")
    for metric in ("same", "other", "E"):
        checks.append(dict(check=f"part1 {metric} = notebook 01", max_abs_difference=float((new[metric] - old.loc[new.index, metric]).abs().max()), tolerance=1e-5))
    key = ["target", "split", "scenario"]
    old = pd.read_csv(ROOT / spec["bridge"]["model"]).set_index(key).sort_index()
    new = results["comparison"].set_index(key).sort_index()
    numeric = [c for c in old.columns if c != "status" and pd.api.types.is_numeric_dtype(old[c])]
    assert (old.status == new.loc[old.index, "status"]).all()
    diff = (new.loc[old.index, numeric] - old[numeric]).abs().max().max()
    checks.append(dict(check="model comparison = panel_v1", max_abs_difference=float(diff), tolerance=1e-10))
    key = ["target", "k", "level"] + (["heldout"] if "heldout" in old.columns else [])
    old = pd.read_csv(ROOT / spec["bridge"]["transfer"])
    new = results["transfer_summary"]
    merged = old.merge(new, on=[c for c in ["target", "k", "level", "heldout"] if c in old.columns], suffixes=("_old", ""), how="left")
    columns = [c for c in old.columns if c.endswith(("_median", "_min", "_max", "_splits")) and c in new.columns]
    diff = max(float(np.nanmax(np.abs(merged[c].to_numpy(float) - merged[c + "_old"].to_numpy(float)))) for c in columns)
    checks.append(dict(check="transfer summary = guide_transfer_v1", max_abs_difference=diff, tolerance=1e-10))
    frame = pd.DataFrame(checks)
    frame["passed"] = frame.max_abs_difference <= frame.tolerance
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/alt_representation_v1.yml"))
    parser.add_argument("--representations", default="H")
    parser.add_argument("--targets", default="all")
    parser.add_argument("--workers", type=int, default=None,
                        help="process count (default: the config's); not a protocol parameter")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job or "JobState=RUNNING" not in subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True):
        raise RuntimeError("Run inside an active Slurm allocation.")
    spec = load_yaml(ROOT / args.config)
    reps = args.representations.split(",")
    workers = args.workers or spec["workers"]
    started, t0 = datetime.now(timezone.utc), time.monotonic()
    git = git_info()
    sources = [str(args.config), spec["protocol"], "src/ogfg/alt_representation.py", "scripts/27_run_alt_representation.py",
               "src/ogfg/common_direction.py", "src/ogfg/guide_transfer.py"]
    for relative in sources:
        committed = subprocess.check_output(["git", "show", git["commit"] + ":./" + relative], cwd=ROOT)
        assert committed == (ROOT / relative).read_bytes(), f"Commit source first: {relative}"
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_alt_representation_v1_" + "".join(reps)
    out = ROOT / "results/runs" / run_id
    out.mkdir(parents=True)
    inputs = {}
    for rep in reps:
        source = spec["representations"][rep].get("source")
        if source:
            inputs[source] = sha256_file(ROOT / source)
    for name in ("cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_x.int32.bin", "counts_csc_p.float64.bin"):
        relative = f"data/interim/K562_Day14_CRISPRi/{name}"
        digest = sha256_file(ROOT / relative)
        sibling = ROOT / (relative + ".sha256")
        assert not sibling.exists() or sibling.read_text().split()[0] == digest, relative
        inputs[relative] = digest
    if "H" in reps:
        for relative in spec["bridge"].values():
            inputs[relative] = sha256_file(ROOT / relative)
    inputs.update({s: sha256_file(ROOT / s) for s in sources + ["config/cohort.yml"]})
    record = dict(run_id=run_id, analysis=spec["analysis_id"], status="running", git=git, command=[sys.executable, *sys.argv],
                  representations=reps, parameters=spec, inputs=inputs, started_utc=started.isoformat(),
                  environment=dict(python=sys.version, packages={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "pyyaml"]},
                                   lock_sha256=sha256_file(ROOT / "envs/lock-2026-09-08.txt")),
                  resources=dict(cluster="MBZUAI", slurm_job_id=job, node=socket.gethostname(), workers=workers,
                                 threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}),
                  interpretation="Descriptive sensitivity of verdicts to the representation within one capture; "
                                 "split and draw counts are not significance and ranges are not biological intervals.")
    write_json(out / "manifest.json", record)
    print(f"RUN {out}; commit {git['commit']}; Slurm {job}", flush=True)
    record["data_audit"] = prepare(spec)
    G["cfg"] = Settings(seed=spec["seed"], construction=spec["model"]["construction"], reference=spec["model"]["reference"],
                        repeats=spec["model"]["repeats"], fit_fraction=spec["model"]["fit_fraction"], splits=spec["model"]["splits"],
                        simulations=spec["model"]["simulations"], scenarios=tuple(spec["model"]["scenarios"]),
                        detection_fraction=spec["detection_fraction"], programme_min_genes=spec["programme_min_genes"])
    targets = G["panel"] if args.targets == "all" else args.targets.split(",")
    G["setups"], setup_info = {}, {}
    for rep in reps:
        draws = range(spec["representations"][rep]["draws"]) if rep == "B" else [None]
        for draw in draws:
            setup = representation_setup(rep, draw)
            G["setups"][(rep, draw)] = setup
            info = {k: v for k, v in setup.items() if k in ("universe", "sets_after_filter", "genes")}
            info["features_before_exclusion"] = len(setup["names"])
            setup_info[f"{rep}{'' if draw is None else draw}"] = info
            if rep == "A":
                pd.DataFrame({"component": setup["names"], "explained_variance_share": setup["explained"]}).to_csv(out / "A_explained.csv", index=False)
                top = setup["loadings"].abs().rank(ascending=False) <= 15
                rows = [dict(component=c, gene=g, loading=setup["loadings"].loc[g, c]) for c in setup["names"] for g in setup["loadings"].index[top[c]]]
                pd.DataFrame(rows).sort_values(["component", "loading"]).to_csv(out / "A_top_loadings.csv", index=False)
            if rep == "C":
                pd.DataFrame({"set": setup["names"], "measurable_members": setup["M"].sum(axis=0).astype(int)}).to_csv(out / "C_sets.csv", index=False)
    record["setups"] = setup_info
    write_json(out / "manifest.json", record)
    print("setups:", json.dumps(setup_info)[:800], f"({time.monotonic() - t0:.0f} s)", flush=True)
    tasks = [(rep, draw, target) for (rep, draw) in G["setups"] for target in targets]
    collected, timings = {}, []
    with mp.get_context("fork").Pool(workers) as pool:
        for tables, timing in pool.imap_unordered(run_one, tasks):
            for name, frame in tables.items():
                collected.setdefault(name, []).append(frame)
            timings.append(timing)
            print(f"done {timing['representation']}{'' if timing['draw'] < 0 else timing['draw']} {timing['target']}: "
                  f"{timing['features']} features, {timing['seconds']:.0f} s (elapsed {time.monotonic() - t0:.0f} s)", flush=True)
    results = {name: pd.concat(frames, ignore_index=True) for name, frames in collected.items()}
    results["timings"] = pd.DataFrame(timings)
    if "H" in reps:
        h = {k: v.loc[v.representation == "H"] for k, v in results.items() if "representation" in v}
        checks = bridge(h, spec)
        results["bridge"] = checks
        print(checks.to_string(), flush=True)
        assert checks.passed.all(), "Bridge failed: the new harness does not reproduce the frozen Hallmark results."
    for name, frame in results.items():
        if name == "transfer_heldout_split":
            frame.to_csv(out / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        else:
            frame.to_csv(out / f"{name}.csv", index=False)
    outputs = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "manifest.json" and not path.name.endswith(".sha256"):
            digest = sha256_file(path)
            path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n")
            outputs[str(path.relative_to(ROOT))] = digest
    record.update(status="completed", outputs=outputs, elapsed_seconds=time.monotonic() - t0,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    assert {s: sha256_file(ROOT / s) for s in inputs} == inputs, "Inputs changed during execution."
    write_json(out / "manifest.json", record)
    (out / "manifest.json.sha256").write_text(f"{sha256_file(out / 'manifest.json')}  manifest.json\n")
    print(f"COMPLETED {run_id} in {time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
