"""Execute notebook 05 in the current environment and save HTML plus run provenance."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/05_common_direction.ipynb"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this cluster execution script inside an active Slurm allocation.")
    job_text = subprocess.check_output(["scontrol", "show", "job", "-o", os.environ["SLURM_JOB_ID"]], text=True)
    job = dict(part.split("=", 1) for part in job_text.split() if "=" in part)
    if job.get("JobState") != "RUNNING":
        raise RuntimeError("The Slurm allocation is not running.")
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook05"
    os.environ["OGFG_RUN_ID"] = run_id
    nb = nbformat.read(NOTEBOOK, as_version=4)
    source_hash = hashlib.sha256(json.dumps(
        [(c.cell_type, c.source) for c in nb.cells], ensure_ascii=False).encode()).hexdigest()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True).strip()
    dirty = bool(git_status)
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
        "counts_csc_x.int32.bin", "object_summary.txt"]]
    inputs += [ROOT / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt",
               ROOT / "data/raw/coverage/K562_Day14_CRISPRi.csv",
               ROOT / "results/runs/20260909T062126Z_notebook01/panel_overview.csv",
               ROOT / "src/ogfg/io.py", ROOT / "config/cohort.yml",
               ROOT / "config/protocol_v2.yml",
               ROOT / "docs/decisions/006-common-direction-empirical-noise.md"]
    checksums = {}
    for path in inputs:
        digest = sha256(path)
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        checksums[str(path.relative_to(ROOT))] = digest
    print(f"Inputs checked; executing {NOTEBOOK.name}, run {run_id}", flush=True)
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    except Exception:
        failed = ROOT / "results/runs" / run_id
        failed.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, failed / "partial.ipynb")
        (failed / "failure.json").write_text(json.dumps({"run_id": run_id, "git_commit": commit,
            "notebook_source_sha256": source_hash, "inputs": checksums,
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "status": "failed"}, indent=2) + "\n")
        raise
    nbformat.write(nb, NOTEBOOK)
    html, _ = HTMLExporter().from_notebook_node(nb)
    NOTEBOOK.with_suffix(".html").write_text(html)
    out = ROOT / "results/runs" / run_id
    outputs = {}
    for path in sorted(out.iterdir()):
        outputs[str(path.relative_to(ROOT))] = sha256(path)
        path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
    manifest = {"run_id": run_id, "analysis": "exploratory_notebook_05", "git_commit": commit,
        "git_dirty_at_start": dirty, "git_status_at_start": git_status, "notebook_source_sha256": source_hash,
        "notebook_executed_sha256": sha256(NOTEBOOK), "runner_sha256": sha256(Path(__file__)),
        "decision": "docs/decisions/006-common-direction-empirical-noise.md",
        "parameters": {"seed": 20260908, "targets": ["PDHA1", "RPL29"],
            "construction_cells": 120, "reference_cells": 60, "repeats": 100,
            "fit_fraction": 0.4, "simulations_per_target_and_scenario": 250,
            "scenarios": ["zero", "equal", "fitted", "rotated"], "rotation_degrees": 45,
            "post_observation_sensitivity": "common axis with original fitting norms; 250 additional datasets per target",
            "split_seed_branch": 5001, "partition_seed_branch": 5002, "simulation_seed_branch": 5003,
            "model": "SVD rank-one fitting means, positive projected amplitudes",
            "noise": "whole fitting-cell residual vectors, sqrt(n/(n-1)) sample-covariance correction",
            "predictive_range": [0.05, 0.95], "controls": "fixed original three pools, retain offsets",
            "conditional_on": "fitting parameters, empirical residuals, controls, representation",
            "measurable_detection": 0.01, "programme_min_genes": 10, "exclusion": "target only"},
        "inputs": checksums, "outputs": outputs, "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(), "cluster": "MBZUAI", "cpus": int(job["NumCPUs"]),
        "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Computation-audit v1 record complements the detailed project manifest.
    # It is a record of conditional numerical evidence, not a theorem certificate.
    import pandas as pd
    comparison = pd.read_csv(out / "primary_comparison.csv")
    audit = {"schema_version": 1, "claim_id": "NB05_COMMON_DIRECTION_CONDITIONAL_CHECK",
        "repository": {"commit": commit, "dirty": dirty},
        "command": "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 600s " + __import__("sys").executable + " scripts/06_run_fifth_notebook.py",
        "environment": {"software": [{"name": p, "version": v} for p, v in manifest["versions"].items()],
            "hardware": "MBZUAI Slurm " + os.environ["SLURM_JOB_ID"] + "; " + socket.gethostname() + "; 8 CPU, 32 GiB; no GPU"},
        "mathematics": {"assertion_tested": "Conditional comparison of observed mean E with whole-cell empirical simulations under four prescribed response means for PDHA1/RPL29",
            "coefficient_domain": "real-valued float64 means, SVD and metrics; prior float32 programme scores",
            "conventions": "E=mean off-diagonal(1-cosine)-mean diagonal(1-cosine); each statistic averages 100 paired nonoverlapping cell partitions; controls fixed; undefined cosine below norm 1e-12",
            "inputs": list(checksums),
            "bounds": {"targets": ["PDHA1", "RPL29"], "guides_per_target": 4, "programmes": 50,
                "fit_fraction": 0.4, "N": 120, "reference": 60, "partitions": 100,
                "simulations_per_scenario_target": 250, "main_scenarios": 4, "additional_amplitude_scenarios": 1, "wall_time_cap_seconds": 600},
            "non_claims": ["Not a calibrated hypothesis test", "No independent biological replication",
                "Does not identify off-target or distinguish arbitrary dose response", "No guarantee for other targets or effect sizes"]},
        "randomness": {"used": True, "generator": "numpy.random.default_rng (PCG64) and SeedSequence branches 5001/5002/5003", "seed": 20260908},
        "run": {"started_at": started.isoformat(), "runtime_seconds": (datetime.now(timezone.utc) - started).total_seconds(), "exit_status": 0},
        "outputs": [{"path": path, "sha256": digest} for path, digest in outputs.items()],
        "checks": ["Old N=120 estimates reproduced within 1e-5", "Fit/assessment roles complete and disjoint",
            "Sparse weights equal direct indexed averages", "SVD axis agrees with independent 4x4 eigensystem",
            "Empirical residual covariance matches sample covariance", "Noiseless common and rotated E match analytic values",
            "Metric scaling and zero-vector conventions checked", "Paired same-RMSE invariant across mean scenarios", "All simulated estimates finite"],
        "result": "Conditional on fitted parameters and empirical residuals: " + comparison[["target", "observed_E", "E_mean", "E_q05", "E_q95"]].to_json(orient="records"),
        "residual_risks": ["V1 audit does not independently enforce caps or verify input freshness; project manifest pins input/source/runner hashes",
            "Cell resamples are not independent cultures", "Parameter and control uncertainty not propagated",
            "Conditional empirical-noise model may be misspecified", "Targets and HEME direction selected after earlier exploration"]}
    (out / "computation_manifest.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    (out / "computation_manifest.json.sha256").write_text(sha256(out / "computation_manifest.json") + "  computation_manifest.json\n")

    index = ROOT / "results/RUNS.md"
    if not index.exists():
        index.write_text("# Research runs\n\n")
    with index.open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 05, real-data exploration; source `{source_hash[:12]}`.\n")
    print(f"Completed: {run_id}; dirty at start: {dirty}", flush=True)


if __name__ == "__main__":
    main()
