"""Execute notebook 06 in the current environment and save HTML plus run provenance."""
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
NOTEBOOK = ROOT / "notebooks/06_fitting_stability.ipynb"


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
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook06"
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
               *[ROOT / "results/runs/20260909T115512Z_notebook05" / name for name in
                 ["observed_summary.csv", "simulations.csv", "norm_simulations.csv", "cell_roles.csv", "manifest.json"]],
               ROOT / "src/ogfg/io.py", ROOT / "config/cohort.yml",
               ROOT / "config/protocol_v2.yml",
               ROOT / "docs/decisions/007-fitting-split-stability.md"]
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
    import pandas as pd
    status = pd.read_csv(out / "model_status.csv")
    summary = pd.read_csv(out / "stability_summary.csv")
    simulated_rows = len(pd.read_csv(out / "simulations.csv"))
    manifest = {"run_id": run_id, "analysis": "exploratory_notebook_06", "git_commit": commit,
        "git_dirty_at_start": dirty, "git_status_at_start": git_status, "notebook_source_sha256": source_hash,
        "notebook_executed_sha256": sha256(NOTEBOOK), "runner_sha256": sha256(Path(__file__)),
        "decision": "docs/decisions/007-fitting-split-stability.md",
        "parameters": {"seed": 20260908, "targets": ["PDHA1", "RPL29"], "splits": list(range(20)),
            "construction_cells": 120, "reference_cells": 60, "repeats": 100,
            "fit_fraction": 0.4, "simulations_per_target_split_scenario": 250,
            "scenarios": ["fitted", "original_norms"],
            "split_0_seed": "[seed, 5001, target_index, guide_index]",
            "split_1_to_19_seed": "[seed, 6001, target_index, split_id, guide_index]",
            "partition_seed": "[seed, 5002, target_index, repeat, guide_index], unchanged across splits",
            "simulation_seed": "[seed, 5003, target_index, simulation, guide_index], unchanged across splits",
            "noise": "whole fitting-cell residual vectors, sqrt(n/(n-1)) sample-covariance correction",
            "predictive_range": [0.05, 0.95], "controls": "fixed original three pools; retain offsets",
            "conditional_on": "each split's fitted parameters, residuals, controls, representation",
            "unavailable_models": "retain status, no clipping; no replacement seeds",
            "metadata_only_panel_budget": "all 16 targets: 40% fitting, feasibility of 120+60 and 60+60; no new target responses",
            "measurable_detection": 0.01, "programme_min_genes": 10, "exclusion": "target only",
            "external_wall_time_cap_seconds": 600},
        "inputs": checksums, "outputs": outputs, "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(), "cluster": "MBZUAI", "cpus": int(job["NumCPUs"]),
        "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
        "result_counts": {"model_split_cases": len(status), "available": int(status.status.eq("available").sum()),
            "simulated_dataset_scenario_rows": simulated_rows},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "manifest.json.sha256").write_text(sha256(out / "manifest.json") + "  manifest.json\n")
    audit = {"schema_version": 1, "claim_id": "NB06_FITTING_SPLIT_SENSITIVITY",
        "repository": {"commit": commit, "dirty": dirty},
        "command": "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 timeout --signal=TERM --kill-after=10s 600s " + __import__("sys").executable + " scripts/08_run_sixth_notebook.py",
        "environment": {"software": [{"name": p, "version": v} for p, v in manifest["versions"].items()],
            "hardware": "MBZUAI Slurm " + os.environ["SLURM_JOB_ID"] + "; " + socket.gethostname() + "; 8 CPU, 32 GiB; no GPU"},
        "mathematics": {"assertion_tested": "Sensitivity of PDHA1/RPL29 conditional common-direction comparisons to 20 fitting/assessment splits",
            "coefficient_domain": "float64 means, SVD and metrics; original float32 programme scores",
            "conventions": "E=mean off-diagonal(1-cosine)-mean diagonal(1-cosine); mean over 100 partitions per complete dataset; norms <=1e-12 undefined; unavailable models retained",
            "inputs": list(checksums),
            "bounds": {"targets": 2, "guides_per_target": 4, "programmes": 50, "splits": 20,
                "N": 120, "reference": 60, "partitions": 100, "scenarios": 2,
                "simulations_per_target_split_scenario": 250, "max_dataset_scenario_rows": 20000, "wall_time_cap_seconds": 600},
            "non_claims": ["Not a calibrated hypothesis test or confidence interval", "No independent biological replication",
                "Not isolated axis uncertainty with fixed assessment cells", "No causal mechanism or external validation"]},
        "randomness": {"used": True, "generator": "NumPy PCG64; SeedSequence 5001/6001 splits, 5002 partitions, 5003 simulation", "seed": 20260908},
        "run": {"started_at": started.isoformat(), "runtime_seconds": (datetime.now(timezone.utc) - started).total_seconds(), "exit_status": 0},
        "outputs": [{"path": path, "sha256": digest} for path, digest in outputs.items()],
        "checks": ["Split 0 reproduces notebook 05 observed metrics, both 250-simulation tables and all cell roles",
            "Every split's fitting/assessment roles complete and disjoint", "Sparse weights equal indexed means",
            "Identifiable SVD axis agrees with 4x4 eigensystem; reconstruction checked",
            "Residual covariance equals sample covariance", "Available common models have zero noiseless E",
            "Paired same-RMSE invariant across amplitude rules", "All computed observed and simulated statistics finite"],
        "result": summary.to_json(orient="records"),
        "residual_risks": ["Legacy v1 audit does not enforce caps or input freshness; detailed manifest pins hashes; external timeout bounds execution",
            "Splits overlap and reuse one capture", "Control and representation uncertainty fixed",
            "Model may be misspecified; fitting norms include noise", "Target selection followed earlier exploration"]}
    (out / "computation_manifest.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    (out / "computation_manifest.json.sha256").write_text(sha256(out / "computation_manifest.json") + "  computation_manifest.json\n")
    with (ROOT / "results/RUNS.md").open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 06, fitting/assessment split sensitivity; source `{source_hash[:12]}`.\n")
    print(f"Completed: {run_id}; dirty at start: {dirty}", flush=True)


if __name__ == "__main__":
    main()
