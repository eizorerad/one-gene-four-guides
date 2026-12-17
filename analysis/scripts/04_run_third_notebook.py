"""Execute notebook 03 in the current environment and save HTML plus run provenance."""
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
NOTEBOOK = ROOT / "notebooks/03_pdha1_cell_states.ipynb"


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
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook03"
    os.environ["OGFG_RUN_ID"] = run_id
    nb = nbformat.read(NOTEBOOK, as_version=4)
    source_hash = hashlib.sha256(json.dumps(
        [(c.cell_type, c.source) for c in nb.cells], ensure_ascii=False).encode()).hexdigest()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True).strip()
    dirty = bool(git_status)
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
        "counts_csc_x.int32.bin", "object_summary.txt"]]
    inputs += [ROOT / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt",
               ROOT / "data/raw/coverage/K562_Day14_CRISPRi.csv",
               ROOT / "results/runs/20260909T082040Z_notebook02/PDHA1_programmes.csv",
               ROOT / "src/ogfg/io.py", ROOT / "config/cohort.yml",
               ROOT / "config/protocol_v2.yml",
               ROOT / "docs/decisions/004-pdha1-cell-distributions.md"]
    checksums = {}
    for path in inputs:
        digest = sha256(path)
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        checksums[str(path.relative_to(ROOT))] = digest
    print(f"Inputs checked; executing {NOTEBOOK.name}, run {run_id}", flush=True)
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, NOTEBOOK)
    html, _ = HTMLExporter().from_notebook_node(nb)
    NOTEBOOK.with_suffix(".html").write_text(html)
    out = ROOT / "results/runs" / run_id
    outputs = {}
    for path in sorted(out.iterdir()):
        outputs[str(path.relative_to(ROOT))] = sha256(path)
        path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
    manifest = {"run_id": run_id, "analysis": "exploratory_notebook_03", "git_commit": commit,
        "git_dirty_at_start": dirty, "git_status_at_start": git_status,
        "notebook_source_sha256": source_hash,
        "notebook_executed_sha256": sha256(NOTEBOOK), "runner_sha256": sha256(Path(__file__)),
        "decision": "docs/decisions/004-pdha1-cell-distributions.md",
        "parameters": {"seed": 20260908, "target": "PDHA1", "programme": "HALLMARK_HEME_METABOLISM",
            "guide_cells": "notebook02 map: all except 60 reserved, repetition 0",
            "quantiles": [0.10, 0.25, 0.50, 0.75, 0.90], "threshold_quantiles": [0.75, 0.90, 0.95],
            "threshold_pool": "calibration", "plotted_control_pool": "construction",
            "shift_model": "g4 plus g3-minus-g4 median difference", "markers": ["SLC25A37", "HMBS"],
            "umi_bands": "calibration-control quartiles, unbounded end bands",
            "umi_weights": "construction-control band proportions",
            "measurable_detection": 0.01, "programme_min_genes": 10, "exclusion": "target only"},
        "inputs": checksums, "outputs": outputs, "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(), "cluster": "MBZUAI", "cpus": int(job["NumCPUs"]),
        "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    index = ROOT / "results/RUNS.md"
    if not index.exists():
        index.write_text("# Research runs\n\n")
    with index.open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 03, real-data exploration; source `{source_hash[:12]}`.\n")
    print(f"Completed: {run_id}; dirty at start: {dirty}", flush=True)


if __name__ == "__main__":
    main()
