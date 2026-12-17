"""Execute notebook 01 in the current environment and save HTML plus run provenance."""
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
NOTEBOOK = ROOT / "notebooks/01_real_data.ipynb"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this cluster execution script inside an active Slurm allocation.")
    subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], check=True, capture_output=True)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook01"
    os.environ["OGFG_RUN_ID"] = run_id
    nb = nbformat.read(NOTEBOOK, as_version=4)
    source_hash = hashlib.sha256(json.dumps(
        [(c.cell_type, c.source) for c in nb.cells], ensure_ascii=False).encode()).hexdigest()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
        "counts_csc_x.int32.bin", "object_summary.txt"]]
    inputs += [ROOT / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt",
               ROOT / "data/raw/coverage/K562_Day14_CRISPRi.csv"]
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
    manifest = {"run_id": run_id, "analysis": "exploratory_notebook_01", "git_commit": commit,
        "git_dirty_at_start": dirty, "notebook_source_sha256": source_hash,
        "notebook_executed_sha256": sha256(NOTEBOOK), "runner_sha256": sha256(Path(__file__)),
        "decision": "docs/decisions/002-exploratory-notebook-sequence.md",
        "parameters": {"seed": 20260908, "reference_cells": 60, "repeats": 100,
            "main_gene": "COTL1", "grid": [12, 30, 60, 120, 150], "panel_N": 120,
            "exploratory_COTL1_reference_sizes": [60, 240, 480],
            "measurable_detection": 0.01, "programme_min_genes": 10, "exclusion": "target only"},
        "inputs": checksums, "outputs": outputs, "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(), "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    index = ROOT / "results/RUNS.md"
    if not index.exists():
        index.write_text("# Research runs\n\n")
    with index.open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 01, real-data exploration; source `{source_hash[:12]}`.\n")
    print(f"Completed: {run_id}; dirty at start: {dirty}", flush=True)


if __name__ == "__main__":
    main()
