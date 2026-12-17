"""Execute notebooks 01.1 and 01.2 (explanations of the notebook-01 programme map); save HTML and provenance.

Build them first from `scripts/nb01_map/`; each notebook gets its own run directory and manifest.

    micromamba run -n ogfg python scripts/nb01_map/build.py
    micromamba run -n ogfg python scripts/67_run_map_notebooks.py
"""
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
CELL_TIMEOUT = 1200
DECISION = "docs/decisions/030-notebooks-01-1-01-2-map-explainers.md"
COMMON = {"seed": 20260908, "reference_cells": 60, "main_gene": "COTL1", "measurable_detection": 0.01,
          "programme_min_genes": 10, "exclusion": "target only",
          "programme_rule": "largest |mean over the four guides| of the notebook-01 map"}
NOTEBOOKS = [
    {"suffix": "notebook01_1", "path": ROOT / "notebooks/01_1_map_step_by_step.ipynb",
     "analysis": "explanatory_notebook_01_1_map_step_by_step",
     "summary": "notebook 01.1, the notebook-01 programme map assembled step by step",
     "parameters": {**COMMON, "fake_guide_splits": 200, "fake_guide_pool": "evaluation controls",
                    "fake_guide_quantile": 0.95}},
    {"suffix": "notebook01_2", "path": ROOT / "notebooks/01_2_inside_programme.ipynb",
     "analysis": "explanatory_notebook_01_2_inside_programme",
     "summary": "notebook 01.2, genes inside one programme: volcano plots of four guides",
     "parameters": {**COMMON, "targets": ["COTL1", "PDHA1", "CTBP1"],
                    "gene_rule": "largest |mean over the four guides| of the gene's delta",
                    "gene_effect": "difference of mean log-normalised expression, guide map cells - construction controls",
                    "gene_test": "two-sided Mann-Whitney U (asymptotic, tie-corrected), cells as observations",
                    "multiple_testing": "Benjamini-Hochberg over all measurable genes, per guide",
                    "volcano_axes": "all programme genes and 99.5% of the other genes; the rest pinned to the edge"}},
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hash(notebook):
    return hashlib.sha256(json.dumps(
        [(c.cell_type, c.source) for c in notebook.cells], ensure_ascii=False).encode()).hexdigest()


def execute(path, run_id):
    """Execute a notebook in place with a fixed run id; require no errors and no stderr; write HTML."""
    os.environ["OGFG_RUN_ID"] = run_id
    notebook = nbformat.read(path, as_version=4)
    digest = source_hash(notebook)
    NotebookClient(notebook, timeout=CELL_TIMEOUT, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert cell.execution_count is not None, "a code cell did not run"
        for output in cell.get("outputs", []):
            assert output.output_type != "error", output.get("evalue")
            assert output.get("name") != "stderr", output.get("text")
    nbformat.write(notebook, path)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    path.with_suffix(".html").write_text(html)
    return notebook, digest


def checked_inputs():
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
        "counts_csc_x.int32.bin"]]
    inputs += [ROOT / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt",
               ROOT / "results/runs/20260909T062126Z_notebook01/COTL1_programmes.csv"]
    inputs += sorted((ROOT / "scripts/nb01_map").glob("*.py")) + sorted((ROOT / "scripts/nb01_map").glob("*.md"))
    checksums = {}
    for path in inputs:
        digest = sha256(path)
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        checksums[str(path.relative_to(ROOT))] = digest
    return checksums


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this cluster execution script inside an active Slurm allocation.")
    subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], check=True, capture_output=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                         cwd=ROOT, text=True).strip())
    checksums = checked_inputs()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(f"{len(checksums)} inputs checked; commit {commit[:12]}, tracked changes at start: {dirty}", flush=True)
    for spec in NOTEBOOKS:
        started = datetime.now(timezone.utc)
        run_id = f"{stamp}_{spec['suffix']}"
        notebook, digest = execute(spec["path"], run_id)
        out = ROOT / "results/runs" / run_id
        outputs = {}
        for path in sorted(out.iterdir()):
            outputs[str(path.relative_to(ROOT))] = sha256(path)
            path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
        artefacts = {str(path.relative_to(ROOT)): sha256(path)
                     for path in [spec["path"], spec["path"].with_suffix(".html"), Path(__file__).resolve()]}
        manifest = {
            "run_id": run_id, "analysis": spec["analysis"], "git_commit": commit,
            "git_tracked_changes_at_start": dirty, "notebook_source_sha256": digest, "decision": DECISION,
            "parameters": spec["parameters"], "inputs": checksums, "outputs": outputs, "artefacts": artefacts,
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
            "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
            "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
            "versions": {p: importlib.metadata.version(p)
                         for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
            "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        with (ROOT / "results/RUNS.md").open("a") as handle:
            handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): {spec['summary']}; source `{digest[:12]}`.\n")
        print(f"Completed: {run_id} ({len(notebook.cells)} cells, {len(outputs)} outputs)", flush=True)


if __name__ == "__main__":
    main()
