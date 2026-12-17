"""Execute notebook 01.5 (Russian main copy), save HTML and provenance, and verify the English copy.

The English copy contains the same code with translated comments and printed text, so executing it
must write byte-identical tables and figures; its run directory is compared and then removed.

    micromamba run -n ogfg python scripts/22_run_notebook01_5.py
"""
from datetime import datetime, timezone
import filecmp
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/01_5_open_questions.ipynb"
ENGLISH = ROOT / "notebooks/eng/01_5_open_questions.ipynb"
CELL_TIMEOUT = 1200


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
    """Execute a notebook in place with a fixed run id; return the notebook and its HTML."""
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


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this cluster execution script inside an active Slurm allocation.")
    subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], check=True, capture_output=True)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook01_5"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())

    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin",
        "counts_csc_x.int32.bin"]]
    inputs += [ROOT / "data/raw/msigdb/h.all.v2025.1.Hs.symbols.gmt",
               ROOT / "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz",
               ROOT / "data/raw/genome_hg38/hg38.2bit",
               ROOT / "data/raw/genome_hg38/md5sum.txt",
               ROOT / "data/raw/authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt",
               ROOT / "results/runs/20260909T062126Z_notebook01/panel_overview.csv",
               ROOT / "results/runs/20260909T062126Z_notebook01/COTL1_curves.csv",
               ROOT / "src/ogfg/sequence_scan.py"]
    inputs += [ROOT / "scripts/nb01_5" / name for name in
               ["code.py", "prose_ru.md", "prose_en.md", "strings_ru.json", "summary_ru.py", "build.py"]]
    checksums = {}
    for path in inputs:
        digest = sha256(path)
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        checksums[str(path.relative_to(ROOT))] = digest
    print(f"{len(checksums)} inputs checked; executing {NOTEBOOK.name}, run {run_id}", flush=True)

    notebook, ru_source = execute(NOTEBOOK, run_id)
    out = ROOT / "results/runs" / run_id
    print(f"Russian notebook done: {len(notebook.cells)} cells; results in {out.relative_to(ROOT)}", flush=True)

    check_id = run_id + "_en_check"
    english, en_source = execute(ENGLISH, check_id)
    check_dir = ROOT / "results/runs" / check_id
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(p.name for p in check_dir.iterdir()), "the two copies wrote different files"
    match, mismatch, errors = filecmp.cmpfiles(out, check_dir, names, shallow=False)
    assert not mismatch and not errors, (mismatch, errors)
    shutil.rmtree(check_dir)
    print(f"English copy reproduced all {len(match)} tables and figures byte-for-byte.", flush=True)

    outputs = {}
    for path in sorted(out.iterdir()):
        outputs[str(path.relative_to(ROOT))] = sha256(path)
        path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
    artefacts = {}
    for path in [NOTEBOOK, NOTEBOOK.with_suffix(".html"), ENGLISH, ENGLISH.with_suffix(".html"),
                 Path(__file__).resolve()]:
        artefacts[str(path.relative_to(ROOT))] = sha256(path)

    manifest = {
        "run_id": run_id, "analysis": "exploratory_notebook_01_5", "git_commit": commit,
        "git_dirty_at_start": dirty,
        "notebook_source_sha256": ru_source, "english_source_sha256": en_source,
        "decision": "docs/decisions/013-notebook-01-5-hidden-factors.md",
        "parameters": {"seed": 20260908, "reference_cells": 60, "repeats": 100,
                       "main_gene": "COTL1", "grid": [12, 30, 60, 120, 150], "panel_N": 120,
                       "measurable_detection": 0.01, "programme_min_genes": 10, "exclusion": "target only",
                       "expressed_detection_all_genes": 0.05, "bootstrap_resamples": 300,
                       "split_half_repeats": 50, "permutations_per_target": 20,
                       "promoter_half_width_bp": 500, "max_mismatches": 3, "pam": "NGG",
                       "thinning_fractions": [0.5, 0.25], "thinning_min_umi": 6000,
                       "neighbour_window_bp": 100000, "neighbour_z": -4, "private_z": -5,
                       "annotation": "GENCODE v32", "genome": "UCSC hg38.2bit"},
        "inputs": checksums, "outputs": outputs, "artefacts": artefacts,
        "english_check_run_id": check_id, "english_check_files": len(match),
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "versions": {p: importlib.metadata.version(p)
                     for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (ROOT / "results/RUNS.md").open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 01.5, hidden factors behind "
                     f"the notebook-01 numbers; source `{ru_source[:12]}`.\n")
    print(f"Completed: {run_id}; dirty at start: {dirty}", flush=True)


if __name__ == "__main__":
    main()
