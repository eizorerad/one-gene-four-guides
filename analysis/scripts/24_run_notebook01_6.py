"""Execute notebook 01.6 (Russian main copy), save HTML and provenance, and verify the English copy.

The English copy contains the same code with translated comments and printed text, so executing it
must write byte-identical tables and figures; its run directory is compared and then removed. After the
execution the numbers quoted in the prose are audited against the saved tables, the gene sections are checked against the
text rules, and the Russian and English blocks are checked for identical numbers.

    micromamba run -n ogfg python scripts/24_run_notebook01_6.py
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
import sys

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/nb01_6"))
NOTEBOOK = ROOT / "notebooks/01_6_guide_context.ipynb"
ENGLISH = ROOT / "notebooks/eng/01_6_guide_context.ipynb"
CELL_TIMEOUT = 1800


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
    """Execute a notebook in place with a fixed run id; return the notebook and its source hash."""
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
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook01_6"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    # "dirty" concerns the paths that determine the results; other sessions' untracked folders (.vscode, notebooks/assets) do not count
    dirty_paths = subprocess.check_output(["git", "status", "--porcelain", "--", "scripts", "src", "config", "tests", "envs", "data/raw/CHECKSUMS.txt"],
                                          cwd=ROOT, text=True).splitlines()
    dirty = bool(dirty_paths)

    registry = {}
    for line in (ROOT / "data/raw/CHECKSUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        registry[name.strip().removeprefix("./")] = digest
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin", "counts_csc_x.int32.bin"]]
    inputs += [ROOT / "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz",
               ROOT / "data/raw/authors_reference/CRISPRi_Cas9_CROPseqbenchmark-sgrna-designs.txt"]
    sources = json.loads((ROOT / "config/regulatory_k562_sources.json").read_text())
    inputs += [ROOT / "data/raw/regulatory_k562" / item["filename"] for item in sources["encode_files"]]
    inputs += [ROOT / "data/raw/regulatory_k562" / item["name"] for item in sources["ucsc_files"]]
    inputs += [ROOT / "config/regulatory_k562_sources.json",
               ROOT / "results/runs/20260929T183041Z_cohort_guide_coordinates_v1/cohort_guides_hg38.csv",
               ROOT / "results/runs/20260927T202534Z_notebook01_5/guide_signal_noise.csv",
               ROOT / "results/runs/20260927T202534Z_notebook01_5/per_guide_private.csv",
               ROOT / "results/runs/20260927T202534Z_notebook01_5/depth_adjusted_panel.csv",
               ROOT / "src/ogfg/guide_context.py", ROOT / "src/ogfg/bigwig.py", ROOT / "src/ogfg/sequence_scan.py"]
    inputs += [ROOT / "scripts/nb01_6" / name for name in
               ["code.py", "prose_ru.md", "prose_en.md", "strings_ru.json", "build.py", "audit_prose.py"]]
    checksums = {}
    for path in inputs:
        digest = sha256(path)
        relative = str(path.relative_to(ROOT))
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        raw_name = relative.removeprefix("data/raw/")
        if relative.startswith("data/raw/") and raw_name in registry and digest != registry[raw_name]:
            raise ValueError(f"Raw checksum differs from data/raw/CHECKSUMS.txt: {path}")
        checksums[relative] = digest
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

    import audit_prose
    audit = audit_prose.audit(out)
    (out / "prose_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False) + "\n")
    assert not audit["unmatched"], f"numbers in the gene sections are not in the saved tables: {audit['unmatched']}"
    assert not audit["lint"], f"the gene sections break the text rules: {audit['lint']}"
    assert not audit["parity"], f"the Russian and English blocks quote different numbers: {audit['parity']}"
    print(f"Prose audit: {audit['numbers_checked']} numbers in {audit['blocks']} gene/summary blocks matched saved tables; "
          f"gene-section lint and Russian/English number parity clean.", flush=True)

    outputs = {}
    for path in sorted(out.iterdir()):
        outputs[str(path.relative_to(ROOT))] = sha256(path)
        path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
    artefacts = {}
    for path in [NOTEBOOK, NOTEBOOK.with_suffix(".html"), ENGLISH, ENGLISH.with_suffix(".html"),
                 Path(__file__).resolve()]:
        artefacts[str(path.relative_to(ROOT))] = sha256(path)

    manifest = {
        "run_id": run_id, "analysis": "exploratory_notebook_01_6", "git_commit": commit,
        "git_dirty_at_start": dirty, "git_dirty_paths": dirty_paths,
        "notebook_source_sha256": ru_source, "english_source_sha256": en_source,
        "decision": "docs/decisions/014-notebook-01-6-guide-position-and-context.md",
        "parameters": {"seed": 20260908, "bootstrap_resamples": 2000, "permutations": 200000, "logo_permutations": 2000,
                       "min_detection": 0.10, "q_threshold": 0.05 / 16, "design_window": [-50, 300],
                       "preferred_zone": [25, 75], "tss_half_width_bp": 1000, "resolved_tss_min_signal": 20.0,
                       "histone_half_width_bp": 100, "ridge_penalty": 1.0, "genome": "UCSC hg38 (GRCh38)",
                       "annotation": "GENCODE v32", "regulatory_sources": "config/regulatory_k562_sources.json"},
        "inputs": checksums, "outputs": outputs, "artefacts": artefacts,
        "english_check_run_id": check_id, "english_check_files": len(match), "prose_audit": {
            "blocks": audit["blocks"], "numbers_checked": audit["numbers_checked"], "lint_problems": len(audit["lint"]),
            "parity_problems": len(audit["parity"])},
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "versions": {p: importlib.metadata.version(p)
                     for p in ["numpy", "pandas", "scipy", "matplotlib", "nbclient", "nbconvert"]},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (ROOT / "results/RUNS.md").open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 01.6, guide position, K562 chromatin and "
                     f"target knockdown for all 64 guides; source `{ru_source[:12]}`.\n")
    print(f"Completed: {run_id}; dirty at start: {dirty}", flush=True)


if __name__ == "__main__":
    main()
