"""Execute notebook 16 (C2: the frozen own-direction test, its admission, its result, the K562 envelope); save HTML and
provenance, on the pattern of `scripts/71_run_notebook01_7.py`.

The runner rebuilds both copies from `scripts/p4/nb16/` first, so the executed cells always match the hashed
sources. The Russian main copy gets the run directory and manifest; the English copy runs the same code with
translated text, so it must write byte-identical tables and figures, which is checked before its run directory is
removed. Numeric parameters come from `parameters.json`, written by the notebook's kernel.

    micromamba run -n ogfg python scripts/p4/c2_run_notebook16.py   (it rebuilds both copies first)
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/p4/nb16"))
import build  # noqa: E402

NOTEBOOK = ROOT / "notebooks/16_c2_own_direction.ipynb"
ENGLISH = ROOT / "notebooks/eng/16_c2_own_direction.ipynb"
CELL_TIMEOUT = 3600
DECISION = "docs/decisions/207-c2-frozen.md"
RUNS = ["results/runs/20261029T062108Z_p4_c2_admission_collect", "results/runs/20261029T070018Z_p4_c2_real",
        "results/runs/20261029T122138Z_p4_c2_envelope_collect"]
METHOD = {
    "question": "does a guide have a programme-level direction of its own, beyond strength along its gene's direction, "
                "that recurs with its spacer in independent strata (Mixscale, 151 genes in >= 2 of 30 strata)",
    "test": "protocol v4, frozen by decision 207: profile statistic, alignment-null shared axes, shrunk sign-flip "
            "reference with re-selection, depth-adjusted deciding, B = 4,999",
    "admission": "fresh-seed planted panels in the real-preprocessing world; tier 1 (strength-only null) gates",
    "envelope": "K562 claim 8 under the fitted common-direction model, design v2",
    "notebook_reads": "only certified run outputs; the noiseless cell computes on planted toy panels",
}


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
    inputs = [ROOT / DECISION, ROOT / "docs/protocol/p4-c2-own-direction-v4.md",
              ROOT / "docs/protocol/p4-c2-k562-envelope-calibration-v2.md", ROOT / "src/ogfg/p4_c2_statistic.py",
              ROOT / "src/ogfg/run_record.py"]
    for run in RUNS:
        inputs += sorted(p for p in (ROOT / run).iterdir() if p.is_file() and not p.name.endswith(".sha256"))
    inputs += [path for pattern in ["*.py", "*.md", "*.json"] for path in sorted((ROOT / "scripts/p4/nb16").glob(pattern))]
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
    build.main()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "scripts",
                                          "src", "config", "tests", "envs", "data/raw/CHECKSUMS.txt"],
                                         cwd=ROOT, text=True).strip())
    checksums = checked_inputs()
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    not_tracked = sorted(p for p in [*checksums, str(Path(__file__).resolve().relative_to(ROOT))] if p not in tracked)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_p4_notebook16"
    print(f"{len(checksums)} inputs checked; commit {commit[:12]}, tracked changes at start: {dirty}", flush=True)

    notebook, digest = execute(NOTEBOOK, run_id)
    out = ROOT / "results/runs" / run_id
    print(f"Russian copy done: {len(notebook.cells)} cells; results in {out.relative_to(ROOT)}", flush=True)

    check_id = run_id + "_en_check"
    english, en_digest = execute(ENGLISH, check_id)
    check_dir = ROOT / "results/runs" / check_id
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(p.name for p in check_dir.iterdir()), "the two copies wrote different files"
    match, mismatch, errors = filecmp.cmpfiles(out, check_dir, names, shallow=False)
    assert not mismatch and not errors, (mismatch, errors)
    shutil.rmtree(check_dir)
    print(f"English copy reproduced all {len(match)} tables and figures byte for byte.", flush=True)

    outputs = {}
    for path in sorted(out.iterdir()):
        outputs[str(path.relative_to(ROOT))] = sha256(path)
        path.with_name(path.name + ".sha256").write_text(outputs[str(path.relative_to(ROOT))] + "  " + path.name + "\n")
    artefacts = {str(path.relative_to(ROOT)): sha256(path)
                 for path in [NOTEBOOK, NOTEBOOK.with_suffix(".html"), ENGLISH, ENGLISH.with_suffix(".html"),
                              Path(__file__).resolve()]}
    manifest = {
        "run_id": run_id, "analysis": "p4_notebook16_c2_own_direction", "git_commit": commit,
        "git_tracked_changes_at_start": dirty, "untracked_inputs_at_start": not_tracked,
        "notebook_source_sha256": digest, "english_source_sha256": en_digest, "english_check_run_id": check_id,
        "english_check_files": len(match), "decision": DECISION,
        "parameters": json.loads((out / "parameters.json").read_text()), "method": METHOD,
        "inputs": checksums, "outputs": outputs, "artefacts": artefacts,
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "runner_versions": {p: importlib.metadata.version(p) for p in ["nbclient", "nbconvert", "nbformat"]},
        "runner_python": sys.executable,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    with (ROOT / "results/RUNS.md").open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 16, C2 - the frozen own-direction test, its "
                     f"admission, its real-data result and the K562 envelope calibration; source `{digest[:12]}`.\n")
    print(f"Completed: {run_id} ({len(notebook.cells)} cells, {len(outputs)} outputs)", flush=True)


if __name__ == "__main__":
    main()
