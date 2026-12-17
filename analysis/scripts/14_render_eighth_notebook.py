"""Render notebook 08 from an explicit completed analysis and verification run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.manifest import sha256_file, git_info

NOTEBOOK = ROOT / "notebooks/08_guide_transfer.ipynb"


def source_hash(nb):
    return hashlib.sha256(json.dumps([(c.cell_type, c.source) for c in nb.cells], ensure_ascii=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--check", type=Path, required=True)
    args = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or "JobState=RUNNING" not in subprocess.check_output(["scontrol", "show", "job", "-o", job_id], text=True):
        raise RuntimeError("Run in an active Slurm allocation.")
    run, check = (ROOT / args.run).resolve(), (ROOT / args.check).resolve()
    analysis = json.loads((run / "manifest.json").read_text())
    verification = json.loads((check / "manifest.json").read_text())
    if analysis["status"] != "completed" or verification["status"] != "completed":
        raise ValueError("Analysis and independent verification must both be complete.")
    if verification["analysis_manifest_sha256"] != sha256_file(run / "manifest.json"):
        raise ValueError("Verification belongs to a different analysis revision.")
    started = datetime.now(timezone.utc)
    render_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook08"
    os.environ.update(OGFG_RUN_ID=render_id, OGFG_TRANSFER_RUN=str(run), OGFG_TRANSFER_CHECK=str(check))
    n = nbformat.read(NOTEBOOK, 4)
    git = git_info()
    committed = nbformat.reads(subprocess.check_output(["git", "show", git["commit"] + ":./notebooks/08_guide_transfer.ipynb"], cwd=ROOT, text=True), 4)
    if source_hash(n) != source_hash(committed):
        raise ValueError("Commit notebook source before rendering.")
    inputs = {**analysis["outputs"], **verification["outputs"]}
    for p in [run / "manifest.json", check / "manifest.json", ROOT / "docs/decisions/010-equal-budget-guide-transfer.md"]:
        inputs[str(p.relative_to(ROOT))] = sha256_file(p)
    for path, digest in inputs.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"Input changed: {path}")
    record = dict(run_id=render_id, analysis="notebook08_render", analysis_run=run.name,
        verification_run=check.name, status="running", git=git, command=[sys.executable, *sys.argv],
        notebook_source_sha256=source_hash(n), runner_sha256=sha256_file(Path(__file__)), inputs=inputs,
        started_utc=started.isoformat(), slurm_job_id=job_id, node=socket.gethostname())
    client = NotebookClient(n, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    out = ROOT / "results/runs" / render_id
    try:
        client.execute()
        nbformat.write(n, NOTEBOOK)
        html, _ = HTMLExporter().from_notebook_node(n)
        NOTEBOOK.with_suffix(".html").write_text(html)
        outputs = {}
        for path in sorted(out.iterdir()):
            if path.is_file() and not path.name.endswith(".sha256"):
                digest = sha256_file(path)
                outputs[str(path.relative_to(ROOT))] = digest
                path.with_name(path.name + ".sha256").write_text(digest + "  " + path.name + "\n")
        for path, digest in inputs.items():
            assert sha256_file(ROOT / path) == digest
        record.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(), outputs=outputs,
            notebook_executed_sha256=sha256_file(NOTEBOOK), html_sha256=sha256_file(NOTEBOOK.with_suffix('.html')),
            environment_lock_sha256=sha256_file(ROOT / 'envs/lock-2026-09-08.txt'))
        (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        (out / "manifest.json.sha256").write_text(sha256_file(out / "manifest.json") + "  manifest.json\n")
        with (ROOT / "results/RUNS.md").open("a") as handle:
            handle.write(f"- [{render_id}](runs/{render_id}/manifest.json): notebook 08 rendering of `{run.name}` with independent check `{check.name}`.\n")
        print(f"COMPLETED {out}", flush=True)
    except BaseException as error:
        out.mkdir(parents=True, exist_ok=True)
        nbformat.write(n, out / "partial.ipynb")
        record.update(status="failed", finished_utc=datetime.now(timezone.utc).isoformat(), error=str(error))
        (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
