"""Execute one Mixscale-series notebook (Russian, manifested) and check its English copy byte for byte. A copy of the
sibling series' `scripts/91_run_mx_notebook.py` (read-only there) with this series' paths and run ids `<UTC>_ms_<nb>`.

The notebook reads only manifested runs (`spec.json` "runs": each manifest's status and output hashes are verified by
the notebook itself through `verify_manifest`) and writes its tables and figures to `results/runs/<run_id>/`, the run
id coming from `OGFG_RUN_ID`. The runner rebuilds both copies first (`scripts/ms/mslib.py`), so the executed cells
match the hashed sources; executes the Russian copy (no error, no stderr); writes the HTML; then executes the English
copy in a check directory, requires that it writes exactly the same files, byte-identical, removes the check
directory, and records the comparison in the manifest. Protocol mixscale-series-v1 §11.

    micromamba run -n ogfg python scripts/ms/run_notebook.py ms01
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
sys.path.insert(0, str(ROOT / "scripts/ms"))
import mslib  # noqa: E402

CELL_TIMEOUT = 3600
PROTOCOL = "docs/protocol/mixscale-series-v1.md"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hash(notebook):
    return hashlib.sha256(json.dumps([(c.cell_type, c.source) for c in notebook.cells], ensure_ascii=False).encode()).hexdigest()


def execute(path, run_id, html=True):
    os.environ["OGFG_RUN_ID"] = run_id
    notebook = nbformat.read(path, as_version=4)
    digest = source_hash(notebook)
    NotebookClient(notebook, timeout=CELL_TIMEOUT, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert cell.execution_count is not None, "a code cell did not run"
        for output in cell.get("outputs", []):
            assert output.output_type != "error", output.get("evalue")
            assert output.get("name") != "stderr", output.get("text")
    nbformat.write(notebook, path)
    if html:
        body, _ = HTMLExporter().from_notebook_node(notebook)
        path.with_suffix(".html").write_text(body)
    return notebook, digest


def main():
    nb = sys.argv[1]
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this cluster execution script inside an active Slurm allocation.")
    subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], check=True, capture_output=True)
    if any(os.environ.get(k) != "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")):
        raise RuntimeError("Set all four numerical-library thread limits to 1.")
    spec, path_ru, path_en = mslib.build(nb)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = sorted(p for p in (ROOT / "scripts/ms" / nb).glob("*") if p.is_file()) + \
        [ROOT / "scripts/ms/mslib.py", Path(__file__).resolve(), ROOT / PROTOCOL, ROOT / (PROTOCOL + ".sha256")] + \
        [ROOT / p for p in spec.get("sources", [])]
    for p in sources:
        rel = str(p.relative_to(ROOT))
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode != 0 or \
                subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode != 0:
            raise ValueError(f"Commit the notebook source first: {rel}")
    inputs = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    for key, name in spec["runs"].items():
        manifest = ROOT / "results/runs" / name / "manifest.json"
        record = json.loads(manifest.read_text())
        assert record["status"] == "completed", (key, name)
        inputs[str(manifest.relative_to(ROOT))] = sha256(manifest)
    started = datetime.now(timezone.utc)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_ms_{nb}"
    print(f"{len(inputs)} inputs hashed; commit {commit[:12]}", flush=True)
    notebook, digest = execute(path_ru, run_id)
    out = ROOT / "results/runs" / run_id
    written = sorted(p.name for p in out.iterdir())
    check_id = f"{stamp}_ms_{nb}_en_check"
    notebook_en, digest_en = execute(path_en, check_id)
    check = ROOT / "results/runs" / check_id
    english = sorted(p.name for p in check.iterdir())
    assert written == english, f"the copies wrote different files: {set(written) ^ set(english)}"
    match, mismatch, errors = filecmp.cmpfiles(out, check, english, shallow=False)
    assert not mismatch and not errors, (mismatch, errors)
    shutil.rmtree(check)
    outputs = {}
    for p in sorted(out.iterdir()):
        if p.name.endswith(".sha256"):
            continue
        outputs[str(p.relative_to(ROOT))] = sha256(p)
        p.with_name(p.name + ".sha256").write_text(outputs[str(p.relative_to(ROOT))] + "  " + p.name + "\n")
    artefacts = {str(p.relative_to(ROOT)): sha256(p) for p in
                 [path_ru, path_ru.with_suffix(".html"), path_en, path_en.with_suffix(".html")]}
    parameters = json.loads((out / "parameters.json").read_text()) if (out / "parameters.json").exists() else {}
    manifest = {
        "run_id": run_id, "analysis": f"mixscale_series_notebook_{nb}", "status": "completed", "git_commit": commit,
        "protocol": PROTOCOL, "protocol_sha256": sha256(ROOT / PROTOCOL), "decision": spec.get("decision"),
        "notebook_source_sha256": digest, "english_source_sha256": digest_en, "parameters": parameters,
        "runs_read": spec["runs"], "inputs": inputs, "outputs": outputs, "artefacts": artefacts,
        "english_check": {"check_run_id": check_id, "identical_files": len(match), "removed_after_check": True},
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "env_lock_sha256": sha256(ROOT / "envs/lock-2026-09-08.txt"),
        "runner_versions": {p: importlib.metadata.version(p) for p in ["nbclient", "nbconvert", "nbformat"]},
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out / "manifest.json.sha256").write_text(sha256(out / "manifest.json") + "  manifest.json\n")
    with (ROOT / "results/RUNS.md").open("a") as handle:
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): Mixscale series notebook {nb} "
                     f"({spec['notebook']}, RU + EN byte-identical in {len(match)} files); source `{commit[:7]}`.\n")
    print(f"Completed: {run_id} ({len(notebook.cells)} cells, {len(outputs)} outputs; English copy identical in "
          f"{len(match)} files)", flush=True)


if __name__ == "__main__":
    main()
