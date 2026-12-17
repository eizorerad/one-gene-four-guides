"""Execute notebook 01.6b (transcriptome response of every guide under the 01.6 locus maps); save HTML and provenance.

The runner rebuilds both copies from `scripts/nb01_6b/` first, so the executed cells always match the hashed sources.
The Russian main copy gets the run directory and manifest. The English copy runs the same code with translated text,
so it must write byte-identical tables and figures; its run directory is compared with the Russian one and removed.
Numeric parameters come from `parameters.json`, written by the notebook's kernel; the method descriptions are text.

    micromamba run -n ogfg python scripts/nb01_6b/build.py
    micromamba run -n ogfg python scripts/68_run_notebook01_6b.py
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
sys.path.insert(0, str(ROOT / "scripts/nb01_6b"))
import build  # noqa: E402

NOTEBOOK = ROOT / "notebooks/01_6b_guide_response.ipynb"
ENGLISH = ROOT / "notebooks/eng/01_6b_guide_response.ipynb"
CELL_TIMEOUT = 1800
DECISION = "docs/decisions/031-notebook-01-6b-guide-response.md"
NB016 = ROOT / "results/runs/20260929T215332Z_notebook01_6"
NB015 = ROOT / "results/runs/20260927T202534Z_notebook01_5"
METHOD = {
    "reference": "calibration control pool of notebooks 01-01.6",
    "cells_per_panel": "every guide of a gene subsampled to the gene's smallest guide (N); fifth panel N evaluation controls",
    "depth_matching": "10 bins of log10 total UMI, edges at calibration quantiles; largest calibration sample with the panel's bin shares",
    "effect": "log2 ratio of mean CP10k (the 01.6 knockdown definition)",
    "test": "two-sided Wilcoxon rank-sum, normal approximation, continuity correction, zero-tie correction; cells as observations",
    "multiple_testing": "Benjamini-Hochberg over all tested genes, per panel, q < 0.05",
    "gene_universe": "detected in >= 5% of calibration controls, plus the 16 targets",
    "comparison_statistic": "Welch z on log1p CP10k (notebook 01.5 private z), controls vs controls only",
    "neighbours": "median GENCODE v32 TSS within 100 kb of the target's",
    "promoter_sites": "notebook 01.5 table, +-500 bp of TSS, <= 3 mismatches",
    "direction": "sign of the rank-sum z",
    "point_classes": "shared = a sibling passes with the same sign; opposite = only with the opposite sign; private = no sibling passes",
    "depth_check": "shallow guides: evaluation controls paired cell by cell at nearest log depth, against all and depth-matched calibration",
    "descriptive_patterns": "quiet: every guide below the threshold; one guide: leader >= threshold and >= fold x (second + 1)",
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
    """Execute the notebook in place with a fixed run id; require no errors and no stderr; write HTML."""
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
    registry = {}
    for line in (ROOT / "data/raw/CHECKSUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        registry[name.strip().removeprefix("./")] = digest
    inputs = [ROOT / "data/interim/K562_Day14_CRISPRi" / name for name in [
        "cells.csv", "genes_all.csv", "counts_csc_i.int32.bin", "counts_csc_p.float64.bin", "counts_csc_x.int32.bin"]]
    inputs += [NB016 / "guide_features.csv", *sorted(NB016.glob("gene_map_*.png")), NB015 / "promoter_sites_le3mm.csv",
               ROOT / "data/raw/annotation/gencode.v32.primary_assembly.annotation.gtf.gz",
               ROOT / "src/ogfg/guide_response.py", ROOT / "src/ogfg/sequence_scan.py", ROOT / "tests/test_guide_response.py"]
    inputs += [path for pattern in ["*.py", "*.md", "*.json"] for path in sorted((ROOT / "scripts/nb01_6b").glob(pattern))]
    assert len(list(NB016.glob("gene_map_*.png"))) == 16
    checksums = {}
    for path in inputs:
        digest = sha256(path)
        sibling = path.with_name(path.name + ".sha256")
        if sibling.exists() and digest != sibling.read_text().split()[0]:
            raise ValueError(f"Input checksum mismatch: {path}")
        relative = str(path.relative_to(ROOT))
        raw_name = relative.removeprefix("data/raw/")
        if relative.startswith("data/raw/") and raw_name in registry and digest != registry[raw_name]:
            raise ValueError(f"Raw checksum differs from data/raw/CHECKSUMS.txt: {path}")
        checksums[relative] = digest
    return checksums


def untracked(paths):
    """Inputs that git does not track (their content is fixed only by the sha256 in the manifest)."""
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())  # data/ is a symlink: no pathspecs
    return sorted(p for p in paths if p not in tracked)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this cluster execution script inside an active Slurm allocation.")
    subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]], check=True, capture_output=True)
    build.main()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "scripts", "src",
                                          "config", "tests", "envs", "data/raw/CHECKSUMS.txt"], cwd=ROOT, text=True).strip())
    checksums = checked_inputs()
    not_tracked = untracked(list(checksums) + [str(Path(__file__).resolve().relative_to(ROOT))])
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_notebook01_6b"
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
        "run_id": run_id, "analysis": "explanatory_notebook_01_6b_guide_response", "git_commit": commit,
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
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 01.6b, transcriptome response of every guide "
                     f"under the 01.6 locus maps; source `{digest[:12]}`.\n")
    print(f"Completed: {run_id} ({len(notebook.cells)} cells, {len(outputs)} outputs)", flush=True)


if __name__ == "__main__":
    main()
