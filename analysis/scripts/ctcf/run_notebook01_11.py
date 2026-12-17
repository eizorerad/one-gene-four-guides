"""Execute notebook 01.11 (CTCF around the guides); save HTML and provenance.

The runner of notebook 01.6b (`scripts/68_run_notebook01_6b.py`), reused. It rebuilds both copies from
`scripts/nb01_11/` first, so the executed cells always match the hashed sources. The Russian main copy gets the run
directory and manifest. The English copy runs the same code with translated text, so it must write byte-identical
tables and figures; its run directory is compared with the Russian one and removed.

    micromamba run -n ogfg python scripts/ctcf/run_notebook01_11.py        # inside a Slurm job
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
sys.path.insert(0, str(ROOT / "scripts/nb01_11"))
import build  # noqa: E402

NOTEBOOK = ROOT / "notebooks/01_11_ctcf_context.ipynb"
ENGLISH = ROOT / "notebooks/eng/01_11_ctcf_context.ipynb"
CELL_TIMEOUT = 1800
DECISION = "docs/decisions/306-ctcf-notebook.md"
METHOD = {
    "notebook": "reads only manifested runs; it computes no new test and fits no model",
    "maps": "gene_map_<gene>.png of the 01.6 run, reused unchanged, with ctcf_tracks_<gene>.png beneath on the same x range",
    "ctcf_support": "base-level support over five K562 CTCF experiments; support >= 2 is primary (decision 300 Amendment 1)",
    "cohesin": "RAD21 and SMC3 ChIP-seq peaks and fold change, K562",
    "motifs": "withdrawn: no FIMO hit survives BH over every tested position (Amendment 2)",
    "outcome": "01.6b panels rebuilt on all genes; Wilcoxon rank-sum against depth-matched calibration controls",
    "b": "within-gene Spearman of footprint CTCF with KD, mean over set A, permutation null, Holm over {B1, B2}",
    "c": "no admissible test (Amendment 2 §3); the configuration is shown descriptively",
    "d": "masked design audit only; no CTCF value was read (Amendment 4)",
    "e": "E(a) CTCF mRNA one-sided down; E(b) ULM over the CollecTRI CTCF regulon; E(c) correlation with the Replogle "
         "CTCF profile against composition-matched references, raw and after the common axis",
    "f": "descriptive rates by mismatch class x CTCF with target-clustered intervals; no p-values",
    "figure_quantisation": "run figures are displayed at 128 colours; the files on disk are unchanged",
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
    runs = [ROOT / "results/runs" / name for name in [
        "20260929T215332Z_notebook01_6", "20261029T190142Z_ct_panels", "20261029T200642Z_ct_features",
        "20261029T214406Z_ct_maps", "20261029T204436Z_ct_b", "20261029T205038Z_ct_e", "20261029T205654Z_ct_eb",
        "20261029T211736Z_ct_ec", "20261029T205926Z_ct_d", "20261029T211204Z_ct_d_audit", "20261029T205243Z_ct_f"]]
    inputs = [path for run in runs for path in sorted(run.iterdir())
              if path.suffix != ".sha256" and path.name != "manifest.json"]
    inputs += [ROOT / "src/ogfg" / name for name in ["ctcf_features.py", "ctcf_panels.py", "ctcf_relations.py"]]
    inputs += [path for pattern in ["*.py", "*.md", "*.json"] for path in sorted((ROOT / "scripts/nb01_11").glob(pattern))]
    assert len(list((ROOT / "results/runs/20260929T215332Z_notebook01_6").glob("gene_map_*.png"))) == 16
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
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_ct_nb01_11"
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
        "run_id": run_id, "analysis": "ctcf_notebook_01_11", "git_commit": commit,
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
        handle.write(f"- [{run_id}](runs/{run_id}/manifest.json): notebook 01.11, CTCF around the guides - where it "
                     f"is relative to the 64 guides and what it relates to in the knockdown and the response; reads "
                     f"only manifested runs; source `{digest[:12]}`.\n")
    print(f"Completed: {run_id} ({len(notebook.cells)} cells, {len(outputs)} outputs)", flush=True)


if __name__ == "__main__":
    main()
