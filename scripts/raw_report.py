"""Assemble the freshly computed outputs, then execute the notebooks without saved outputs."""

import argparse
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import nbformat
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("OGFG_WORK", BASE / "analysis/work")).resolve()
ROOT = WORK / "rebuilt"


def call(*cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage():
    if ROOT == BASE or not (ROOT / "notebooks/data/guide_table.csv").exists():
        raise ValueError(f"Missing computed results in {ROOT}")
    for part in [
        "scripts",
        "source/figures",
        "source/tables",
        "analysis/config",
        "notebooks/records",
    ]:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    # The introduction uses one schematic. The notebooks regenerate the data figures.
    illustration = Path("source/figures/COTL1-revised.pdf")
    shutil.copyfile(BASE / illustration, ROOT / illustration)
    for pat in [
        "source/*.tex",
        "source/plots.py",
        "scripts/*.py",
        "scripts/typeset.sh",
        "notebooks/run_all.sh",
        "notebooks/figstyle.py",
        "analysis/config/timecourse_runs_v1.json",
    ]:
        for src in BASE.glob(pat):
            shutil.copyfile(src, ROOT / src.relative_to(BASE))
    shutil.copytree(
        BASE / "analysis/src",
        ROOT / "analysis/src",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for path in [BASE / "walkthrough.ipynb", *BASE.glob("notebooks/*.ipynb")]:
        nb = nbformat.read(path, as_version=4)
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        nbformat.write(nb, ROOT / path.relative_to(BASE))
    inputs = ROOT / "notebooks/data"
    inventory = [
        (p.name, digest(p), p.stat().st_size, "Recomputed from study inputs")
        for p in sorted(inputs.iterdir())
        if p.is_file() and p.name != "inputs.tsv"
    ]
    pd.DataFrame(inventory, columns=["name", "sha256", "bytes", "what"]).to_csv(
        inputs / "inputs.tsv", sep="\t", index=False
    )
    paths = [
        path
        for d in ["data/runs", "source/data", "checks"]
        for path in (ROOT / d).rglob("*")
        if path.is_file()
    ]
    paths.extend(
        [inputs / "inputs.tsv", ROOT / "analysis/config/timecourse_runs_v1.json"]
    )
    (ROOT / "data/SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.relative_to(ROOT)}\n" for path in sorted(paths))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Run the figure notebooks before the external analysis finishes. No PDFs.",
    )
    args = parser.parse_args()
    stage()
    if not args.figures_only:
        call(sys.executable, "scripts/verify.py")
    call("sh", "notebooks/run_all.sh")
    call(sys.executable, "source/plots.py")
    if not args.figures_only:
        call(sys.executable, "scripts/execute.py")
        call("sh", "scripts/typeset.sh", "source")
        print("Fresh PDFs:", ROOT / "build")
