"""Paths shared by the raw-data workflow. No archived results are searched."""

import importlib.util
import os
from pathlib import Path
import sys
from convert import BASE, WORK, RAW, GMT, HASH, verify

sys.path.insert(0, str(BASE / "src"))
ROOT = WORK
OUT = WORK / "rebuilt"
TABLE = OUT / "notebooks/data"
RUNS = OUT / "data/runs"
PAPER = OUT / "source/data"
CHECKS = OUT / "checks"
DATA = ROOT / "data/interim/K562_Day14_CRISPRi"
CORES = int(os.environ.get("OGFG_CORES", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
for d in [TABLE, RUNS, PAPER, CHECKS]:
    d.mkdir(exist_ok=True, parents=True)


def initialize():
    """Resolve inputs from the workspace, with raw data always read-only."""
    for dest, origin in [(WORK / "data/raw", RAW), (WORK / "config", BASE / "config")]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(origin, target_is_directory=True)
        if dest.resolve() != origin.resolve():
            raise ValueError(f"Wrong project path at {dest}")
    for key in HASH:
        if not key.lower().endswith(".rds"):
            verify(key)
    print("Verified reference data", flush=True)


def module(filename):
    """Import a historical script as a library without invoking its cluster entry point."""
    path = BASE / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = obj
    spec.loader.exec_module(obj)
    obj.ROOT = WORK
    return obj


if __name__ == "__main__":
    initialize()
