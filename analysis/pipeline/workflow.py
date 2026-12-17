"""Run the analyses in isolated processes, releasing each matrix before the next stage."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time
import json
import os
from concurrent.futures import ThreadPoolExecutor
from study import WORK, CORES
from convert import INPUTS

HERE = Path(__file__).resolve().parent


def run(name, *args, cores=CORES):
    started = time.monotonic()
    print(f"Starting {name} {' '.join(args)}", flush=True)
    command = [sys.executable, "-u", str(HERE / f"{name}.py"), *args]
    subprocess.run(command, env=dict(os.environ, OGFG_CORES=str(cores)), check=True)
    record = dict(
        stage=name,
        arguments=args,
        cores=cores,
        seconds=round(time.monotonic() - started, 2),
        completed=datetime.now(timezone.utc).isoformat(),
    )
    with (WORK / "progress.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(record, flush=True)


def convert_all():
    run("study")
    workers = int(os.environ.get("OGFG_CONVERT_WORKERS", "1"))
    if workers == 1:
        run("convert", *sorted(INPUTS), cores=1)
    elif workers == 2 and CORES >= 2:
        # Separate the two largest objects and keep each R process single-threaded.
        a = ["K562_Day14_CRISPRi", "K562_Day14_CRISPRko", "TGFB", "INS", "IFNG"]
        b = ["K562_Day7", "K562_Day10", "A549_Day7", "K562_Day4", "TNFA", "IFNB"]
        if set(a + b) != set(INPUTS):
            raise ValueError("Unexpected RDS cohort")
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run, "convert", *names, cores=1) for names in (a, b)]
            for job in jobs:
                job.result()
    else:
        raise ValueError("Choose one or two R workers within OGFG_CORES")


def panel(cores=CORES):
    for stage in [
        "coordinates",
        "programmes",
        "sites",
        "strength",
        "maps",
        "expression",
        "chromatin",
        "heme",
        "captures",
        "transfer",
    ]:
        run(stage, cores=cores)


def external(cores=CORES):
    for stage in ["external", "recurrence", "residual"]:
        run(stage, cores=cores)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "convert", "panel", "external", "smoke", "calibrate"],
    )
    stage = cli.parse_args().stage
    if CORES < 1:
        raise ValueError("OGFG_CORES must be positive")
    if stage in ("all", "convert"):
        convert_all()
    if stage == "all" and CORES >= 12:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(panel, 4)
            second = pool.submit(external, CORES - 4)
            first.result()
            second.result()
    else:
        if stage in ("all", "panel"):
            panel()
        if stage in ("all", "external"):
            external()
    if stage == "smoke":
        run("calibrate", "--smoke")
    if stage in ("all", "calibrate"):
        run("calibrate")


if __name__ == "__main__":
    main()
