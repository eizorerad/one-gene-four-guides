"""Reproduce the 25 depth-adjusted size checks. Each checkpoint covers 20 panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
import numpy as np
import pandas as pd
from study import BASE, ROOT, RUNS, CHECKS, CORES, module
from external import NT, DESIGN, PREPARE

adm = module("p4/c2_admission.py")
DEST = RUNS / "20261029T062108Z_p4_c2_admission_collect"
SIZE = 20


def fingerprint():
    h = hashlib.sha256()
    paths = [
        NT / "nt_inputs.npz",
        NT / "guide_depth.csv",
        NT / "strata.csv",
        DESIGN / "layout.csv",
        PREPARE / "strata_nt.csv",
        BASE / "pixi.lock",
        BASE / "pipeline/calibrate.py",
    ]
    paths += sorted((BASE / "src/ogfg").glob("p4_c2*.py"))
    paths += [
        BASE / "scripts/p4" / name
        for name in ["c2_admission.py", "c2_design_round12.py", "c2_design_round18.py"]
    ]
    for path in paths:
        h.update(path.read_bytes())
    return h.hexdigest()


def simulate(spec):
    directory, job, start, stop = spec
    name, kind, tier, tag, _, scenario, _, B = job
    path = directory / f"{tag}-{start:04d}-{stop:04d}.json"
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        rows = []
        for panel in range(start, stop):
            result = adm.one_panel((name, tag, panel, scenario, False, B))
            rows.append(dict(row=name, kind=kind, tier=tier, **result))
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, default=lambda x: x.item(), allow_nan=False))
        temp.replace(path)
    if [(r["row"], r["panel"]) for r in rows] != [
        (name, i) for i in range(start, stop)
    ]:
        raise ValueError(f"Bad checkpoint {path}")
    return rows


def main(smoke):
    adm.r18.init(ROOT)
    cache = ROOT / "calibration" / fingerprint()
    cache.mkdir(parents=True, exist_ok=True)
    batches = []
    for group in adm.GROUPS:
        for job in adm.jobs_for(group):
            count = 1 if smoke else job[4]
            for start in range(0, count, SIZE):
                batches.append((cache, job, start, min(start + SIZE, count)))
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=CORES) as pool:
        for i, block in enumerate(pool.map(simulate, batches), 1):
            rows.extend(block)
            if i == 1 or i % 25 == 0:
                print(
                    f"{len(rows)} panels in {time.monotonic() - start:.1f} seconds",
                    flush=True,
                )
    if smoke:
        print("Smoke only. No inference or publication outputs.")
        return
    table = adm.summarise(pd.DataFrame(rows)).rename(
        columns={"share_at_cap": "cap_share"}
    )
    if len(table) != 25 or not table.panels.eq(2000).all():
        raise ValueError("Incomplete size experiment")
    table["s2_pass"] = table.s2_lower <= 0.05
    table["s1_flag"] = table.ci_high > 0.08
    DEST.mkdir(exist_ok=True)
    table.to_csv(DEST / "rows.csv", index=False)
    table["status"] = np.where(table.s2_pass, "passes", "exceeds nominal")
    table[
        ["row", "tier", "panels", "rejections", "rate", "ci_low", "ci_high", "status"]
    ].to_csv(CHECKS / "simulation_size.csv", index_label="index", float_format="%.4f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
