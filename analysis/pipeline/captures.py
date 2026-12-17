"""Measure repeatability separately in each capture and with deliberately mixed controls."""

from study import ROOT, RUNS, PAPER, CHECKS, module
from ogfg import alt_representation as ar
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd

tc = module("33_run_timecourse.py")
runs = json.loads((ROOT / "config/timecourse_runs_v1.json").read_text())["runs"]
series = {}
for capture, run in runs.items():
    if capture == "audit":
        continue
    audit, _ = tc.prepare(
        capture, dict(detection_fraction=0.01, programme_min_genes=10)
    )
    print(capture, audit["selected_cells"], flush=True)
    rows = []
    for target, d in tc.G["data"].items():
        smallest = min(map(len, d["groups"]))
        p = (
            ar.part1_measure(d, d["target_index"], n_main=120, n_ref=60, repeats=100)
            if smallest >= 180
            else dict(same=np.nan, other=np.nan, E=np.nan)
        )
        rows.append(
            dict(
                target=target,
                features=len(d["names"]),
                smallest_guide=smallest,
                same=p["same"],
                other=p["other"],
                E=p["E"],
            )
        )
    dest = RUNS / Path(run).name
    dest.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows).sort_values("target")
    frame.to_csv(dest / "part1.csv", index=False)
    series[capture] = frame.set_index("target").same
    tc.G.clear()
    gc.collect()
order = [
    "K562_Day14_CRISPRi",
    "K562_Day7",
    "K562_Day10",
    "A549_Day7",
    "K562_Day4",
    "K562_Day14_mock_mixed",
]
comparison = pd.DataFrame(series)[order].sort_index().rename_axis("gene")
comparison.to_csv(CHECKS / "capture_controls.csv", float_format="%.3f", na_rep="—")
comparison[order[:4]].to_csv(PAPER / "repeatability.csv", float_format="%.3f")
print("Above 0.75:", (comparison > 0.75).sum().to_dict())
