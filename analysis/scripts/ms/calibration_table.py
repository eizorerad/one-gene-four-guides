"""Print the protocol's calibration table from the manifested `*_ms_recurrence_calibration` runs (writes nothing).

Per statistic and scenario: the rejection rate at alpha = 0.05 under the pairing null, the sign-flip null and their
intersection-union, with the Clopper-Pearson 95 % interval of the intersection-union rate, from the latest run that
holds the scenario at the requested version.

    python scripts/ms/calibration_table.py 6 T1,T2a,KD,N3,T2d,T2c
"""
import json
from pathlib import Path
import sys

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ms"))
from md_table import markdown

version, wanted = int(sys.argv[1]), sys.argv[2].split(",")
frames = []
for run in sorted(ROOT.glob("results/runs/*_ms_recurrence_calibration")):
    m = json.loads((run / "manifest.json").read_text())
    if m["status"] != "completed" or m["parameters"].get("version", 2) != version:
        continue
    t = pd.read_csv(run / "calibration.csv").assign(run=run.name[:16])
    frames.append(t)
t = pd.concat(frames).drop_duplicates(["scenario", "statistic"], keep="last")
t = t[t.statistic.isin(wanted)].copy()
k = (t.reject_iut * t.panels).round().astype(int)
t["iut_95"] = [f"{stats.beta.ppf(0.025, x, n - x + 1) if x else 0:.3f}–{stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1:.3f}"
               for x, n in zip(k, t.panels)]
t = t[["statistic", "scenario", "reject_pairing", "reject_flip", "reject_iut", "iut_95", "mean_genes", "run"]]
t["statistic"] = pd.Categorical(t.statistic, wanted)
print(markdown(t.sort_values(["statistic", "scenario"]).round(3)))
