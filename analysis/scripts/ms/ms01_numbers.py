"""Print the numbers ms01's prose quotes, from the Part 1 run (writes nothing).

    python scripts/ms/ms01_numbers.py <part1 run id>
"""
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
run = ROOT / "results/runs" / sys.argv[1]
audit = json.loads((ROOT / "results/runs/20261023T142046Z_ms_audit/audit_summary.json").read_text())
adm = {tuple(x.split("_")) for x in audit["admitted_B120"]}
u = pd.read_csv(run / "units.csv")
u = u[(u.budget == "B120") & u.available.astype(bool)]
for variant in ("primary", "depth-adjusted", "stimulus-dropped"):
    v = u[u.variant == variant]
    t = v.groupby("line").agg(units=("same", "size"), above=("same", lambda s: int((s > 0.75).sum())),
                              same_median=("same", "median"), E_median=("E", "median"), E_pos=("E", lambda s: int((s > 0).sum())))
    t["f"] = t.above / t.units
    print(variant); print(t.round(3)); print("all lines f", round((v.same > 0.75).mean(), 3), "units", len(v))
kd = pd.read_csv(run / "knockdown.csv")
kd = kd[kd.informative.astype(bool)]
kd = kd[[(l, p) in adm for l, p in zip(kd.line, kd.pathway)]]
print(kd.groupby("line").agg(guides=("reduced", "size"), reduced=("reduced", "sum"), median=("kd", "median")).assign(
    share=lambda d: d.reduced / d.guides).round(3))
sel = pd.read_csv(run / "selection.csv")
sel = sel[[(l, p) in adm for l, p in zip(sel.line, sel.pathway)]]
print(sel.groupby("available_B120").agg(units=("signal_median", "size"), signal_median=("signal_median", "median"),
                                        signal_max=("signal_max", "median")).round(3))
mix = pd.read_csv(run / "mixscale.csv").drop_duplicates(["line", "pathway", "target"])
print("mixscale constant", int(mix.constant_score.sum()), "of", len(mix), "KW<0.05", int((mix.kruskal_p < 0.05).sum()),
      "of", int(mix.kruskal_p.notna().sum()))
print(json.dumps(json.loads((run / "verdicts.json").read_text())["B120"]["K562"]["law"]))
