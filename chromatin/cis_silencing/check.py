#!/usr/bin/env python
"""Re-derive both summary tables from the committed pair list.

Rebuilds the distance profile and the per-target spread from
data/cis_silencing_pairs.csv.gz and checks them against the shipped summaries
and the README's numbers. Needs no GTF, no fold-change table and nothing else
in the repository.

    python chromatin/cis_silencing/check.py
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
NEAR_BP = 2000   # inclusive, as in the script

fails = []


def check(name, got, want, tol=0.0):
    ok = abs(got - want) <= tol if isinstance(want, (int, float)) and not isinstance(want, bool) \
        else got == want
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}: {got} (expected {want})")
    if not ok:
        fails.append(name)


pairs = pd.read_csv(DATA / "cis_silencing_pairs.csv.gz")
curve = pd.read_csv(DATA / "cis_silencing_curve.csv")
per_target = pd.read_csv(DATA / "cis_per_target.csv")

print("cis silencing")
check("pairs within +/- 100 kb", len(pairs), 300)

# the pair list keeps the guide's own target; every summary below drops it
own = pairs["is_own_target"].astype(bool)
check("own-target rows in the pair list", int(own.sum()), 85)
pairs = pairs[~own]
check("neighbour pairs once those are dropped", len(pairs), 215)

# --- the spreading profile ------------------------------------------------
near = pairs[pairs["abs_distance"] < 250]
check("median neighbour inside 250 bp",
      round(float(near["lfc_log2_vs_construction"].median()), 2), -2.88, 0.005)
check("  fraction of those below -1",
      round(float((near["lfc_log2_vs_construction"] < -1).mean()), 3), 0.889, 0.001)

far = pairs[(pairs["abs_distance"] >= 25000) & (pairs["abs_distance"] < 50000)]
check("median neighbour at 25-50 kb",
      round(float(far["lfc_log2_vs_construction"].median()), 2), -0.10, 0.005)
check("  fraction of those below -1",
      round(float((far["lfc_log2_vs_construction"] < -1).mean()), 3), 0.0, 0.001)
check("silencing is steeply local",
      bool(near["lfc_log2_vs_construction"].median() < far["lfc_log2_vs_construction"].median()),
      True)
check("distance bins in the shipped curve", len(curve), 8)

# --- the between-guide spread --------------------------------------------
close = pairs[pairs["abs_distance"] <= NEAR_BP]
recs = []
for (tg, nbr), g in close.groupby(["target_gene", "neighbour"]):
    if g["spacer"].nunique() < 2:        # a single guide says nothing about spread
        continue
    v = g.groupby("spacer")["lfc_log2_vs_construction"].first()
    recs.append(dict(target_gene=tg, neighbour=nbr, n_guides=len(v),
                     min_lfc=v.min(), max_lfc=v.max(),
                     range_lfc=v.max() - v.min(), median_lfc=v.median()))
rebuilt = pd.DataFrame(recs).sort_values("range_lfc", ascending=False)

check("targets with a neighbour inside 2 kb", len(rebuilt), 6)
check("  of those, with four guides", int((rebuilt["n_guides"] == 4).sum()), 5)
check("widest spread is IFT25/LRRC42",
      f'{rebuilt.iloc[0]["target_gene"]}/{rebuilt.iloc[0]["neighbour"]}', "IFT25/LRRC42")
check("  its spread", round(float(rebuilt.iloc[0]["range_lfc"]), 3), 2.889, 0.0015)

merged = rebuilt.merge(per_target, on=["target_gene", "neighbour"], suffixes=("_new", "_old"))
check("rebuilt table matches the shipped one", len(merged), 6)
for col in ["min_lfc", "max_lfc", "range_lfc", "median_lfc"]:
    worst = float((merged[f"{col}_new"] - merged[f"{col}_old"]).abs().max())
    check(f"  {col} agrees to 1e-4", round(worst, 6) < 1e-4, True)

print()
if fails:
    print(f"{len(fails)} check(s) failed: {', '.join(fails)}")
    sys.exit(1)
print("All checks passed.")
