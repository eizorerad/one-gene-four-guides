#!/usr/bin/env python
"""Check the full-transcriptome comparison from the committed tables.

    python chromatin/full_space/check.py
"""

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

DATA = Path(__file__).resolve().parent / "data"
fails = []


def check(name, got, want, tol=0.0):
    ok = abs(got - want) <= tol if isinstance(want, (int, float)) and not isinstance(want, bool) \
        else got == want
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}: {got} (expected {want})")
    if not ok:
        fails.append(name)


full = pd.read_csv(DATA / "agreement_full_space.csv").set_index("target_gene")
hall = pd.read_csv(DATA / "agreement_hallmark_60_60.csv")
hall = hall[hall["level"] == "target"].set_index("target_gene")
shared = sorted(set(full.index) & set(hall.index))

print("full transcriptome space")
check("targets measured", len(full), 16)
check("genes in the representation", int(full["n_programmes"].iloc[0]), 11802)
check("targets shared with the Hallmark run", len(shared), 16)

dec = full[full["same_mean"] <= 0.75]
check("decidable targets", list(dec.index), ["CTBP1"])
check("  CTBP1 reagent share",
      round(float(dec["E_mean"].iloc[0] / dec["other_mean"].iloc[0] * 100), 1), 6.5, 0.05)

check("median same, full space", round(float(full["same_mean"].median()), 3), 0.985, 0.0015)
check("median same, Hallmark", round(float(hall.loc[shared, "same_mean"].median()), 3),
      0.879, 0.0015)
check("the floor rises without aggregation",
      bool(full["same_mean"].median() > hall.loc[shared, "same_mean"].median()), True)

rho, p = stats.spearmanr(full.loc[shared, "E_mean"], hall.loc[shared, "E_mean"])
check("E rank correlation with Hallmark", round(float(rho), 2), 0.70, 0.005)
check("  its p", round(float(p), 4), 0.0027, 0.0005)
check("the ordering survives", bool(rho > 0.5), True)

print()
if fails:
    print(f"{len(fails)} check(s) failed: {', '.join(fails)}")
    sys.exit(1)
print("All checks passed.")
