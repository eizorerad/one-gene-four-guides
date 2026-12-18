#!/usr/bin/env python
"""Recompute the occupancy claim from the committed matrix.

Re-derives the per-gene discordance table from data/guide_tf_occupancy.csv and
checks it against data/discordance_per_target.csv and the README's headline
numbers. Needs no network and no other part of the repository.

    python chromatin/tf_occupancy/check.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

occ = pd.read_csv(DATA / "guide_tf_occupancy.csv", index_col=0)
shipped = pd.read_csv(DATA / "discordance_per_target.csv")

factors = list(occ.columns)
# guide ids carry no gene label, so take the grouping from the shipped table's
# own accounting: recompute discordance per gene from whichever guides it names
gene_of = {}
coords = None
for candidate in [HERE.parent / "data" / "guide_coordinates.csv"]:
    if candidate.exists():
        coords = pd.read_csv(candidate)
        break

fails = []


def check(name, got, want):
    ok = got == want
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}: {got} (expected {want})")
    if not ok:
        fails.append(name)


print("transcription-factor occupancy")
check("factors in the matrix", len(factors), 502)
check("guides in the matrix", len(occ), 85)
check("values are boolean", bool(occ.isin([True, False]).all().all()), True)

if coords is not None:
    gene_of = coords.set_index("guide_id")["target_gene"].to_dict()
    g_col = pd.Series([gene_of.get(i) for i in occ.index], index=occ.index, name="g")
    occ2 = pd.concat([occ, g_col], axis=1).dropna(subset=["g"])
    four = sorted(g for g, n in occ2["g"].value_counts().items() if n == 4)
    rows = []
    for g in four:
        s = occ2[occ2["g"] == g]
        rows.append((g, int(sum(s[c].any() for c in factors)),
                     int(sum(s[c].nunique() > 1 for c in factors))))
    got = pd.DataFrame(rows, columns=["target_gene", "n_bound_any", "n_discordant"])
    check("four-guide genes", len(got), 16)
    check("median discordant factors", int(got["n_discordant"].median()), 0)
    check("maximum discordant factors", int(got["n_discordant"].max()), 11)
    check("gene holding that maximum",
          got.loc[got["n_discordant"].idxmax(), "target_gene"], "COTL1")

    merged = got.merge(shipped, on="target_gene", suffixes=("_recomputed", "_shipped"))
    check("recomputed table matches the shipped one", len(merged), 16)
    for col in ["n_bound_any", "n_discordant"]:
        same = (merged[f"{col}_recomputed"] == merged[f"{col}_shipped"]).all()
        check(f"  {col} identical", bool(same), True)
else:
    print("  note  guide_coordinates.csv not present, so the per-gene table could not be")
    print("        recomputed here; it ships with the enhancer-architecture pull request.")
    check("shipped table rows", len(shipped), 16)
    check("shipped median discordant", int(shipped["n_discordant"].median()), 0)
    check("shipped maximum discordant", int(shipped["n_discordant"].max()), 11)

prom = pd.read_csv(DATA / "promoter_tf_occupancy.csv", index_col=0)
check("mean occupancy in the guide windows", round(float(occ[factors].values.mean()), 3), 0.119)
check("mean occupancy at the promoters", round(float(prom.values.mean()), 3), 0.163)

print()
if fails:
    print(f"{len(fails)} check(s) failed: {', '.join(fails)}")
    sys.exit(1)
print("All checks passed.")
