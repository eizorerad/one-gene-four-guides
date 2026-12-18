#!/usr/bin/env python3
"""Linked enhancer count against excess between-guide disagreement E.

Joins chromatin/data/target_enhancer_architecture.csv to this repository's own
per-target panel (notebooks/data/panel_N120.csv) and recomputes the correlation,
so the test runs on E as this repository measures it rather than on an imported
value. The partial correlation controls for within-guide repeatability (same)
and response magnitude.

Needs only numpy, pandas and scipy, all already in the Pixi environment.

Usage:  python chromatin/enhancer_vs_disagreement.py [--write-check]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
ARCH = ROOT / "chromatin" / "data" / "target_enhancer_architecture.csv"
PANEL = ROOT / "notebooks" / "data" / "panel_N120.csv"
CHECK = ROOT / "chromatin" / "data" / "enhancer_vs_disagreement.csv"


def partial_spearman(x, y, covars):
    """Spearman correlation of x and y with covars ranked and regressed out."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    M = np.column_stack([np.ones(len(rx))] + [stats.rankdata(c) for c in covars])
    ex = rx - M @ np.linalg.lstsq(M, rx, rcond=None)[0]
    ey = ry - M @ np.linalg.lstsq(M, ry, rcond=None)[0]
    return stats.pearsonr(ex, ey)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-check", action="store_true",
                    help="write the per-target table next to the inputs")
    a = ap.parse_args()

    arch = pd.read_csv(ARCH).set_index("target_gene")
    panel = pd.read_csv(PANEL).set_index("target")

    missing = sorted(set(panel.index) - set(arch.index))
    if missing:
        sys.exit(f"no enhancer architecture for: {missing}")

    tab = pd.DataFrame(
        {"n_enhancers_ext": arch.re2g_ext_n_enhancers.reindex(panel.index).astype(int),
         "n_enhancers_std": arch.re2g_n_enhancers.reindex(panel.index).astype(int),
         "E": panel.E, "same": panel["same"], "other": panel.other})

    for model, col in (("rE2G-Extended", "n_enhancers_ext"), ("rE2G standard", "n_enhancers_std")):
        n = tab[col]
        rho, p = stats.spearmanr(n, tab.E)
        prho, pp = partial_spearman(n, tab.E, [tab["same"], tab.other])
        loo = [stats.spearmanr(tab.drop(g)[col], tab.drop(g).E).pvalue for g in tab.index]
        print(f"{model:>14}: rho = {rho:+.3f}, p = {p:.4f} (n = {len(tab)}); "
              f"partial rho = {prho:+.3f}, p = {pp:.4f}; "
              f"leave-one-out p below 0.05 in {sum(q < 0.05 for q in loo)}/{len(loo)} "
              f"(range {min(loo):.4f}-{max(loo):.4f})")

    # The association should sit with the excess, not with how well a guide repeats.
    print(f"{'specificity':>14}: rho of the Extended count with same = "
          f"{stats.spearmanr(tab.n_enhancers_ext, tab['same'])[0]:+.3f}")

    print()
    print(tab.sort_values("E", ascending=False).round(4).to_string())

    if a.write_check:
        tab.to_csv(CHECK)
        print(f"\nwrote {CHECK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
