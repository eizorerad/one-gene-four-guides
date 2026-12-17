"""C2 admission, the decision (protocol v4 §5; consultation 211): computed from the admission groups' per-panel files.

Reads the per-panel file of exactly one certified run per group (`*_p4_c2_admission_<group>`: size_1..size_5, power,
stress, stability) and applies, in this order:
1. per row and representation, rejections with the scope rule (p <= 0.05 and rank below the cap; every panel in the
   denominator), Clopper-Pearson 95 % bounds, **S1** (upper bound > 0.08 flagged) and **S2** (one-sided lower bound at
   1 - 0.05/25 must be <= 0.05);
2. the **Tier-1 gate**: every Tier-1 row passes S2 in the deciding (depth-adjusted) representation;
3. the **benchmark power gate**: deciding-representation rejections on the 1,000 benchmark panels with a two-sided 95 %
   Clopper-Pearson lower bound >= 0.50;
4. the **stability rule**: per stability row, |rate at B = 4,999 - rate of the nested first 199 draws| <= 0.02 on the same
   200 panels; failure on the benchmark = non-admission; on a Tier-2 row the larger rate is the one named;
5. the **Tier-2 consequence**: if every Tier-2 row passes S2 the rejection reading is "broad" (decision 205's), otherwise
   "narrow", naming each failing class with its rate.
Admitted = Tier-1 gate and power gate and benchmark stability. The decision and every rate the readings must quote are
written to `admission.json`; nothing here reads a real response vector.

    python scripts/p4/c2_admission_collect.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

GROUPS = ["size_1", "size_2", "size_3", "size_4", "size_5", "power", "stress", "stability"]
ALPHA, J, S1_LIMIT, POWER_FLOOR, STABILITY_TOL = 0.05, 25, 0.08, 0.50, 0.02
BENCHMARK = "power_benchmark_equal_0.25"
SOURCES = ["scripts/p4/c2_admission_collect.py", "src/ogfg/run_record.py"]


def scoped(p, at_cap):
    """Rejection under the scope rule: p <= ALPHA and the selection below the cap."""
    return (np.asarray(p) <= ALPHA) & ~np.asarray(at_cap, dtype=bool)


def row_table(panels):
    """Per (row, kind, tier, representation): n, rejections, rate, CP bounds, S1 flag, S2 pass, raw crossings, cap share."""
    out = []
    for (row, kind, tier), g in panels[panels.kind != "stability"].groupby(["row", "kind", "tier"], sort=False):
        for rep in ("depth", "primary"):
            if f"{rep}_p" not in g or g[f"{rep}_p"].isna().all():
                continue
            h = g[g[f"{rep}_p"].notna()]
            n, k = len(h), int(scoped(h[f"{rep}_p"], h[f"{rep}_at_cap"]).sum())
            lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
            hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
            s2 = beta.ppf(ALPHA / J, k, n - k + 1) if k else 0.0
            out.append(dict(row=row, kind=kind, tier=int(tier), representation=rep, panels=n, rejections=k, rate=k / n,
                            ci_low=lo, ci_high=hi, s1_flag=bool(hi > S1_LIMIT), s2_lower=s2, s2_pass=bool(s2 <= ALPHA),
                            raw_crossings=int((h[f"{rep}_p"] <= ALPHA).sum()), cap_share=float(h[f"{rep}_at_cap"].mean())))
    return pd.DataFrame(out)


def stability_table(panels):
    s = panels[panels.kind == "stability"]
    out = []
    for (row, tier), g in s.groupby(["row", "tier"], sort=False):
        r4999 = float(scoped(g["depth_p"], g["depth_at_cap"]).mean())
        r199 = float(scoped(g["depth_p_first_199"], g["depth_at_cap"]).mean())
        out.append(dict(row=row, tier=int(tier), panels=len(g), rate_B4999=r4999, rate_B199=r199,
                        stable=bool(abs(r4999 - r199) <= STABILITY_TOL)))
    return pd.DataFrame(out)


def decide(panels):
    """The admission decision from all groups' per-panel rows (columns: row, kind, tier, panel, depth_p, depth_at_cap,
    optionally primary_*, depth_p_first_199)."""
    rows, stab = row_table(panels), stability_table(panels)
    dep = rows[rows.representation == "depth"]
    size = dep[dep.kind == "size"]
    tier1_fail = list(size[(size.tier == 1) & ~size.s2_pass].row)
    tier2_fail = size[(size.tier == 2) & ~size.s2_pass]
    bench = dep[dep.row == BENCHMARK].iloc[0]
    power_pass = bool(bench.ci_low >= POWER_FLOOR)
    bstab = stab[stab.row == BENCHMARK]
    bench_stable = bool(bstab.stable.iloc[0]) if len(bstab) else False
    named = []
    for r in tier2_fail.itertuples():
        st = stab[stab.row == r.row]
        rate = r.rate if not len(st) or st.stable.iloc[0] else max(r.rate, float(st.rate_B4999.iloc[0]))
        named.append(dict(row=r.row, rate=rate, rejections=int(r.rejections), panels=int(r.panels),
                          ci_low=float(r.ci_low), ci_high=float(r.ci_high)))
    admitted = not tier1_fail and power_pass and bench_stable
    return dict(admitted=admitted, tier1_failures=tier1_fail,
                benchmark=dict(rejections=int(bench.rejections), panels=int(bench.panels), rate=float(bench.rate),
                               ci_low=float(bench.ci_low), passes=power_pass, stable=bench_stable),
                unstable_rows=list(stab[~stab.stable].row), tier2_failures=named,
                reading=("not admitted" if not admitted else "broad" if not named else "narrow")), rows, stab


def main():
    runs = {}
    for g in GROUPS:
        found = sorted((ROOT / "results/runs").glob(f"*_p4_c2_admission_{g}"))
        found = [d for d in found if (d / "manifest.json.sha256").exists()]
        if len(found) != 1:
            raise SystemExit(f"group {g}: {len(found)} certified runs, need exactly one")
        verify_manifest(found[0] / "manifest.json")
        runs[g] = found[0]
    inputs = [str((runs[g] / f).relative_to(ROOT)) for g in GROUPS for f in ("manifest.json", "per_panel.csv.gz")]
    with RunRecord("p4_c2_admission_collect", inputs, SOURCES, dict(groups={g: runs[g].name for g in GROUPS}, alpha=ALPHA,
                   J=J, s1_limit=S1_LIMIT, power_floor=POWER_FLOOR, stability_tol=STABILITY_TOL), seconds=3600) as run:
        panels = pd.concat([pd.read_csv(runs[g] / "per_panel.csv.gz") for g in GROUPS], ignore_index=True)
        decision, rows, stab = decide(panels)
        save_csv(run.dir / "rows.csv", rows)
        save_csv(run.dir / "stability.csv", stab)
        write_json(run.dir / "admission.json", decision)
        run.finish(dict(admitted=decision["admitted"], reading=decision["reading"]))


if __name__ == "__main__":
    main()
