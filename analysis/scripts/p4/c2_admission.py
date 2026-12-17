"""C2 admission (protocol v4 §5), PLANTED DATA ONLY, on FRESH seeds - runs only under freezing decision 207.

Before anything else the script reads decision 207, finds the sha256 it records for the protocol file, and refuses to run
unless the protocol on disk matches it. Then, for one GROUP of rows (`ADMISSION_GROUP`), every outer panel is generated
by `p4_c2_world.generate_both` (both representations from the same cells; decision 206's NT truth, t5 or doubled
heterogeneity where the row says so) and tested by the production procedure `p4_c2_test.run_test` with the frozen
`Settings` (B = 199 in admission): the depth-adjusted (deciding) representation on every panel, the primary on panels
0-499 of the size rows and of the benchmark. Every panel's p-value, selected rank and cap flag are kept; nothing is
discarded. The stability group re-runs panels 0-199 of rows 7, 8, 11, 16, 18 and of the benchmark at B = 4,999 with the
same random stream, so the first 199 draws are the admission's own (nested) and the observed selection is the same.

Seeds: outer panel `SeedSequence([20261028, tag, panel])`, the test's selection and draws `[20261028, tag, panel, 1]`;
tag 16000 + row for size rows, 16100 + k for stress, 16200 + k for power. None was used in design rounds 1-19.

    ADMISSION_GROUP=size_1 MS_WORKERS=8 python scripts/p4/c2_admission.py
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import importlib.util
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import p4_c2_test as c2
from ogfg import p4_c2_world as world
from ogfg.manifest import sha256_file
from ogfg.run_record import RunRecord, save_csv, write_json

_spec = importlib.util.spec_from_file_location("c2r18", ROOT / "scripts/p4/c2_design_round18.py")
r18 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r18)

PROTOCOL = "docs/protocol/p4-c2-own-direction-v4.md"
DECISION = "docs/decisions/207-c2-frozen.md"
SOURCES = ["scripts/p4/c2_admission.py", "scripts/p4/c2_design_round18.py", "scripts/p4/c2_design_round12.py",
           "src/ogfg/p4_c2_generator.py", "src/ogfg/p4_c2_reference.py", "src/ogfg/p4_c2_statistic.py",
           "src/ogfg/p4_c2_test.py", "src/ogfg/p4_c2_world.py", "src/ogfg/ms_recurrence.py", "src/ogfg/run_record.py",
           PROTOCOL, DECISION]
SEED, ADMISSION_B, STABILITY_B, PRIMARY_PANELS, STABILITY_PANELS = 20261028, 199, 4999, 500, 200
SETTINGS = c2.Settings(B=ADMISSION_B)
WORKERS = int(os.environ.get("MS_WORKERS", "1"))

BASE = dict(amps="mixed", scale=0.15, rho=0.0, own=0.0, carriers=0.0, onehot=0.0, gauss0=0.0, offset=0.0, nuisance=0.0,
            n_axes=0, strength_cv=0.0, recurrent_dir=False, truth="nt", sparse_share=0.0, sparse_offset=0.0)
SIZE_ROWS = [  # (row, name, tier, changes) - protocol v4 §5's table
    (1, "clean_mixed", 1, {}), (2, "clean_mild", 1, dict(amps="mild")), (3, "clean_unequal", 1, dict(amps="unequal")),
    (4, "clean_intermediate", 1, dict(amps="intermediate")), (5, "clean_mixed_scale0.05", 1, dict(scale=0.05)),
    (6, "clean_mixed_scale0.30", 1, dict(scale=0.30)),
    (7, "offset_0.4_mild", 2, dict(amps="mild", offset=0.4)), (8, "offset_0.8_mild", 2, dict(amps="mild", offset=0.8)),
    (9, "offset_0.4_intermediate", 2, dict(amps="intermediate", offset=0.4)), (10, "offset_0.4_mixed", 2, dict(offset=0.4)),
    (11, "offset_0.25_plus_onehot_0.4_mild", 2, dict(amps="mild", offset=0.25, onehot=0.4)),
    (12, "sparse_offset_1.5_in_10pct_mild", 2, dict(amps="mild", sparse_share=0.10, sparse_offset=1.5)),
    (13, "onehot_0.5_mixed", 2, dict(onehot=0.5)), (14, "onehot_0.5_mild", 2, dict(amps="mild", onehot=0.5)),
    (15, "onehot_1.0_mixed", 2, dict(onehot=1.0)), (16, "gauss_zero_mean_0.4_mixed", 2, dict(gauss0=0.4)),
    (17, "gauss_zero_mean_0.8_mixed", 2, dict(gauss0=0.8)), (18, "weak_axis_0.05", 2, dict(nuisance=0.05, n_axes=1)),
    (19, "one_axis_0.10", 2, dict(nuisance=0.10, n_axes=1)), (20, "three_axes_0.25", 2, dict(nuisance=0.25, n_axes=3)),
    (21, "recurrent_direction_mixed", 1, dict(recurrent_dir=True)),
    (22, "recurrent_direction_equal", 1, dict(amps="equal", recurrent_dir=True)),
    (23, "recurrent_direction_varying_cv0.3", 1, dict(strength_cv=0.3, recurrent_dir=True)),
    (24, "t5_cells_clean_mixed", 1, dict(truth="nt_t5")),
    (25, "t5_cells_recurrent_direction_mixed", 1, dict(truth="nt_t5", recurrent_dir=True))]
STRESS_ROWS = [(1, "stress_eight_axes_0.25", dict(nuisance=0.25, n_axes=8)),
               (2, "stress_five_axes_0.25", dict(nuisance=0.25, n_axes=5)),
               (3, "stress_covariance_heterogeneity_x2", dict(truth="nt_het2"))]
EQ = dict(amps="equal", own=0.25, carriers=0.25)
POWER_ROWS = [(0, "power_benchmark_equal_0.25", 1000, EQ),
              (1, "power_equal_0.15", 500, dict(EQ, own=0.15)), (2, "power_equal_0.40", 500, dict(EQ, own=0.40)),
              (3, "power_mixed_0.25", 500, dict(EQ, amps="mixed")), (4, "power_mild_0.25", 500, dict(EQ, amps="mild")),
              (5, "power_unequal_0.25", 500, dict(EQ, amps="unequal")),
              (6, "power_on_recurrent_direction", 500, dict(EQ, recurrent_dir=True)),
              (7, "power_on_recurrent_varying", 500, dict(EQ, recurrent_dir=True, strength_cv=0.3)),
              (8, "power_t5_cells", 500, dict(EQ, truth="nt_t5")),
              (9, "power_with_onehot_0.4", 500, dict(EQ, onehot=0.4))]
GROUPS = {f"size_{i + 1}": [r for r in SIZE_ROWS if r[0] in range(5 * i + 1, 5 * i + 6)] for i in range(5)}


def jobs_for(group):
    """(name, kind, tier, tag, panels, scenario, primary_panels, B) per row of the group."""
    if group in GROUPS:
        return [(n, "size", t, 16000 + r, 2000, {**BASE, **kw}, PRIMARY_PANELS, ADMISSION_B) for r, n, t, kw in GROUPS[group]]
    if group == "stress":
        return [(n, "stress", 0, 16100 + k, 500, {**BASE, **kw}, 0, ADMISSION_B) for k, n, kw in STRESS_ROWS]
    if group == "power":
        return [(n, "power", 1 if k == 0 else 0, 16200 + k, m, {**BASE, **kw}, PRIMARY_PANELS if k == 0 else 0, ADMISSION_B)
                for k, n, m, kw in POWER_ROWS]
    if group == "stability":
        rows = [(n, "stability", t, 16000 + r, STABILITY_PANELS, {**BASE, **kw}, 0, STABILITY_B)
                for r, n, t, kw in SIZE_ROWS if r in (7, 8, 11, 16, 18)]
        k, n, _, kw = POWER_ROWS[0]
        return rows + [(n, "stability", 1, 16200 + k, STABILITY_PANELS, {**BASE, **kw}, 0, STABILITY_B)]
    raise ValueError(f"unknown group {group}")


def check_frozen():
    """The protocol on disk must carry the sha256 decision 207 records for it."""
    if not (ROOT / DECISION).exists():
        raise SystemExit(f"{DECISION} does not exist: the protocol is not frozen")
    text = (ROOT / DECISION).read_text()
    line = next((l for l in text.splitlines() if Path(PROTOCOL).name in l and re.search(r"\b[0-9a-f]{64}\b", l)), None)
    if line is None:
        raise SystemExit(f"{DECISION} records no sha256 for {PROTOCOL}")
    recorded = re.search(r"\b[0-9a-f]{64}\b", line).group(0)
    if recorded != sha256_file(ROOT / PROTOCOL):
        raise SystemExit(f"{PROTOCOL} differs from the version frozen in {DECISION}")
    return recorded


def init():
    r18.init()


def one_panel(args):
    name, tag, panel, sc, with_primary, B = args
    lay, truth = r18.LAY, r18.TRUTHS[sc["truth"]]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, tag, panel]))
    p = r18.draw(rng, sc)
    both = world.generate_both(lay, truth, world.to_raw(r18.signal(p, sc, rng), truth), rng, "panel")
    s = replace(SETTINGS, B=B)
    out = dict(panel=panel)
    for adj, label in ((True, "depth"), (False, "primary")):
        if label == "primary" and not with_primary:
            continue
        X, sig2, _ = both[adj]
        test_rng = np.random.default_rng(np.random.SeedSequence([SEED, tag, panel, 1]))
        res = c2.run_test(X, lay.stratum_idx, len(lay.strata), sig2, lay.cells, r18.W_GENE, test_rng, s)
        out[f"{label}_p"], out[f"{label}_rank"], out[f"{label}_at_cap"] = res["p"], res["rank"], res["rank_at_cap"]
        if B > ADMISSION_B:
            out[f"{label}_p_first_{ADMISSION_B}"] = (1 + int((res["null"][:ADMISSION_B] >= res["T"]).sum())) / (1 + ADMISSION_B)
    return out


def summarise(panels):
    """Per row and representation: rejections at 0.05 - a panel at the selection cap is NOT a rejection (the scope rule,
    consultation 211) and stays in the denominator - with Clopper-Pearson bounds (two-sided 95 % and the one-sided lower
    bound at 1 - 0.05/25, S2), raw threshold crossings and cap frequencies. The tiers, gates and the admission decision are
    applied by scripts/p4/c2_admission_collect.py."""
    from scipy.stats import beta
    rows = []
    for (name, kind, tier), g in panels.groupby(["row", "kind", "tier"], sort=False):
        for label in ("depth", "primary"):
            col = f"{label}_p"
            if col not in g or g[col].isna().all():
                continue
            ok = g[col].notna()
            v, cap = g.loc[ok, col], g.loc[ok, f"{label}_at_cap"].astype(bool)
            n = len(v)
            k = int(((v <= 0.05) & ~cap).sum())            # scope rule: a panel at the cap is not a rejection (211)
            rows.append(dict(row=name, kind=kind, tier=tier, representation=label, panels=n, rejections=k, rate=k / n,
                             raw_crossings=int((v <= 0.05).sum()),
                             ci_low=beta.ppf(0.025, k, n - k + 1) if k else 0.0,
                             ci_high=beta.ppf(0.975, k + 1, n - k) if k < n else 1.0,
                             s2_lower=beta.ppf(0.05 / 25, k, n - k + 1) if k else 0.0,
                             share_at_cap=float(g[f"{label}_at_cap"].dropna().mean())))
            first = f"{label}_p_first_{ADMISSION_B}"
            if first in g:
                rows[-1].update(rate_first_199=float(((g.loc[ok, first] <= 0.05) & ~cap).mean()))
    return pd.DataFrame(rows)


def main():
    group = os.environ["ADMISSION_GROUP"]
    frozen = check_frozen()
    jobs = jobs_for(group)
    with RunRecord(f"p4_c2_admission_{group}", r18.INPUTS, SOURCES,
                   dict(group=group, protocol_sha256=frozen, settings=asdict(SETTINGS), seed=SEED,
                        rows=[dict(row=n, kind=k, tier=t, tag=tag, panels=m, primary_panels=pp, B=B)
                              for n, k, t, tag, m, _, pp, B in jobs],
                        planted_only="no real response vector or outcome is read"), seconds=24 * 3600) as run:
        t0, per_panel = time.time(), []
        with ProcessPoolExecutor(WORKERS, initializer=init) as pool:
            for name, kind, tier, tag, panels, sc, primary_panels, B in jobs:
                args = [(name, tag, q, sc, q < primary_panels, B) for q in range(panels)]
                res = list(pool.map(one_panel, args, chunksize=2))
                per_panel += [dict(row=name, kind=kind, tier=tier, **r) for r in res]
                print(f"{name} done {time.time() - t0:.0f}s", flush=True)
        panels = pd.DataFrame(per_panel)
        save_csv(run.dir / "per_panel.csv.gz", panels)
        table = summarise(panels)
        save_csv(run.dir / "summary_rows.csv", table)
        write_json(run.dir / "summary.json", dict(seconds=time.time() - t0, rows=len(table)))
        run.finish(dict(group=group, seconds=time.time() - t0))


if __name__ == "__main__":
    main()
