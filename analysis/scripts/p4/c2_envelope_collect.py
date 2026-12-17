"""K562 envelope calibration, the outputs (frozen design v2 §5; decision 207): from every certified calibration run.

Per world (primary H, S1 original norms on H, depth-adjusted): replicate accounting (exactly 0..N-1, no duplicate, no
gap - N = 500, 200, 200); the distributions of N_raw (targets with V2) and N_q (with V2*); the pre-specified Pr(N >= 1)
and Pr(N >= 2) for both; the tails at that representation's observed counts - H (primary and S1): Pr(N_raw >= 3),
Pr(N_q >= 2); depth-adjusted: Pr(N_raw >= 4) and the trivial Pr(N_q >= 0) = 1 - labelled as computed with the observed
counts known; each target's V2 and V2* rates (secondary: PDHA1 and CTBP1 were selected after the panel was examined);
availability. Every probability with its numerator, denominator and 95 % Clopper-Pearson interval. Conditional plug-in
frequencies under the fitted common-direction model - never p-values.

    python scripts/p4/c2_envelope_collect.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg.run_record import RunRecord, save_csv, verify_manifest, write_json

WORLDS = {"primary": (500, 3, 2), "norms": (200, 3, 2), "depth": (200, 4, 0)}     # replicates, observed N_raw, N_q
SOURCES = ["scripts/p4/c2_envelope_collect.py", "src/ogfg/run_record.py"]


def cp(k, n):
    return (float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)


def prob(event):
    k, n = int(np.sum(event)), len(event)
    lo, hi = cp(k, n)
    return dict(k=k, n=n, p=k / n, ci_low=lo, ci_high=hi)


def summarise(per, world):
    """per: rows (replicate, target, V2, V2_star, available) of one world."""
    n_rep, obs_raw, obs_q = WORLDS[world]
    reps = sorted(per.replicate.unique())
    if reps != list(range(n_rep)):
        raise ValueError(f"{world}: replicates {reps[:3]}... ({len(reps)}) are not exactly 0..{n_rep - 1}")
    if per.groupby("replicate").target.nunique().ne(16).any() or len(per) != 16 * n_rep:
        raise ValueError(f"{world}: not 16 targets in every replicate exactly once")
    counts = per.groupby("replicate").agg(N_raw=("V2", "sum"), N_q=("V2_star", "sum"))
    out = dict(world=world, replicates=n_rep, observed=dict(N_raw=obs_raw, N_q=obs_q),
               N_raw_distribution={int(k): int(v) for k, v in counts.N_raw.value_counts().sort_index().items()},
               N_q_distribution={int(k): int(v) for k, v in counts.N_q.value_counts().sort_index().items()},
               pr_raw_ge_1=prob(counts.N_raw >= 1), pr_raw_ge_2=prob(counts.N_raw >= 2),
               pr_q_ge_1=prob(counts.N_q >= 1), pr_q_ge_2=prob(counts.N_q >= 2),
               observed_tail_raw=prob(counts.N_raw >= obs_raw), observed_tail_q=prob(counts.N_q >= obs_q),
               incomplete_target_replicates=int((per.available < 20).sum()))
    targets = []
    for t, g in per.groupby("target"):
        targets.append(dict(world=world, target=t, **{f"V2_{k}": v for k, v in prob(g.V2.astype(bool)).items()},
                            **{f"V2star_{k}": v for k, v in prob(g.V2_star.astype(bool)).items()},
                            incomplete=int((g.available < 20).sum())))
    return out, pd.DataFrame(targets)


def main():
    runs = {}
    for world in WORLDS:
        found = [d for d in sorted((ROOT / "results/runs").glob(f"*_p4_c2_envelope_calibration_{world}"))
                 if (d / "manifest.json.sha256").exists()]
        if not found:
            raise SystemExit(f"{world}: no certified calibration run")
        for d in found:
            verify_manifest(d / "manifest.json")
        runs[world] = found
    inputs = [str((d / f).relative_to(ROOT)) for w in WORLDS for d in runs[w]
              for f in ("manifest.json", "per_replicate_targets.csv.gz")]
    with RunRecord("p4_c2_envelope_collect", inputs, SOURCES, dict(worlds={w: [d.name for d in runs[w]] for w in WORLDS}),
                   seconds=1800) as run:
        summaries, tables = [], []
        for world in WORLDS:
            per = pd.concat([pd.read_csv(d / "per_replicate_targets.csv.gz") for d in runs[world]], ignore_index=True)
            s, t = summarise(per, world)
            summaries.append(s); tables.append(t)
        write_json(run.dir / "envelope_calibration.json", summaries)
        save_csv(run.dir / "per_target_rates.csv", pd.concat(tables, ignore_index=True))
        run.finish(dict(worlds=list(WORLDS)))


if __name__ == "__main__":
    main()
