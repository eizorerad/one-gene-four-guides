#!/usr/bin/env python3
"""CTCF task, question E(b): does any guide's response look like reduced CTCF regulon activity?

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_eb.py     # inside a Slurm job (question_eb.sbatch)

Decision 300 Amendment 1 §4 and Amendment 2 §5: **E(b) is a pre-specified signed secondary**, named
"CTCF-regulon-like response". It is not E(a) and is never merged with it.

* Regulon: the CollecTRI-selected OmniPath snapshot already in the project (`20260930T181517Z_tf_hallmark_v1`), CTCF's
  signed targets, restricted to the tested universe.
* Statistic per guide: the ULM t of the guide's gene-level rank-sum z on the signed membership vector — notebook 10's
  descriptive ULM equation, applied here to each of the 64 guides instead of three contrasts.
* **The sign is fixed in advance: reduced CTCF activity means t < 0.** An increase cannot make a candidate.
* Family: BH over the 64 guides, one-sided. Beside it: the 64 same-size placebo groups, and a
  **composition-matched gene-set null** — random sets of the same size and sign balance drawn within expression
  deciles of the tested universe — which says what this statistic does on sets that are not CTCF's.
* Both readings: the depth-matched z and the depth-residualised z.

The unsigned ChIP-defined target set of the original plan is **not** computed here: Amendment 2 §5 dropped it as
evidence of CTCF loss (it asks a D-like question) and keeps it as descriptive annotation only.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import guide_context as gc
from ogfg.run_record import RunRecord, write_json

PANELS = "results/runs/20261029T190142Z_ct_panels"
TFRUN = "results/runs/20260930T181517Z_tf_hallmark_v1"
SEED = 20260908
Q = 0.05
MIN_TARGETS = 5
NULL_SETS = 2000
DECILES = 10


def ulm_t(y: np.ndarray, member_index: np.ndarray, weight: np.ndarray) -> float:
    """Notebook 10's ULM equation: slope of y on the signed membership vector, as a t statistic."""
    n = len(y)
    yc = y - y.mean()
    syy = float(yc @ yc)
    sx = float(weight.sum())
    sxx = float(weight @ weight - sx ** 2 / n)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    sxy = float(weight @ yc[member_index])
    rss = max(syy - sxy ** 2 / sxx, 0.0)
    if rss <= 0:
        return float("nan")
    return (sxy / sxx) / np.sqrt(rss / (n - 2) / sxx)


def main():
    bulk = json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
    inputs = [f"{PANELS}/readme.json", f"{PANELS}/all_cells_index.csv", f"{bulk}/all_matched.npz",
              f"{bulk}/all_residual.npz", f"{PANELS}/gene_covariates.csv.gz",
              f"{TFRUN}/collectri_signed_network.csv.gz", f"{TFRUN}/regulon_source.json"]
    sources = ["scripts/ctcf/question_eb.py", "src/ogfg/guide_context.py", "src/ogfg/run_record.py",
               "src/ogfg/manifest.py"]
    parameters = dict(q=Q, min_targets=MIN_TARGETS, null_sets=NULL_SETS, deciles=DECILES, seed=SEED,
                      panels_run=PANELS, regulon_run=TFRUN,
                      direction="fixed in advance: reduced CTCF activity means t < 0",
                      decision="docs/decisions/300-ctcf-plan.md")
    with RunRecord("ct_eb", inputs, sources, parameters, seconds=3600) as run:
        index = pd.read_csv(ROOT / PANELS / "all_cells_index.csv")
        with np.load(ROOT / bulk / "all_matched.npz", allow_pickle=True) as z:
            names = np.array(z["genes"])
            z_matched = z["z"]
        with np.load(ROOT / bulk / "all_residual.npz", allow_pickle=True) as z:
            z_residual = z["z"]
        cov = pd.read_csv(ROOT / PANELS / "gene_covariates.csv.gz")
        net = pd.read_csv(ROOT / TFRUN / "collectri_signed_network.csv.gz")
        ctcf = net.loc[net.source == "CTCF"].drop_duplicates("target")
        position = {n: i for i, n in enumerate(names)}
        present = ctcf.loc[ctcf.target.isin(position)]
        member_index = np.array([position[t] for t in present.target])
        weight = present.weight.to_numpy(float)
        print(f"CollecTRI CTCF regulon: {len(ctcf)} signed targets, {len(present)} in the tested universe "
              f"({int((weight > 0).sum())} activating, {int((weight < 0).sum())} repressing)", flush=True)
        if len(present) < MIN_TARGETS:
            raise SystemExit("too few measured targets for E(b)")

        # composition-matched random sets: same size and sign balance, drawn within expression deciles
        order = cov.set_index("gene").loc[names, "mean_cp10k_calibration"].to_numpy()
        decile = pd.qcut(pd.Series(order).rank(method="first"), DECILES, labels=False).to_numpy()
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 300, 12]))
        pools = {d: np.flatnonzero(decile == d) for d in range(DECILES)}
        member_deciles = decile[member_index]
        null_sets = []
        for _ in range(NULL_SETS):
            picked = [rng.choice(pools[d]) for d in member_deciles]
            null_sets.append(np.array(picked))

        rows = []
        for reading, matrix in (("depth-matched", z_matched), ("depth-residualised", z_residual)):
            for i, r in index.iterrows():
                y = matrix[i].astype(np.float64)
                t = ulm_t(y, member_index, weight)
                null_t = np.array([ulm_t(y, s, weight) for s in null_sets])
                rows.append(dict(reading=reading, target=r.target, guide=r.guide, kind=r.kind,
                                 ulm_t=t, matched_null_mean=float(np.nanmean(null_t)),
                                 matched_null_sd=float(np.nanstd(null_t, ddof=1)),
                                 p_matched_one_sided_down=float((1 + np.sum(null_t <= t)) / (1 + len(null_t)))))
        table = pd.DataFrame(rows)

        summary = []
        for reading, sub in table.groupby("reading"):
            guides = sub.loc[sub.kind == "guide"].copy()
            placebo = sub.loc[sub.kind == "placebo"].copy()
            guides["q_bh"] = gc.benjamini_hochberg(guides.p_matched_one_sided_down.to_numpy())
            placebo["q_bh"] = gc.benjamini_hochberg(placebo.p_matched_one_sided_down.to_numpy())
            candidates = guides.loc[(guides.q_bh < Q) & (guides.ulm_t < 0)]
            summary.append(dict(reading=reading, guides_candidate=len(candidates),
                                placebo_candidate=int(((placebo.q_bh < Q) & (placebo.ulm_t < 0)).sum()),
                                t_min=float(guides.ulm_t.min()), t_max=float(guides.ulm_t.max()),
                                t_median=float(guides.ulm_t.median()),
                                smallest_q=float(guides.q_bh.min()),
                                most_negative=f"{guides.loc[guides.ulm_t.idxmin(), 'target']} "
                                              f"{guides.loc[guides.ulm_t.idxmin(), 'guide']}"))
            table.loc[guides.index, "q_bh"] = guides.q_bh
            table.loc[placebo.index, "q_bh"] = placebo.q_bh
        summary = pd.DataFrame(summary)
        print(summary.to_string(index=False), flush=True)

        table.to_csv(run.dir / "eb_regulon.csv", index=False)
        summary.to_csv(run.dir / "eb_summary.csv", index=False)
        write_json(run.dir / "eb_result.json", dict(
            endpoint="E(b), CTCF-regulon-like response; the sign t < 0 was fixed before the reading",
            regulon_targets_total=int(len(ctcf)), regulon_targets_measured=int(len(present)),
            activating=int((weight > 0).sum()), repressing=int((weight < 0).sum()),
            null="composition-matched random sets of the same size and sign balance, drawn within expression deciles",
            readings={r.reading: dict(candidates=int(r.guides_candidate), placebo=int(r.placebo_candidate),
                                      t_range=[r.t_min, r.t_max], t_median=r.t_median, smallest_q=r.smallest_q,
                                      most_negative_guide=r.most_negative) for r in summary.itertuples()},
            caveat="the regulon is derived from the same RNA as the response; coherence is not independent "
                   "validation and is not local binding evidence (notebook 10's wording)"))
        run.finish(dict(candidates=int(summary.guides_candidate.sum())))


if __name__ == "__main__":
    main()
