"""Mixscale series: synthetic calibration of the Class-W recurrence tests before any real response (consultation 101,
points 1, 2, 4, 6). No data of the series are read.

Guide means are drawn as they arise from cells: m_g = mu_g + N(0, Sigma / n_g), the construction-NT mean
c = N(0, Sigma / n_con), with the per-cell covariance Sigma isotropic (unit variance per programme, the z scale of
calibration NT) or a factor model (anisotropic). mu_g = b + a_g L v_s + r_g,s: the gene's response of length L along
its direction v_s in stratum s (v_s = v + spread x noise, renormalised), guide strengths a_g, an offset b between the
targeting cells' unperturbed state and NT (zero unless stated), and planted residuals r. Each panel has 60 genes with
2, 3, 4 or 6 strata (15 each), 50 programmes, guide counts 100-600 and NT pools 190-2,000 (the audit's ranges).
Every scenario: 200 panels; 1,000 null draws per gene; the rejection rate of the one-sided panel test at alpha = 0.05
per statistic (T1, T2a, T2b, T2c) under the pairing null (`p`), the sign-flip null (`p_flip`, T1 / T2b / T2c) and their
intersection-union (`p_iut`). Version 3 (after run 20261023T150555Z, which had neither the sign-flip null nor
whitening): every stratum also carries the OAS-shrunk covariance of its own simulated calibration-NT cells (as many
cells as its NT pool), and every pair is compared in coordinates whitened by the mean of its two covariances.

Null scenarios (a valid recurrence-of-residual test rejects at <= 0.05):
  N0   no guide differences;
  N1   recurrent strength (0.4 / 1.0 / 1.6, the same guide strongest in every stratum), unbiased NT, spread 0.5;
  N1s  the same with spread 0 (one true direction in every stratum);
  N2   N1s + a shared offset b = 0.3 w, w orthogonal to v, the same w in every stratum (consultation 101's case);
  N3   recurrent strength + non-recurrent residuals (each guide x stratum its own random vector, norm 0.4, orthogonal
       to v_s);
  N4   anisotropic noise, unequal counts, weak gene response (L = 0.25), recurrent strength, spread 0.5;
  N5   recurrent strength + a residual axis that recurs while its guide does not: in every stratum one guide drawn at
       random carries 0.4 y, y orthogonal to v and the same in all strata (the sign-flip null alone fails here);
  N6   N4 with recurrent cell counts (the same guide always the smallest: 100 / 300 / 550).
Power scenarios (planted recurrent residuals: the same vector for a guide in all its strata, orthogonal to v, added to
that guide's mean only; axes re-estimated from the planted data):
  P1   one guide in 25 % of genes, norm 0.3, with recurrent strength (0.4 / 1.0 / 1.6);
  P2   the same with equal strengths (a single deviating guide is collinear: T2c is expected to be blind);
  P3   every guide its own vector, all genes, norm 0.3, recurrent strength.

    python scripts/ms/recurrence_calibration.py [comma-separated scenarios]

Version 6 (consultation 102, points 5-6): scenarios N8 (equal means, recurrent counts tied to a fixed guide, anisotropic),
N9 (equal means, one guide per gene with a recurrent elongated covariance), N10 (recurrent strength, targeting cells
with an extra covariance axis the calibration NT lack, so whitening is mismatched); a knockdown triple per stratum
(-0.8 a_g + noise of SD 0.6 / sqrt(n_g / 100)) tested by `triple_test`; panels of 2, 3, 4, 6, 8 and 10 strata (10
genes each), each gene's strata placed on a 6-line x 5-pathway grid (every gene in one or two pathways) so that N3's
same-line, different-pathway pairs exist; sign-flip nulls for T2a and the knockdown triple. Version 5 added T2f (T2c on pairs whose within-gene axes are well determined) and P4 (P1 with counts 100 / 300 /
550 tied to strength); version 4 added T2d (the residual off span(q1, u), each stratum's own) and T2e (T2d on pairs where both strata are
"anchored": whitened gene response >= 3 x its noise length), the scenarios N6b (N6 with one shared direction) and N7 (N6
with a strong response, L = 0.6), and a scenario filter.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ms_recurrence as rec
from ogfg.run_record import RunRecord, save_csv, write_json

P, GENES, PANELS, DRAWS, ALPHA = 50, 60, 200, 1000, 0.05
STRATA_PER_GENE = [2] * 10 + [3] * 10 + [4] * 10 + [6] * 10 + [8] * 10 + [10] * 10
NAMES = np.array([f"p{i:02d}" for i in range(P)])
SCENARIOS = {
    "N0": dict(strength=(1, 1, 1), spread=0.5),
    "N1": dict(strength=(0.4, 1.0, 1.6), spread=0.5),
    "N1s": dict(strength=(0.4, 1.0, 1.6), spread=0.0),
    "N2": dict(strength=(0.4, 1.0, 1.6), spread=0.0, offset=0.3),
    "N3": dict(strength=(0.4, 1.0, 1.6), spread=0.5, nonrecurrent=0.4),
    "N4": dict(strength=(0.4, 1.0, 1.6), spread=0.5, anisotropic=True, length=0.25),
    "N5": dict(strength=(0.4, 1.0, 1.6), spread=0.5, shared_axis=0.4),
    "N6": dict(strength=(0.4, 1.0, 1.6), spread=0.5, anisotropic=True, length=0.25, fixed_counts=(100, 300, 550)),
    "N6b": dict(strength=(0.4, 1.0, 1.6), spread=0.0, anisotropic=True, length=0.25, fixed_counts=(100, 300, 550)),
    "N7": dict(strength=(0.4, 1.0, 1.6), spread=0.5, anisotropic=True, length=0.6, fixed_counts=(100, 300, 550)),
    "N8": dict(strength=(1, 1, 1), spread=0.5, anisotropic=True, length=0.6, fixed_counts=(100, 300, 550)),
    "N9": dict(strength=(1, 1, 1), spread=0.5, guide_covariance=4.0),
    "N10": dict(strength=(0.4, 1.0, 1.6), spread=0.5, targeting_axis=3.0),
    "P1": dict(strength=(0.4, 1.0, 1.6), spread=0.5, planted="one", share=0.25, norm=0.3),
    "P4": dict(strength=(0.4, 1.0, 1.6), spread=0.5, planted="one", share=0.25, norm=0.3, fixed_counts=(100, 300, 550)),
    "P2": dict(strength=(1, 1, 1), spread=0.5, planted="one", share=0.25, norm=0.3),
    "P3": dict(strength=(0.4, 1.0, 1.6), spread=0.5, planted="all", share=1.0, norm=0.3),
}
SOURCES = ["scripts/ms/recurrence_calibration.py", "src/ogfg/ms_recurrence.py", "src/ogfg/run_record.py",
           "src/ogfg/manifest.py"]


def unit_vector(rng, orth=None):
    v = rng.normal(size=P)
    for o in orth or []:
        v -= (v @ o) * o
    return v / np.linalg.norm(v)


def panel(rng, cfg):
    length = cfg.get("length", 0.6)
    if cfg.get("anisotropic"):
        loadings = rng.normal(size=(P, 5)) * np.array([3, 2, 1.5, 1, 1])
        sigma_root = np.hstack([loadings, np.eye(P)]) / np.sqrt(1 + (loadings ** 2).sum(axis=1).mean())
    else:
        sigma_root = np.eye(P)
    w = unit_vector(rng)
    y_axis = unit_vector(rng)
    results = []
    for gene, n_strata in enumerate(STRATA_PER_GENE):
        v = unit_vector(rng, [w])
        order = rng.permutation(3)
        a = np.asarray(cfg["strength"], dtype=float)[order]
        planted = np.zeros((3, P))
        if cfg.get("planted") and rng.random() < cfg["share"]:
            guides = [rng.integers(3)] if cfg["planted"] == "one" else range(3)
            for g in guides:
                planted[g] = unit_vector(rng, [v]) * cfg["norm"]
        units, progs, lines, kd = {}, {}, {}, {}
        special = rng.integers(3)
        elong = unit_vector(rng)
        pathways = rng.choice(5, size=2, replace=False)
        slots = [(l, pw) for l in range(6) for pw in pathways]
        layout = [slots[i] for i in rng.choice(len(slots), size=n_strata, replace=False)]
        for s in range(n_strata):
            vs = v + cfg["spread"] * rng.normal(size=P) / np.sqrt(P)
            vs /= np.linalg.norm(vs)
            counts = (np.asarray(cfg["fixed_counts"])[order] if cfg.get("fixed_counts")
                      else rng.integers(100, 601, size=3))
            n_con = int(rng.integers(190, 2001))
            mu = cfg.get("offset", 0.0) * w + a[:, None] * length * vs[None, :] + planted
            if cfg.get("nonrecurrent"):
                mu = mu + np.stack([unit_vector(rng, [vs]) * cfg["nonrecurrent"] for _ in range(3)])
            if cfg.get("shared_axis"):
                y = y_axis - (y_axis @ vs) * vs
                mu[rng.integers(3)] += cfg["shared_axis"] * y / np.linalg.norm(y)
            noise = rng.normal(size=(3, sigma_root.shape[1])) @ sigma_root.T / np.sqrt(counts)[:, None]
            if cfg.get("guide_covariance"):
                noise[special] += elong * rng.normal() * np.sqrt(cfg["guide_covariance"] / counts[special])
            if cfg.get("targeting_axis"):
                noise += np.outer(rng.normal(size=3) * np.sqrt(cfg["targeting_axis"] / counts), w)
            c = (rng.normal(size=sigma_root.shape[1]) @ sigma_root.T) / np.sqrt(n_con)
            cal = rng.normal(size=(n_con, sigma_root.shape[1])) @ sigma_root.T
            key = layout[s][0] * 5 + int(layout[s][1])
            units[key] = rec.unit_from_means(mu + noise, counts, c, rec.oas_covariance(cal), n_con)
            progs[key] = NAMES
            lines[key] = layout[s][0]
            kd[key] = -0.8 * a + rng.normal(size=3) * 0.6 / np.sqrt(counts / 100)
        res = rec.gene_test(units, progs, rng, draws=DRAWS)
        same_line = [(x, y) for x in sorted(units) for y in sorted(units) if x < y and lines[x] == lines[y]]
        res["N3"] = rec.gene_test(units, progs, rng, draws=DRAWS, pairs=same_line)["T1"] if same_line else \
            dict(obs=np.nan, null=np.array([]), pairs=0)
        res["KD"] = rec.triple_test(kd, rng, draws=DRAWS)
        results.append(res)
    return {stat: rec.panel_test(results, stat) for stat in (*rec.STATISTICS, "N3", "KD")}


def main():
    with RunRecord("ms_recurrence_calibration", [], SOURCES, dict(version=6, P=P, genes=GENES, panels=PANELS, draws=DRAWS,
                   alpha=ALPHA, scenarios=SCENARIOS, strata_per_gene=STRATA_PER_GENE), seconds=3 * 3600) as run:
        rows, per_panel = [], []
        only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(SCENARIOS)
        for k, (name, cfg) in enumerate(SCENARIOS.items()):
            if name not in only:
                continue
            for b in range(PANELS):
                rng = np.random.default_rng(np.random.SeedSequence([20260908, 9700, k, b]))
                res = panel(rng, cfg)
                for stat, r in res.items():
                    per_panel.append(dict(scenario=name, panel=b, statistic=stat, **r))
            frame = pd.DataFrame([r for r in per_panel if r["scenario"] == name])
            for stat, g in frame.groupby("statistic"):
                rows.append(dict(scenario=name, statistic=stat, panels=len(g),
                                 reject_pairing=float((g.p <= ALPHA).mean()),
                                 reject_flip=float((g.p_flip <= ALPHA).mean()) if g.p_flip.notna().any() else np.nan,
                                 reject_iut=float((g.p_iut <= ALPHA).mean()),
                                 mean_obs=float(g.obs.mean()), mean_null=float(g.null_mean.mean()),
                                 mean_genes=float(g.genes.mean())))
            print(pd.DataFrame(rows).query("scenario == @name").to_string(index=False), flush=True)
        save_csv(run.dir / "calibration.csv", pd.DataFrame(rows))
        save_csv(run.dir / "panels.csv.gz", pd.DataFrame(per_panel))
        run.finish()


if __name__ == "__main__":
    main()
