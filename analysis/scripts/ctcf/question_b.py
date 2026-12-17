#!/usr/bin/env python3
"""CTCF task, question B: is CTCF occupancy associated with how deeply a guide knocks its target down?

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        micromamba run -n ogfg python scripts/ctcf/question_b.py       # inside a Slurm job (question_b.sbatch)

Decision 300 as amended by consultations 301 and 303. Two endpoints, Holm over the pair:

* **B1-signal** — consensus CTCF log2 fold change over the 23-nt footprint against the guide's knockdown, **within
  genes**, two-sided, with notebook 01.6's machinery: mean over genes of the within-gene Spearman, referenced to
  knockdown labels permuted within genes (200,000 draws). Analysis set A = the 9 genes whose Cochran Q is significant
  at 0.05/16 in 01.6; sensitivities: detection >= 10 % (13 genes) and all 16.
* **B2** — promoter CTCF (consensus log2 FC in TSS +-1 kb) against the gene's mean knockdown over the 16 targets,
  **conditional on the target's expression in calibration controls**, by partial Spearman with a Freedman-Lane
  permutation null (100,000 draws); the marginal Spearman is a declared sensitivity, not the primary.

**B1-motif is not computed**: the footprint-motif overlap is zero in all 16 genes before and after any FDR filter, and
both distance fallbacks are reversed position rankings (consultation 303). It is reported as untestable, with the
reason, and never as a negative.

Printed before the join, as the amendment requires: informative genes, ties, the tie-aware extremal mass beside the
Monte-Carlo floor, each feature's within-gene correlation with the offset, DNase and H3K4me3, the per-gene feature
ranges, and the agreement of the five CTCF experiments. Power is simulated for planted within-gene correlations before
the real statistics are read.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ogfg import ctcf_relations as cr
from ogfg import guide_context as gc
from ogfg.run_record import RunRecord, write_json

NB016 = "results/runs/20260929T215332Z_notebook01_6"
PANELS = "results/runs/20261029T190142Z_ct_panels"
SEED = 20260908
DEGENERATE = 1e-9        # a rank residual whose range is at most this is zero; what remains is arithmetic error
DRAWS_B1, DRAWS_B2 = 200_000, 100_000
POWER_R, POWER_SIMS = (0.3, 0.5, 0.7), 2_000
POWER_ALPHA = (0.05, 0.025)   # nominal, and the first Holm threshold of the two-endpoint family
EXPERIMENTS = ["AKO", "BPJ", "EGM", "DWE", "DMA"]


def latest_features() -> str:
    candidates = sorted(p for p in (ROOT / "results/runs").glob("*_ct_features")
                        if (p / "consensus_ctcf_regions_ge2.csv.gz").exists()
                        and (p / "manifest.json").exists())
    return str(candidates[-1].relative_to(ROOT))


FEATURES = latest_features()


def per_gene(table: pd.DataFrame, column: str, genes: list[str]) -> list[np.ndarray]:
    return [table.loc[table.gene == g].sort_values("guide")[column].to_numpy(dtype=float) for g in genes]


def main():
    inputs = [f"{FEATURES}/guide_ctcf_features.csv", f"{FEATURES}/gene_ctcf_features.csv",
              f"{NB016}/guide_features.csv", f"{NB016}/heterogeneity.csv", f"{PANELS}/gene_covariates.csv.gz",
              f"{PANELS}/readme.json", f"{PANELS}/all_cells_index.csv",
              json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"] + "/all_matched.npz"]
    sources = ["scripts/ctcf/question_b.py", "src/ogfg/ctcf_relations.py", "src/ogfg/guide_context.py",
               "src/ogfg/run_record.py", "src/ogfg/manifest.py"]
    parameters = dict(features_run=FEATURES, draws_b1=DRAWS_B1, draws_b2=DRAWS_B2, power_r=list(POWER_R),
                      power_sims=POWER_SIMS, seed=SEED, decision="docs/decisions/300-ctcf-plan.md")
    with RunRecord("ct_b", inputs, sources, parameters, seconds=3600) as run:
        g = pd.read_csv(ROOT / FEATURES / "guide_ctcf_features.csv")
        gene_f = pd.read_csv(ROOT / FEATURES / "gene_ctcf_features.csv")
        nb6 = pd.read_csv(ROOT / NB016 / "guide_features.csv").loc[:, lambda d: ~d.columns.duplicated()]
        het = pd.read_csv(ROOT / NB016 / "heterogeneity.csv")
        cov = pd.read_csv(ROOT / PANELS / "gene_covariates.csv.gz")
        extra = [c for c in ["offset", "dnase", "h3k4me3", "se_guide", "detected_ctrl"] if c not in g.columns]
        g = g.merge(nb6[["guide_id", *extra]], on="guide_id")      # `offset` and `kd` already travel with the features
        assert len(g) == 64 and g.kd.notna().all()

        set_a = sorted(het.loc[het.heterogeneous, "gene"])
        set_detect = sorted(g.loc[g.detected_ctrl >= 0.10, "gene"].unique())
        all16 = sorted(g.gene.unique())
        sets = {"A: Q significant": set_a, "detection >= 10%": set_detect, "all 16": all16}
        feature = "ctcf_log2fc_consensus_fp"

        # ---------------------------------------------------------------- diagnostics, before the join
        diag_rows, collinear_rows = [], []
        for label, genes in sets.items():
            sub = g.loc[g.gene.isin(genes)]
            d = cr.within_gene_diagnostics(sub[feature].to_numpy(), sub.gene.to_numpy())
            mass = cr.attainable_p_exact(sub[feature].to_numpy(), sub.gene.to_numpy(), n_draws=DRAWS_B1)
            diag_rows.append(dict(set=label, genes=len(genes), informative=d["informative_genes"],
                                  constant=d["constant_genes"], with_ties=d["genes_with_ties"],
                                  extremal_mass=mass["extremal_mass"], monte_carlo_floor=mass["monte_carlo_floor"],
                                  reportable_floor=mass["reportable_floor"], max_mean_rho=mass["max_mean_rho"]))
        for other in ["offset", "dnase", "h3k4me3"]:
            for gene, x in g.groupby("gene"):
                if x[feature].nunique() > 1 and x[other].nunique() > 1:
                    collinear_rows.append(dict(gene=gene, against=other,
                                               rho=float(stats.spearmanr(x[feature], x[other]).statistic)))
        diagnostics = pd.DataFrame(diag_rows)
        collinearity = pd.DataFrame(collinear_rows)
        summary_collinear = collinearity.groupby("against").rho.agg(
            mean="mean", n_at_0p775=lambda s: int((s.abs() >= 0.775).sum()),
            n_rounding_to_0p775=lambda s: int((s.abs() >= 0.7745).sum()), n=len)
        ranges = g.groupby("gene")[feature].agg(["min", "max"]).assign(span=lambda d: d["max"] - d["min"])
        agreement = []
        for a in range(len(EXPERIMENTS)):
            for b in range(a + 1, len(EXPERIMENTS)):
                xa, xb = g[f"ctcf_fc_{EXPERIMENTS[a]}_fp"], g[f"ctcf_fc_{EXPERIMENTS[b]}_fp"]
                ok = xa.notna() & xb.notna()
                agreement.append(dict(pair=f"{EXPERIMENTS[a]}-{EXPERIMENTS[b]}", n=int(ok.sum()),
                                      spearman=float(stats.spearmanr(xa[ok], xb[ok]).statistic)))
        for a in range(len(EXPERIMENTS)):
            for b in range(a + 1, len(EXPERIMENTS)):
                for label, genes in (("all 16", all16), ("A: Q significant", set_a)):
                    rhos = []
                    for gene in genes:
                        x = g.loc[g.gene == gene].sort_values("guide")
                        u, v = x[f"ctcf_fc_{EXPERIMENTS[a]}_fp"], x[f"ctcf_fc_{EXPERIMENTS[b]}_fp"]
                        if u.nunique() > 1 and v.nunique() > 1:
                            rhos.append(float(stats.spearmanr(u, v).statistic))
                    agreement.append(dict(pair=f"{EXPERIMENTS[a]}-{EXPERIMENTS[b]}", n=len(rhos), set=label,
                                          within_gene_mean_spearman=float(np.mean(rhos)) if rhos else np.nan))
        agreement = pd.DataFrame(agreement)
        within = agreement.loc[agreement.within_gene_mean_spearman.notna()]
        # how many experiments contribute a positive window mean to each guide's consensus (zeros are excluded)
        positives = (g[[f"ctcf_fc_{e}_fp" for e in EXPERIMENTS]] > 0).sum(axis=1).value_counts().sort_index()
        print(diagnostics.to_string(index=False), flush=True)
        print(summary_collinear.to_string(), flush=True)
        print(f"cross-experiment footprint agreement over 64 guides: "
              f"{agreement.spearman.min():.2f} to {agreement.spearman.max():.2f}", flush=True)
        for label in ("all 16", "A: Q significant"):
            w = within.loc[within.set == label]
            print(f"  WITHIN-GENE rank agreement ({label}, the rankings B1 uses): "
                  f"{w.within_gene_mean_spearman.min():+.3f} to {w.within_gene_mean_spearman.max():+.3f} "
                  f"over informative genes {int(w.n.min())}-{int(w.n.max())}", flush=True)
        print(f"  experiments with a positive footprint mean per guide: {positives.to_dict()}", flush=True)

        # ---------------------------------------------------------------- power, before the real statistics
        power_rows = []
        for label, genes in sets.items():
            features = per_gene(g, feature, genes)
            table, usable = gc.within_gene_rho_table(features, per_gene(g, "kd", genes))
            null = gc.null_distribution(table, usable, DRAWS_B1, np.random.SeedSequence([SEED, 300, 1]))
            scale = float(np.median([np.std(v, ddof=1) for v in per_gene(g, "kd", genes)]))
            for r in POWER_R:
                out = gc.power_simulation(features, per_gene(g, "se_guide", genes), scale, r, POWER_ALPHA, POWER_SIMS,
                                          null, np.random.SeedSequence([SEED, 300, 2, int(r * 100)]))
                power_rows.append(dict(set=label, planted_rho=r, power_at_0p05=out["power_0.05"],
                                       power_at_family_0p025=out["power_0.025"]))
        power = pd.DataFrame(power_rows)
        print(power.to_string(index=False), flush=True)

        # ---------------------------------------------------------------- the depth variant of the outcome
        # Amendment 1 §2: B's depth variant is the knockdown recomputed against depth-matched calibration controls.
        # The panels run holds exactly that: each guide's own cells against its depth-matched reference, all genes.
        bulk = ROOT / json.loads((ROOT / PANELS / "readme.json").read_text())["bulk_directory"]
        allc = pd.read_csv(ROOT / PANELS / "all_cells_index.csv")
        with np.load(bulk / "all_matched.npz", allow_pickle=True) as z:
            gene_names = list(z["genes"])
            log2fc = z["log2fc"]
        position = {name: i for i, name in enumerate(gene_names)}
        own = allc.loc[allc.kind == "guide"].reset_index()
        kd_depth = {(r.target, r.guide): float(log2fc[r["index"], position[r.target]]) for _, r in own.iterrows()}
        g["kd_depth_matched"] = [kd_depth[(r.gene, r.guide)] for r in g.itertuples()]
        agree = stats.spearmanr(g.kd, g.kd_depth_matched)
        print(f"depth-matched knockdown vs the 01.6 knockdown over 64 guides: Spearman {agree.statistic:.3f}; "
              f"largest absolute difference {np.abs(g.kd - g.kd_depth_matched).max():.3f} log2", flush=True)

        # ---------------------------------------------------------------- B1-signal, both outcomes
        b1_rows = []
        for outcome in ("kd", "kd_depth_matched"):
            for label, genes in sets.items():
                features = per_gene(g, feature, genes)
                table, usable = gc.within_gene_rho_table(features, per_gene(g, outcome, genes))
                out = gc.within_gene_permutation_test(table, usable, DRAWS_B1, np.random.SeedSequence([SEED, 300, 3]))
                b1_rows.append(dict(outcome=outcome, set=label, **out,
                                    min_attainable_p=gc.minimum_attainable_p(table, usable)))
        b1 = pd.DataFrame(b1_rows)
        print(b1.to_string(index=False), flush=True)

        # ---------------------------------------------------------------- B2
        gene_level = (g.groupby("gene").kd.mean().to_frame("mean_kd")
                      .join(gene_f.set_index("gene")["ctcf_tss_log2fc_consensus_1k"].rename("promoter_ctcf"))
                      .join(cov.set_index("gene")["mean_cp10k_calibration"].rename("expression")))
        gene_level["log_expression"] = np.log2(gene_level.expression)
        assert gene_level.notna().all().all() and len(gene_level) == 16
        b2_primary = cr.freedman_lane_p(gene_level.promoter_ctcf.to_numpy(), gene_level.mean_kd.to_numpy(),
                                        gene_level.log_expression.to_numpy(), DRAWS_B2,
                                        np.random.SeedSequence([SEED, 300, 4]))
        gene_level["mean_kd_depth_matched"] = g.groupby("gene").kd_depth_matched.mean()
        b2_depth = cr.freedman_lane_p(gene_level.promoter_ctcf.to_numpy(), gene_level.mean_kd_depth_matched.to_numpy(),
                                      gene_level.log_expression.to_numpy(), DRAWS_B2,
                                      np.random.SeedSequence([SEED, 300, 5]))
        marginal = stats.spearmanr(gene_level.promoter_ctcf, gene_level.mean_kd)
        # Interval for the primary estimates by resampling the 16 genes (the panel is the unit; cells are not).
        rng_boot = np.random.default_rng(np.random.SeedSequence([SEED, 300, 6]))
        boot_b1, boot_b2 = [], []
        for _ in range(2000):
            draw = rng_boot.choice(set_a, len(set_a), replace=True)
            tab, us = gc.within_gene_rho_table(per_gene(g, feature, list(draw)), per_gene(g, "kd", list(draw)))
            boot_b1.append(tab[us][:, 0].mean() if us.any() else np.nan)
            idx = rng_boot.choice(gene_level.index.to_numpy(), len(gene_level), replace=True)
            sub = gene_level.loc[idx]
            boot_b2.append(cr.partial_spearman(sub.promoter_ctcf.to_numpy(), sub.mean_kd.to_numpy(),
                                               sub.log_expression.to_numpy()))
        ci_b1 = [float(np.nanquantile(boot_b1, q)) for q in (0.025, 0.975)]
        ci_b2 = [float(np.nanquantile(boot_b2, q)) for q in (0.025, 0.975)]
        print(f"gene-bootstrap 95% interval: B1 set A {ci_b1[0]:+.3f} to {ci_b1[1]:+.3f}; "
              f"B2 {ci_b2[0]:+.3f} to {ci_b2[1]:+.3f}", flush=True)
        loo = cr.leave_one_out(gene_level.promoter_ctcf.to_numpy(), gene_level.mean_kd.to_numpy(),
                               gene_level.log_expression.to_numpy())

        # ------------------- B1-signal adjusted for position (Amendment 2 §2): a separately calibrated sensitivity
        # Stated positional model: within each gene, both the feature and the outcome are replaced by their residuals
        # on the signed offset (rank scale, one slope per gene, 4 points). The reference permutes the *adjusted*
        # outcome within genes, so the adjustment is inside the null, never applied before a raw-label shuffle.
        # Calibration: the same statistic on position-only worlds, where the outcome is a function of offset plus noise
        # and the feature has no effect -- the rejection rate there is the size of this sensitivity.
        # Consultation 306 found this adjustment defective as first written: it kept any residual whose range was
        # strictly positive, so a residual that is mathematically zero -- a feature perfectly collinear with offset
        # on the rank scale -- survived as floating-point noise of order 1e-16 and was ranked like real data. In set A
        # that affected four of nine genes (GNG5, PDHA1, TMED4 in the feature; COTL1 in the outcome). A residual is
        # now degenerate unless its range exceeds DEGENERATE (the rank scale here spans 3, so this is 1e-9 of it).
        def residual_on_offset(values, offsets):
            r_v, r_o = stats.rankdata(values), stats.rankdata(offsets)
            if np.ptp(r_o) == 0 or np.ptp(r_v) == 0:
                return None
            design = np.c_[np.ones(len(r_o)), r_o]
            residual = r_v - design @ np.linalg.lstsq(design, r_v, rcond=None)[0]
            return None if np.ptp(residual) <= DEGENERATE else residual

        adj_rows = []
        for label, genes in sets.items():
            fa, ya, degenerate = [], [], []
            for gene in genes:
                x = g.loc[g.gene == gene].sort_values("guide")
                rf = residual_on_offset(x[feature].to_numpy(), x.offset.to_numpy())
                ro = residual_on_offset(x.kd.to_numpy(), x.offset.to_numpy())
                if rf is None or ro is None:
                    degenerate.append(gene)                    # collinear with offset: nothing is left to rank
                    continue
                fa.append(rf)
                ya.append(ro)
            # A sensitivity must be computed on the set its primary used. When any gene is degenerate the adjusted
            # statistic is a different gene set, so it is recorded and **not** read as a sensitivity of the primary;
            # the rule is about comparability, not about the size of the remainder (consultation 306).
            if degenerate:
                print(f"  {label}: {len(degenerate)} of {len(genes)} genes leave no residual to rank "
                      f"({', '.join(degenerate)}); the adjusted value below is on {len(fa)} genes and is therefore "
                      f"not a sensitivity of the primary", flush=True)
            if not fa:
                continue
            table, usable = gc.within_gene_rho_table(fa, ya)
            out = gc.within_gene_permutation_test(table, usable, DRAWS_B1, np.random.SeedSequence([SEED, 300, 8]))
            # size on position-only worlds: outcome = offset effect + noise, feature unrelated to the outcome
            rng_cal = np.random.default_rng(np.random.SeedSequence([SEED, 300, 9]))
            rejects = 0
            for _ in range(400):
                fb, yb = [], []
                for gene in genes:
                    x = g.loc[g.gene == gene].sort_values("guide")
                    y_sim = stats.rankdata(x.offset.to_numpy()) + rng_cal.normal(0, 1.0, len(x))
                    rf = residual_on_offset(x[feature].to_numpy(), x.offset.to_numpy())
                    ro = residual_on_offset(y_sim, x.offset.to_numpy())
                    if rf is not None and ro is not None:
                        fb.append(rf)
                        yb.append(ro)
                tb, ub = gc.within_gene_rho_table(fb, yb)
                ob = gc.within_gene_permutation_test(tb, ub, 2_000, rng_cal.integers(1 << 30))
                rejects += ob["p"] < 0.05
            adj_rows.append(dict(set=label, genes_used=len(fa), genes_degenerate=len(degenerate),
                                 degenerate=";".join(degenerate), comparable_to_primary=not degenerate, **out,
                                 size_on_position_only_worlds=rejects / 400))
        offset_adjusted = pd.DataFrame(adj_rows)
        print("B1-signal adjusted for position within genes (separately calibrated sensitivity):", flush=True)
        print(offset_adjusted[["set", "genes_used", "genes_degenerate", "comparable_to_primary", "mean_rho", "p",
                               "size_on_position_only_worlds"]].to_string(index=False), flush=True)

        # ------------------------------------------- per-experiment B1, POST HOC (consultation 304, after the result)
        # Legitimate as robustness, not as a pre-specified analysis: it was proposed after these outcomes were seen.
        per_exp_rows = []
        for e in EXPERIMENTS:
            col = f"ctcf_fc_{e}_fp"
            feats = per_gene(g, col, set_a)
            table, usable = gc.within_gene_rho_table(feats, per_gene(g, "kd", set_a))
            out = gc.within_gene_permutation_test(table, usable, 20_000, np.random.SeedSequence([SEED, 300, 7]))
            per_exp_rows.append(dict(experiment=e, set="A: Q significant", **out))
        per_experiment = pd.DataFrame(per_exp_rows)
        per_experiment["q_bh_over_five"] = gc.benjamini_hochberg(per_experiment.p.to_numpy())
        print("post hoc, per experiment (set A):", flush=True)
        print(per_experiment[["experiment", "genes", "mean_rho", "p", "q_bh_over_five"]].to_string(index=False), flush=True)

        # ---------------------------------------------------------------- family
        b1_primary = b1.loc[(b1.outcome == "kd") & (b1.set == "A: Q significant")].iloc[0]
        primary = {"B1-signal (set A)": float(b1_primary.p),
                   "B2 (partial, 16 genes)": float(b2_primary["p"])}
        adjusted = gc.holm(np.array(list(primary.values())))
        family = pd.DataFrame({"endpoint": list(primary), "p": list(primary.values()), "p_holm": adjusted})
        print(family.to_string(index=False), flush=True)

        diagnostics.to_csv(run.dir / "b_diagnostics.csv", index=False)
        collinearity.to_csv(run.dir / "b_collinearity.csv", index=False)
        ranges.to_csv(run.dir / "b_feature_ranges.csv")
        g[["gene", "guide", "guide_id", "kd", "kd_depth_matched", feature]].to_csv(run.dir / "b_guide_level.csv", index=False)
        agreement.to_csv(run.dir / "b_experiment_agreement.csv", index=False)
        per_experiment.to_csv(run.dir / "b1_per_experiment_post_hoc.csv", index=False)
        offset_adjusted.to_csv(run.dir / "b1_offset_adjusted.csv", index=False)
        power.to_csv(run.dir / "b_power.csv", index=False)
        b1.to_csv(run.dir / "b1_signal.csv", index=False)
        gene_level.assign(leave_one_out_partial_rho=loo).to_csv(run.dir / "b2_gene_level.csv")
        family.to_csv(run.dir / "b_family.csv", index=False)
        write_json(run.dir / "b_result.json", dict(
            b1_motif="not computed: footprint-motif overlap is zero in all 16 genes before and after any FDR filter, "
                     "and the distance fallbacks are reversed position rankings (consultation 303). Untestable, "
                     "recorded with the reason, not a negative.",
            b1_signal={f'{r["outcome"]} | {r["set"]}': {k: r[k] for k in
                       ("mean_rho", "p", "genes", "same_sign", "min_attainable_p")} for r in b1_rows},
            b1_bootstrap_ci_set_a=ci_b1,
            within_gene_experiment_agreement={
                label: dict(low=float(within.loc[within.set == label, "within_gene_mean_spearman"].min()),
                            high=float(within.loc[within.set == label, "within_gene_mean_spearman"].max()),
                            informative_genes_min=int(within.loc[within.set == label, "n"].min()),
                            informative_genes_max=int(within.loc[within.set == label, "n"].max()))
                for label in ("all 16", "A: Q significant")},
            consensus_positive_experiment_counts={int(k): int(v) for k, v in positives.items()},
            depth_variant=dict(spearman_with_01_6_kd=float(agree.statistic),
                               largest_abs_difference_log2=float(np.abs(g.kd - g.kd_depth_matched).max())),
            b2=dict(partial_spearman=b2_primary["statistic"], p=b2_primary["p"], draws=DRAWS_B2,
                    p_reranked_variant=b2_primary["p_reranked_variant"],
                    depth_matched_partial_spearman=b2_depth["statistic"], depth_matched_p=b2_depth["p"],
                    bootstrap_ci=ci_b2,
                    p_floor=b2_primary["p_floor"], marginal_spearman=float(marginal.statistic),
                    marginal_p=float(marginal.pvalue),
                    leave_one_out_min=float(np.min(loo)), leave_one_out_max=float(np.max(loo))),
            family={r.endpoint: dict(p=r.p, p_holm=r.p_holm) for r in family.itertuples()},
            cross_experiment_agreement=dict(min=float(agreement.spearman.min()), max=float(agreement.spearman.max())),
            b1_offset_adjusted={r.set: dict(mean_rho=r.mean_rho, p=r.p, genes_used=int(r.genes_used),
                                            genes_degenerate=int(r.genes_degenerate),
                                            comparable_to_primary=bool(r.comparable_to_primary),
                                size_on_position_only_worlds=r.size_on_position_only_worlds)
                                for r in offset_adjusted.itertuples()},
            b1_per_experiment_post_hoc={r.experiment: dict(mean_rho=r.mean_rho, p=r.p, q=r.q_bh_over_five,
                                                           genes=int(r.genes)) for r in per_experiment.itertuples()}))
        run.finish(dict(features_run=FEATURES))


if __name__ == "__main__":
    main()
