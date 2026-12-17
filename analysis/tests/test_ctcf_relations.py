"""Checks for src/ogfg/ctcf_relations.py (CTCF task, question B as amended by consultation 301)."""
import numpy as np
import pytest
from scipy import stats

from ogfg import ctcf_relations as cr


def test_within_gene_diagnostics_counts_constant_and_tied_genes():
    gene_ids = np.repeat(["A", "B", "C"], 4)
    feature = np.array([1.0, 2, 3, 4,      # informative, no ties
                        5.0, 5, 5, 5,      # constant: cannot carry a within-gene test
                        1.0, 1, 2, 3])     # informative with a tie
    d = cr.within_gene_diagnostics(feature, gene_ids)
    assert d["genes"] == 3 and d["informative_genes"] == 2 and d["constant_genes"] == 1
    assert d["genes_with_ties"] == 1 and d["informative_gene_ids"] == ["A", "C"]


def test_attainable_p_shrinks_with_informative_genes():
    assert cr.attainable_p(0) == 1.0
    assert cr.attainable_p(1) == pytest.approx(2 / 24)
    assert cr.attainable_p(3) == pytest.approx(2 / 24 ** 3)
    assert cr.attainable_p(1, two_sided=False) == pytest.approx(1 / 24)


def test_partial_spearman_matches_scipy_on_residual_free_case():
    rng = np.random.default_rng(0)
    z = rng.normal(size=60)
    x, y = rng.normal(size=60), rng.normal(size=60)          # z unrelated to either
    direct = stats.spearmanr(x, y).statistic
    assert cr.partial_spearman(x, y, z) == pytest.approx(direct, abs=0.06)


def test_partial_spearman_removes_a_pure_confounder():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    x = z + 0.1 * rng.normal(size=200)                       # both driven by z only
    y = z + 0.1 * rng.normal(size=200)
    assert stats.spearmanr(x, y).statistic > 0.9             # marginally they look strongly related
    assert abs(cr.partial_spearman(x, y, z)) < 0.2           # conditionally they are not


def test_partial_spearman_keeps_a_conditional_association():
    rng = np.random.default_rng(2)
    z = rng.normal(size=200)
    x = z + rng.normal(size=200)
    y = z + 0.8 * x + 0.3 * rng.normal(size=200)             # y depends on x beyond z
    assert cr.partial_spearman(x, y, z) > 0.5


def test_freedman_lane_p_is_small_for_a_real_conditional_effect():
    rng = np.random.default_rng(3)
    z = rng.normal(size=40)
    x = z + rng.normal(size=40)
    y = z + 1.2 * x + 0.5 * rng.normal(size=40)
    out = cr.freedman_lane_p(x, y, z, n_draws=499, seed=11)
    assert out["statistic"] > 0.5 and out["p"] <= 0.01
    assert out["p_floor"] == pytest.approx(1 / 500)


def test_freedman_lane_p_is_calibrated_under_a_confounder_only_world():
    """With y driven by z alone, the conditional null holds: p should be roughly uniform, not systematically small."""
    small = 0
    trials = 60
    for s in range(trials):
        rng = np.random.default_rng(100 + s)
        z = rng.normal(size=16)                               # the real B2 sample size
        x = z + rng.normal(size=16)
        y = 2.0 * z + rng.normal(size=16)                     # no effect of x given z
        if cr.freedman_lane_p(x, y, z, n_draws=199, seed=s)["p"] < 0.05:
            small += 1
    assert small <= 7                                         # ~3 expected at 5 %; a gross miscalibration would exceed


def test_leave_one_out_has_one_value_per_observation():
    rng = np.random.default_rng(5)
    z = rng.normal(size=16)
    x = z + rng.normal(size=16)
    y = z + x + rng.normal(size=16)
    out = cr.leave_one_out(x, y, z)
    assert len(out) == 16 and np.isfinite(out).all()


def test_attainable_p_exact_matches_the_tie_free_formula_without_ties():
    feature = np.array([1.0, 2, 3, 4, 10.0, 20, 30, 40])
    genes = np.repeat(["A", "B"], 4)
    out = cr.attainable_p_exact(feature, genes)
    assert out["informative_genes"] == 2
    assert out["extremal_mass"] == pytest.approx(cr.attainable_p(2))      # 2 * (1/24)^2
    assert out["max_mean_rho"] == pytest.approx(1.0)


def test_attainable_p_exact_is_larger_when_the_feature_has_ties():
    feature = np.array([1.0, 1.0, 2.0, 3.0])          # a tied pair: |rho| = 1 is unreachable
    genes = np.repeat(["A"], 4)
    out = cr.attainable_p_exact(feature, genes, n_draws=200_000)
    assert out["max_mean_rho"] < 1.0
    assert out["extremal_mass"] > cr.attainable_p(1)   # more orders share the maximum
    assert out["monte_carlo_floor"] == pytest.approx(1 / 200_001)
    assert out["reportable_floor"] >= out["monte_carlo_floor"]


def test_attainable_p_exact_ignores_constant_genes():
    feature = np.array([1.0, 2, 3, 4, 7.0, 7, 7, 7])
    genes = np.repeat(["A", "B"], 4)
    assert cr.attainable_p_exact(feature, genes)["informative_genes"] == 1


def test_freedman_lane_reports_both_scales_and_they_agree_closely():
    rng = np.random.default_rng(21)
    z = rng.normal(size=16)
    x = z + rng.normal(size=16)
    y = 2.0 * z + rng.normal(size=16)
    out = cr.freedman_lane_p(x, y, z, n_draws=999, seed=4)
    assert "p_reranked_variant" in out
    assert abs(out["p"] - out["p_reranked_variant"]) < 0.05      # the variant differs only in the rebuilt scale
    assert out["p"] > 0.05                                        # no effect of x given z in this world
