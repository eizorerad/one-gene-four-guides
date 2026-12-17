"""Checks for src/ogfg/ctcf_panels.py (CTCF task, decision 300): dense rank-sum with ties, depth residual, sensitivity."""
import numpy as np
import pytest
from scipy import sparse, stats

from ogfg import ctcf_panels as cp
from ogfg import depth_adjust
from ogfg import guide_response as gr


def sparse_values(n_cells=1500, n_genes=25, seed=3):
    rng = np.random.default_rng(seed)
    detection = rng.uniform(0.05, 0.9, n_genes)
    dense = rng.gamma(1.0, 3.0, size=(n_cells, n_genes)) * (rng.random((n_cells, n_genes)) < detection)
    dense[:, 0] = 0.0
    dense[:150, 1] *= 0.2
    return dense.astype(np.float32)


def test_tie_term_counts_runs_per_column():
    block = np.array([[1, 5], [1, 5], [2, 5], [3, 6]], dtype=float)
    assert cp.tie_term(block).tolist() == [6.0, 24.0]      # column 0: one pair (2^3-2); column 1: a triple (3^3-3)
    assert cp.tie_term(np.zeros((0, 3))).tolist() == [0.0, 0.0, 0.0]


def test_dense_rank_sum_matches_guide_response_when_only_zeros_tie():
    dense = sparse_values()
    values = sparse.csr_matrix(dense)
    group, ref_rows, genes = np.arange(150), np.arange(300, 1500), np.arange(dense.shape[1])
    expected = gr.rank_sum(values, group, gr.SortedReference(values, ref_rows, genes))
    got = cp.rank_sum_dense(dense[group], dense[ref_rows])
    np.testing.assert_allclose(got["z"], expected["z"], atol=1e-9)
    np.testing.assert_allclose(got["log10p"], expected["log10p"], atol=1e-9)
    np.testing.assert_allclose(got["log10q"], expected["log10q"], atol=1e-9)


def test_dense_rank_sum_matches_scipy_with_general_ties():
    rng = np.random.default_rng(7)
    group = rng.integers(-3, 4, size=(80, 6)).astype(float)
    reference = rng.integers(-3, 4, size=(300, 6)).astype(float)
    group[:, 2] += 1.5
    got = cp.rank_sum_dense(group, reference)
    for j in range(6):
        p = stats.mannwhitneyu(group[:, j], reference[:, j], alternative="two-sided", method="asymptotic",
                               use_continuity=True).pvalue
        assert got["log10p"][j] == pytest.approx(np.log10(p), abs=1e-9)
    assert got["z"][2] > 4


def test_depth_residual_equals_project_definition():
    rng = np.random.default_rng(11)
    n = 400
    log2_umi = rng.normal(13, 0.5, n)
    z = rng.normal(size=(n, 5)) + np.outer(log2_umi, [0.0, 0.5, -1.0, 2.0, 0.1])
    calibration = np.arange(150)
    expected, slope_ref, centre_ref = depth_adjust.residualise(z, log2_umi, calibration)
    slope, centre = cp.depth_slope(z[calibration], log2_umi[calibration])
    np.testing.assert_allclose(slope, slope_ref, atol=1e-10)
    assert centre == pytest.approx(centre_ref)
    np.testing.assert_allclose(cp.depth_residual(z, log2_umi, slope, centre), expected, atol=1e-10)


def test_depth_sensitivity_is_spearman():
    rng = np.random.default_rng(5)
    depth = rng.normal(4, 0.2, 300)
    dense = np.c_[np.exp(depth) + rng.normal(0, 1, 300), rng.random(300), np.zeros(300)].clip(0)
    values = sparse.csr_matrix(dense)
    rho = cp.depth_sensitivity(values, np.arange(300), np.arange(3), depth)
    assert rho[0] == pytest.approx(stats.spearmanr(dense[:, 0], depth).statistic, abs=1e-12)
    assert rho[1] == pytest.approx(stats.spearmanr(dense[:, 1], depth).statistic, abs=1e-12)
    assert rho[2] == 0.0
