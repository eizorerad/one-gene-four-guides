"""Checks for src/ogfg/guide_response.py (notebook 01.6b): rank-sum test, BH in log10, depth matching, Welch z."""
import numpy as np
import pytest
from scipy import sparse, stats

from ogfg import guide_response as gr


def synthetic(n_cells=3000, n_genes=40, seed=1):
    """Sparse non-negative values with continuous non-zero part (no ties apart from zeros)."""
    rng = np.random.default_rng(seed)
    detection = rng.uniform(0.03, 0.9, n_genes)
    dense = rng.gamma(1.0, 3.0, size=(n_cells, n_genes)) * (rng.random((n_cells, n_genes)) < detection)
    dense[:, 0] = 0.0                                     # a gene never detected
    dense[:, 1] = rng.gamma(2.0, 3.0, n_cells)
    dense[:200, 1] *= 0.2                                 # lower in the first 200 cells
    dense[:, 2] = rng.gamma(2.0, 3.0, n_cells)
    dense[:200, 2] += 5.0                                 # higher in the first 200 cells
    return dense.astype(np.float32)


def test_rank_sum_matches_scipy_mann_whitney():
    dense = synthetic()
    values = sparse.csr_matrix(dense)
    group, ref_rows = np.arange(200), np.arange(500, 3000)
    genes = np.arange(dense.shape[1])
    result = gr.rank_sum(values, group, gr.SortedReference(values, ref_rows, genes))
    a, b = dense[group].astype(np.float64), dense[ref_rows].astype(np.float64)
    for j in range(1, dense.shape[1]):
        p = stats.mannwhitneyu(a[:, j], b[:, j], alternative="two-sided", method="asymptotic",
                               use_continuity=True).pvalue
        assert result["log10p"][j] == pytest.approx(np.log10(p), abs=1e-9)
    assert result["z"][0] == 0.0 and result["log10p"][0] == 0.0
    assert result["z"][1] < -5 and result["z"][2] > 5
    assert result["mean_cp10k"][1] == pytest.approx(a[:, 1].mean())
    assert result["log2fc"][1] == pytest.approx(np.log2(a[:, 1].mean() / b[:, 1].mean()))
    assert result["detected"][2] == pytest.approx((a[:, 2] > 0).mean())


def test_rank_sum_keeps_p_below_double_range_finite():
    rng = np.random.default_rng(3)
    dense = np.vstack([rng.gamma(2, 1, (2000, 3)) + 50, rng.gamma(2, 1, (8000, 3))]).astype(np.float32)
    values = sparse.csr_matrix(dense)
    result = gr.rank_sum(values, np.arange(2000), gr.SortedReference(values, np.arange(2000, 10000), np.arange(3)))
    assert np.all(np.isfinite(result["log10p"])) and np.all(result["log10p"] < -308)
    assert np.all(np.isfinite(result["log10q"])) and np.all(result["z"] > 60)


def test_bh_log10_equals_benjamini_hochberg():
    p = np.random.default_rng(4).uniform(1e-6, 1, 500) ** 3
    q = 10 ** gr.bh_log10(np.log10(p))
    assert np.allclose(q, stats.false_discovery_control(p), rtol=1e-10, atol=0)
    tiny = gr.bh_log10(np.array([-500.0, -400.0, -1.0, 0.0]))
    assert np.all(np.isfinite(tiny)) and tiny[0] < tiny[1] < tiny[2] <= tiny[3] <= 0


def test_rank_sum_under_the_null_finds_nothing():
    rng = np.random.default_rng(5)
    n_cells, n_genes = 6000, 1000
    detection = rng.uniform(0.05, 0.5, n_genes)
    dense = (rng.poisson(1.5, (n_cells, n_genes)) * (rng.random((n_cells, n_genes)) < detection)).astype(np.float32)
    values = sparse.csr_matrix(dense)
    result = gr.rank_sum(values, np.arange(220), gr.SortedReference(values, np.arange(1000, 6000), np.arange(n_genes)))
    assert int((result["log10q"] < np.log10(0.05)).sum()) <= 1


def test_matched_reference_reproduces_bin_shares():
    rng = np.random.default_rng(2)
    n_cells, n_bins = 6000, 10
    depth_bin = rng.integers(0, n_bins, n_cells)
    group = np.arange(300)
    depth_bin[group] = rng.choice(n_bins, len(group), p=np.r_[0.3, np.full(9, 0.7 / 9)])
    reference = np.arange(1000, 6000)
    picked = gr.matched_reference(group, reference, depth_bin, np.random.default_rng(7))
    share_group = np.bincount(depth_bin[group], minlength=n_bins) / len(group)
    share_picked = np.bincount(depth_bin[picked], minlength=n_bins) / len(picked)
    assert np.abs(share_group - share_picked).max() < 0.01
    assert len(np.unique(picked)) == len(picked) and set(picked) <= set(reference)
    available_low = int((depth_bin[reference] == 0).sum())
    assert len(picked) <= available_low / share_group[0] + n_bins


def test_depth_bins_split_reference_evenly():
    log_depth = np.random.default_rng(8).normal(3.5, 0.2, 5000)
    reference = np.arange(5000)
    counts = np.bincount(gr.depth_bins(log_depth, reference, 10), minlength=10)
    assert counts.min() >= 499 and counts.max() <= 501


def test_cp10k_and_log2_ratio():
    counts = sparse.csr_matrix(np.array([[1, 3, 0], [0, 2, 2]], dtype=np.int32))
    values = gr.cp10k(counts, np.array([4, 4]))
    assert np.allclose(values.toarray(), [[2500, 7500, 0], [0, 5000, 5000]])
    assert np.allclose(gr.log2_ratio(np.array([0.0, 2.0]), np.array([1.0, 1.0])), [gr.FLOOR, 1.0])


def test_welch_log1p_matches_direct_formula():
    dense = synthetic(seed=9)
    values = sparse.csr_matrix(dense)
    group, ref_rows, genes = np.arange(150), np.arange(400, 3000), np.arange(1, 10)
    result = gr.welch_log1p(values, group, ref_rows, genes)
    a, b = np.log1p(dense[group][:, genes].astype(np.float64)), np.log1p(dense[ref_rows][:, genes].astype(np.float64))
    z = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    assert np.allclose(result["z"], z, rtol=1e-6)


def test_nearest_depth_cells_follow_the_group_depth():
    rng = np.random.default_rng(10)
    log_depth = np.r_[rng.normal(3.4, 0.1, 300), rng.normal(3.55, 0.15, 5000)]
    group, pool = np.arange(300), np.arange(300, 5300)
    picked = gr.nearest_depth_cells(group, pool, log_depth, np.random.default_rng(11))
    assert len(np.unique(picked)) == len(group) and set(picked) <= set(pool)
    assert abs(np.median(log_depth[picked]) - np.median(log_depth[group])) < 0.01
    assert abs(np.median(log_depth[pool]) - np.median(log_depth[group])) > 0.1
    exact = gr.nearest_depth_cells(np.arange(3), np.arange(3, 6), np.array([1.0, 2.0, 3.0, 3.0, 1.0, 2.0]),
                                   np.random.default_rng(0))
    assert sorted(exact.tolist()) == [3, 4, 5]
    with pytest.raises(ValueError):
        gr.nearest_depth_cells(np.arange(5), np.arange(5, 8), np.zeros(8), np.random.default_rng(0))
