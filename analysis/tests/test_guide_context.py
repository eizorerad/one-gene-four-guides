"""Checks for the guide-context calculations: coordinates, TSS signal, knockdown bootstrap, within-gene statistics."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from ogfg import guide_context as gc

REPO = Path(__file__).resolve().parents[1]
GUIDES = REPO / "results/runs/20260929T183041Z_cohort_guide_coordinates_v1/cohort_guides_hg38.csv"
if not GUIDES.exists():
    GUIDES = REPO / "tests/fixtures/cohort_guides_hg38.csv"


def test_offset_convention_plus_and_minus_gene():
    # + gene: the base right of the break is downstream; - gene: the base left of the break (cut - 1) is.
    assert gc.offset_from_tss(78228, "+", 78226) == 2
    assert gc.offset_from_tss(84618062, "-", 84618078) == 17
    assert gc.downstream_base(100, "+") == 100 and gc.downstream_base(100, "-") == 99
    tss = np.array([90, 100, 110])
    assert gc.offset_from_tss(100, "+", tss).tolist() == [10, 0, -10]
    assert gc.offset_from_tss(100, "-", tss).tolist() == [-9, 1, 11]


def test_offsets_reproduce_crispick_for_all_64_guides():
    guides = pd.read_csv(GUIDES)
    mine = [int(gc.offset_from_tss(int(r.crispick_cut_position), r.target_strand, int(r.crispick_tss)))
            for r in guides.itertuples()]
    assert mine == guides.cut_tss_offset.tolist() and len(guides) == 64


def test_distance_from_zone_and_footprint():
    assert gc.distance_from_zone([2, 25, 50, 75, 92, 220]).tolist() == [23, 0, 0, 0, 17, 145]
    assert gc.footprint(84618045, 84618064, 84618065, 84618067) == (84618045, 84618067)
    assert gc.footprint(78225, 78244, 78222, 78224) == (78222, 78244)
    assert gc.histone_window(1000) == (900, 1100)


def test_tss_profile_resolution_and_design_window_coverage():
    positions = np.arange(1000, 2001)
    signal = np.zeros(len(positions))
    signal[positions == 1500] = 30.0     # sharp TSS at 1500
    signal[positions == 1900] = 10.0     # a second, weaker start 400 bp downstream (+ gene)
    profile = pd.DataFrame({"position": positions, "signal": signal})
    found = gc.resolve_tss(profile, "+", 1490)
    assert found["peak_position"] == 1500 and found["peak_offset"] == 10 and found["resolved"]
    assert not gc.resolve_tss(profile.assign(signal=profile.signal / 10), "+", 1490)["resolved"]
    # a + gene, break at 1550: t = 1500 gives offset 50 (inside), t = 1900 gives -350 (outside the window)
    assert gc.design_window_coverage(profile, 1550, "+") == pytest.approx(0.75)
    # break at 1850: t = 1500 gives 350 (outside), t = 1900 gives -50 (inside, the window edge)
    assert gc.design_window_coverage(profile, 1850, "+") == pytest.approx(0.25)
    # a - gene mirrors the geometry: downstream base is cut - 1
    assert gc.design_window_coverage(profile, 1451, "-") == pytest.approx(0.75)
    assert np.isnan(gc.design_window_coverage(profile.assign(signal=0.0), 1550, "+"))


def test_ccre_overlap_and_class():
    entries = pd.DataFrame({"chromStart": [99, 200], "chromEnd": [130, 260], "cCRE_class": ["Promoter", "Distal enhancer"]})
    # bigBed intervals are 0-based half-open: the first covers bases 100..130
    assert gc.ccre_overlap_bp(entries, 120, 142) == 11
    assert gc.ccre_overlap_bp(entries, 131, 150) == 0
    assert gc.ccre_overlap_bp(entries, 210, 232, "Distal enhancer") == 23
    assert gc.ccre_overlap_bp(entries.iloc[0:0], 1, 10) == 0
    assert gc.ccre_class_at(entries, 100) == "Promoter" and gc.ccre_class_at(entries, 131) == "none"
    assert gc.ccre_class_at(entries, 260) == "Distal enhancer"


def test_gene_counts_per_cell_matches_scipy(tmp_path):
    rng = np.random.default_rng(3)
    dense = rng.poisson(0.3, size=(40, 25)).astype(np.int32)         # genes x cells
    csc = sparse.csc_matrix(dense)
    csc.indices.astype("<i4").tofile(tmp_path / "counts_csc_i.int32.bin")
    csc.data.astype("<i4").tofile(tmp_path / "counts_csc_x.int32.bin")
    csc.indptr.astype("<f8").tofile(tmp_path / "counts_csc_p.float64.bin")
    got = gc.gene_counts_per_cell(tmp_path, [7, 3, 39], n_genes=40, chunk=17)
    np.testing.assert_array_equal(got, dense[[7, 3, 39]].T)


def test_knockdown_bootstrap_estimate_and_floor():
    rng = np.random.default_rng(5)
    control = rng.poisson(2.0, 4000).astype(float)
    guide = rng.poisson(0.5, 800).astype(float)
    result = gc.knockdown_bootstrap(guide, control, 400, np.random.default_rng(1))
    assert result["log2"] == pytest.approx(np.log2(guide.mean() / control.mean()))
    assert result["ci_low"] < result["log2"] < result["ci_high"] and 0 < result["se_guide"] < 0.3
    empty = gc.knockdown_bootstrap(np.zeros(50), control, 50, np.random.default_rng(1))
    assert empty["log2"] == -8.0 and empty["ci_high"] == -8.0


def test_cochran_q_and_outlier():
    y = np.array([-3.0, -3.1, -2.9, -3.0])
    q, p = gc.cochran_q(y, np.full(4, 0.5))
    assert q < 0.2 and p > 0.95
    y2 = np.array([-3.0, -3.1, -2.9, -0.4])
    q2, p2 = gc.cochran_q(y2, np.full(4, 0.2))
    assert p2 < 1e-6 and q2 == pytest.approx(((y2 - y2.mean()) ** 2 / 0.04).sum())
    index, z = gc.leave_one_out_outlier(y2, np.full(4, 0.2))
    assert index == 3 and z > 5
    index, z = gc.leave_one_out_outlier(y, np.full(4, 0.5))
    assert abs(z) < 1


def test_rho_table_identity_and_permutation_test():
    x = [np.array([1.0, 2.0, 3.0, 4.0])] * 6
    y = [np.array([0.1, 0.4, 0.5, 0.9])] * 6
    table, usable = gc.within_gene_rho_table(x, y)
    assert table.shape == (6, 24) and usable.all() and np.allclose(table[:, 0], 1.0)
    assert table.min() == pytest.approx(-1.0) and table.sum(axis=1) == pytest.approx(np.zeros(6), abs=1e-9)
    result = gc.within_gene_permutation_test(table, usable, 20000, 1)
    assert result["mean_rho"] == pytest.approx(1.0) and result["p"] < 1e-4 and result["same_sign"] == 6
    # a constant feature is left out
    table2, usable2 = gc.within_gene_rho_table(x + [np.ones(4)], y + [y[0]])
    assert usable2.tolist() == [True] * 6 + [False]
    # unrelated features: no evidence
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=4) for _ in range(13)]
    ys = [rng.normal(size=4) for _ in range(13)]
    table3, usable3 = gc.within_gene_rho_table(xs, ys)
    assert gc.within_gene_permutation_test(table3, usable3, 20000, 2)["p"] > 0.05


def test_permutation_null_is_centred_and_p_is_valid():
    rng = np.random.default_rng(7)
    xs = [rng.normal(size=4) for _ in range(13)]
    ys = [rng.normal(size=4) for _ in range(13)]
    table, usable = gc.within_gene_rho_table(xs, ys)
    # the exact mean over all 24 pairings per gene is 0, so the null of the mean has mean 0
    assert np.allclose(table.mean(axis=1), 0.0, atol=1e-12)
    ps = [gc.within_gene_permutation_test(table, usable, 5000, s)["p"] for s in range(3)]
    assert all(0 < p <= 1 for p in ps)
    # the reported 95% range of |mean rho| under shuffling is the critical value of the test
    result = gc.within_gene_permutation_test(table, usable, 20000, 3)
    null = gc.null_distribution(table, usable, 20000, 3)
    assert 0 < result["null_abs_q95"] <= 1
    assert (np.abs(null) >= result["null_abs_q95"]).mean() == pytest.approx(0.05, abs=0.01)


def test_multiple_testing_corrections():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert gc.holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    q = gc.benjamini_hochberg(np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]))
    assert q[0] == pytest.approx(0.01) and q[1] == pytest.approx(0.04) and q[-1] == pytest.approx(0.216)
    assert (gc.benjamini_hochberg(p) >= p - 1e-12).all() and (gc.holm(p) >= p - 1e-12).all()


def test_logo_ridge_recovers_planted_signal_and_rejects_noise():
    rng = np.random.default_rng(11)
    genes = np.repeat(np.arange(14), 4)
    features = rng.normal(size=(56, 3))
    signal = 1.0 * features[:, 0] - 0.5 * features[:, 1]
    outcome = signal + rng.normal(scale=0.5, size=56) + np.repeat(rng.normal(size=14), 4)  # gene offsets must not matter
    r2 = gc.logo_ridge_r2(features, outcome, genes)
    assert r2 > 0.4
    test = gc.logo_permutation_test(features, outcome, genes, 200, 3)
    assert test["p"] < 0.02 and test["r2"] == pytest.approx(r2)
    noise = rng.normal(size=56)
    test_noise = gc.logo_permutation_test(features, noise, genes, 200, 4)
    assert test_noise["r2"] < 0.1 and test_noise["p"] > 0.05


def test_centre_within_genes_removes_gene_means():
    values = np.arange(12, dtype=float).reshape(6, 2)
    out = gc.centre_within_genes(values, np.array([0, 0, 0, 1, 1, 1]))
    assert np.allclose(out[:3].mean(axis=0), 0) and np.allclose(out[3:].mean(axis=0), 0)
    assert np.allclose(out[:3, 0], [-2.0, 0.0, 2.0])


# ---------------------------------------------------------------------------------------------- amendment 1
def test_tss_status_rules():
    assert gc.tss_status(30.0, 10, 40) == "resolved"
    assert gc.tss_status(30.0, 0, 125) == "ambiguous"
    assert gc.tss_status(19.9, 0, 0) == "weak"
    assert gc.tss_status(20.0, -1, 49) == "resolved"


def test_pairs_separated_counts_pairs_beyond_two_se():
    assert gc.pairs_separated([0, 0, 0, 0], [1, 1, 1, 1]) == 0
    assert gc.pairs_separated([0, 0, 0, 10], [1, 1, 1, 1]) == 3
    assert gc.pairs_separated([0, 1.2, 2.4, 3.6], [0.5, 0.5, 0.5, 0.5]) == 3   # neighbours differ by 1.2 < 2 * 0.71


def _guide_table():
    rows = []
    def add(gene, guide, strand, offset, depth, se, score, gcv=0.6):
        rows.append(dict(gene=gene, guide=guide, strand=strand, offset=offset, depth=depth, se_guide=se, on_target=score, gc=gcv))
    add("A", "g1", "+", 30, 3.0, 0.1, 0.9); add("A", "g2", "+", 31, 2.0, 0.1, 0.1)   # same site, higher score deeper
    add("A", "g3", "-", 30, 1.0, 0.1, 0.5); add("A", "g4", "+", 90, 2.5, 0.1, 0.4)   # g3 other strand, g4 far away
    add("B", "g1", "+", 40, 1.0, 0.1, 0.2); add("B", "g2", "+", 43, 2.0, 0.1, 0.8)   # 3 bp apart; higher score is g2
    add("B", "g3", "+", 44, 1.4, 0.1, 0.5); add("B", "g4", "+", 80, 1.2, 0.1, 0.5)   # g3 within 1 bp of g2 and 4 of g1
    return pd.DataFrame(rows)


def test_matched_pairs_same_strand_within_three_bp():
    pairs = gc.matched_pairs(_guide_table())
    keys = sorted(zip(pairs.gene, pairs.guide_a, pairs.guide_b))
    assert keys == [("A", "g1", "g2"), ("B", "g2", "g1"), ("B", "g2", "g3")]
    row = pairs[(pairs.gene == "A")].iloc[0]
    assert row.d_depth == pytest.approx(1.0) and row.cut_distance == 1 and row.z == pytest.approx(1.0 / np.hypot(0.1, 0.1))
    assert (pairs[pairs.gene == "B"].d_on_target > 0).all() and row.d_on_target > 0
    assert row.var_true == pytest.approx((1.0 - 0.02) / 2)


def test_same_site_variance_share_and_sign_test():
    table = _guide_table()
    pairs = gc.matched_pairs(table)
    out = gc.same_site_variance_share(pairs, table)
    assert out["pairs"] == 3 and out["genes"] == 2 and 0 < out["share"] < 5 and out["pairs_above_2se"] == 3
    result = gc.sign_test([0.5, 0.2, -0.1, 0.0], [1.0, 0.3, -0.2, 5.0])
    assert result["pairs"] == 3 and result["agree"] == 3 and result["p"] == pytest.approx(0.25)
    assert gc.sign_test([0.5, 0.2, -0.1, 0.3], [-1.0, 0.3, -0.2, -5.0])["agree"] == 2


def test_matched_pairs_can_include_the_opposite_strand():
    table = _guide_table()
    same, both = gc.matched_pairs(table), gc.matched_pairs(table, same_strand_only=False)
    assert same.same_strand.all() and len(both) == len(same) + 2
    extra = both[~both.same_strand]
    assert sorted(zip(extra.gene, extra.guide_a, extra.guide_b)) == [("A", "g1", "g3"), ("A", "g3", "g2")]


def test_same_site_share_variants_agree_with_their_definitions():
    table = _guide_table()
    same, both = gc.matched_pairs(table), gc.matched_pairs(table, same_strand_only=False)
    out = gc.same_site_share_variants(same, both, table, 500, 3)
    assert out["headline"] == pytest.approx(gc.same_site_variance_share(same, table)["share"])
    numerator = same.groupby("gene").var_true.mean().mean()
    denominator = np.mean([g.depth.var(ddof=1) - (g.se_guide ** 2).mean() for _, g in table.groupby("gene")])
    assert out["equal_genes"] == pytest.approx(numerator / denominator)
    assert out["opposite_strand"] == pytest.approx(gc.same_site_variance_share(both, table)["share"]) and out["opposite_strand_pairs"] == 2
    assert out["expected_pairs_above_2se"] == pytest.approx(3 * 0.0455, abs=1e-3)
    assert out["bootstrap_low"] <= out["bootstrap_high"] and 0 <= out["bootstrap_negative"] <= 1


def test_pair_table_uses_the_guide_only_se_and_reports_interval_overlap():
    table = pd.DataFrame({"gene": ["A"] * 4, "guide": ["g1", "g2", "g3", "g4"], "depth": [3.0, 2.0, 1.0, 1.1], "se_guide": [0.1] * 4,
                          "kd_low": [-3.6, -2.6, -1.6, -1.7], "kd_high": [-2.4, -1.4, -0.4, -0.5]})
    out = gc.pair_table(table)
    assert len(out) == 6 and list(zip(out.guide_a, out.guide_b))[:3] == [("g1", "g2"), ("g1", "g3"), ("g1", "g4")]
    row = out[(out.guide_a == "g1") & (out.guide_b == "g2")].iloc[0]
    assert row.d_depth == pytest.approx(1.0) and row.z == pytest.approx(1.0 / np.hypot(0.1, 0.1)) and row.separated
    assert row.intervals_overlap                       # the printed intervals overlap although the guide-only difference is 7 SE
    assert not out[(out.guide_a == "g1") & (out.guide_b == "g3")].iloc[0].intervals_overlap
    close = out[(out.guide_a == "g3") & (out.guide_b == "g4")].iloc[0]
    assert close.d_depth == pytest.approx(-0.1) and not close.separated


def test_minimum_attainable_p_matches_enumeration():
    x = [np.array([1.0, 2.0, 3.0, 4.0])] * 3 + [np.array([0.0, 0.0, 0.0, 1.0])]
    y = [np.array([0.1, 0.4, 0.5, 0.9])] * 4
    table, usable = gc.within_gene_rho_table(x, y)
    # continuous features: 1/24 each way; the tied feature reaches its best in 6 of 24 pairings on the top side only
    upper = (1 / 24) ** 3 * (6 / 24)
    lower = (1 / 24) ** 3 * (6 / 24)
    assert gc.minimum_attainable_p(table[:3], usable[:3]) == pytest.approx(2 * (1 / 24) ** 3)
    assert gc.minimum_attainable_p(table, usable) == pytest.approx(upper + lower)
    # a single usable gene can never go below 2/24
    single, usable_single = gc.within_gene_rho_table([x[0]], [y[0]])
    assert gc.minimum_attainable_p(single, usable_single) == pytest.approx(2 / 24)
    # a feature that never varies has no attainable p
    _, none = gc.within_gene_rho_table([np.ones(4)], [y[0]])
    assert np.isnan(gc.minimum_attainable_p(np.zeros((1, 24)), none))


def test_power_simulation_is_calibrated_and_monotone():
    rng = np.random.default_rng(0)
    features = [rng.normal(size=4) for _ in range(9)]
    se = [np.full(4, 0.2) for _ in range(9)]
    table, usable = gc.within_gene_rho_table(features, [np.arange(4.0)] * 9)
    null = gc.null_distribution(table, usable, 50_000, 1)
    zero = gc.power_simulation(features, se, 0.7, 0.0, [0.05], 4000, null, 2)
    assert 0.02 < zero["power_0.05"] < 0.09              # no planted signal: about the nominal rate
    weak = gc.power_simulation(features, se, 0.7, 0.3, [0.05], 3000, null, 3)["power_0.05"]
    strong = gc.power_simulation(features, se, 0.7, 0.7, [0.05], 3000, null, 3)["power_0.05"]
    assert weak < strong and strong > 0.9
    assert gc.power_simulation(features, se, 0.7, 0.7, [0.05, 0.001], 3000, null, 3)["power_0.001"] < strong


def test_synthetic_feature_positive_control_is_recovered():
    rng = np.random.default_rng(4)
    outcomes = [rng.normal(size=4) for _ in range(13)]
    x = gc.synthetic_feature(outcomes, 0.9, 5)
    table, usable = gc.within_gene_rho_table(x, outcomes)
    result = gc.within_gene_permutation_test(table, usable, 20_000, 6)
    assert result["mean_rho"] > 0.5 and result["p"] < 0.01
    x0 = gc.synthetic_feature(outcomes, 0.0, 7)
    t0, u0 = gc.within_gene_rho_table(x0, outcomes)
    assert gc.within_gene_permutation_test(t0, u0, 20_000, 8)["p"] > 0.01


def test_ridge_effective_df_and_separation_ratio():
    rng = np.random.default_rng(1)
    genes = np.repeat(np.arange(10), 4)
    x = rng.normal(size=(40, 3))
    df = gc.ridge_effective_df(x, genes, 1.0)
    assert 0 < df < 3
    assert gc.ridge_effective_df(x, genes, 1e-9) == pytest.approx(3, abs=1e-3)
    assert gc.ridge_effective_df(x, genes, 1e6) < 1e-3
    assert gc.separation_ratio(5.0, np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)      # gap 2 over range 2
    assert gc.separation_ratio(1.5, np.array([1.0, 2.0, 3.0])) == 0.0
    assert gc.separation_ratio(0.5, np.array([1.0, 1.0, 1.0])) == float("inf")
    assert gc.separation_gap(5.0, np.array([1.0, 2.0, 3.0])) == pytest.approx(2.0)
    assert gc.separation_gap(0.5, np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5) and gc.separation_gap(2.5, np.array([1.0, 2.0, 3.0])) == 0.0
