"""Tests for the Class-W recurrence statistics (src/ogfg/ms_recurrence.py) on synthetic strata.

The calibration of the tests across many null panels is a manifested run (`scripts/ms/recurrence_calibration.py`); the
tests here check the definitions, the null's structure and the handling of undefined terms."""
import numpy as np
import pytest

from ogfg import ms_recurrence as rec

P = 30
NAMES = np.array([f"prog{i:02d}" for i in range(P)])


def unit_vector(rng, orth=()):
    v = rng.normal(size=P)
    for o in orth:
        v -= (v @ o) * o
    return v / np.linalg.norm(v)


def gene(rng, strata=6, strength=(0.4, 1.0, 1.6), planted=0.0, nonrecurrent=0.0, counts=(150, 200, 250), length=1.0):
    v = unit_vector(rng)
    r = np.stack([unit_vector(rng, [v]) for _ in range(3)]) * planted
    units, progs = {}, {}
    for s in range(strata):
        mu = np.asarray(strength)[:, None] * length * v[None, :] + r
        if nonrecurrent:
            mu = mu + np.stack([unit_vector(rng, [v]) for _ in range(3)]) * nonrecurrent
        noise = rng.normal(size=(3, P)) / np.sqrt(np.asarray(counts))[:, None]
        units[s] = rec.unit_from_means(mu + noise, counts, rng.normal(size=P) / np.sqrt(600))
        progs[s] = NAMES
    return units, progs


def test_private_response_from_cells_equals_from_means():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(60, P)); labels = np.repeat([0, 1, 2], [10, 20, 30])
    u = rec.unit_summary(z, labels, np.zeros(P))
    for g in range(3):
        assert np.allclose(u["p"][g], z[labels == g].mean(0) - z[labels != g].mean(0))
    m = np.stack([z[labels == g].mean(0) for g in range(3)])
    assert np.allclose(rec.unit_from_means(m, [10, 20, 30], np.zeros(P))["p"], u["p"])
    w = u["counts"] * (u["counts"].sum() - u["counts"]) / u["counts"].sum()
    assert np.allclose(w @ u["p"], 0, atol=1e-12)


def test_planted_recurrent_residual_detected_by_both_residuals():
    rng = np.random.default_rng(1)
    units, progs = gene(rng, planted=0.6)
    out = rec.gene_test(units, progs, rng, draws=2000)
    for stat in ("T1", "T2b", "T2c"):
        assert rec.permutation_p(out[stat]["obs"], out[stat]["null"]) < 0.01, stat


def test_nonrecurrent_residuals_are_not_recurrence():
    ps = []
    for seed in range(8):
        rng = np.random.default_rng(10 + seed)
        units, progs = gene(rng, strength=(1, 1, 1), nonrecurrent=0.6)
        out = rec.gene_test(units, progs, rng, draws=1000)
        ps.append(rec.permutation_p(out["T2c"]["obs"], out["T2c"]["null"]))
    assert np.median(ps) > 0.1


def test_strength_recurs_in_T1_and_T2a():
    rng = np.random.default_rng(2)
    units, progs = gene(rng)
    out = rec.gene_test(units, progs, rng, draws=2000)
    assert rec.permutation_p(out["T2a"]["obs"], out["T2a"]["null"]) < 0.01
    assert rec.permutation_p(out["T1"]["obs"], out["T1"]["null"]) < 0.01


def test_undefined_axes_make_the_statistic_unavailable():
    rng = np.random.default_rng(3)
    units, progs = gene(rng, strata=2)
    for s in units:                                    # zero gene response: the NT-anchored axis is undefined
        units[s]["d"] = np.zeros(P)
    out = rec.gene_test(units, progs, rng, draws=50)
    assert np.isnan(out["T2b"]["obs"]) and out["T2b"]["pairs"] == 0 and np.isnan(out["T2a"]["obs"])
    assert np.isfinite(out["T2c"]["obs"])
    assert rec.within_axis(np.eye(3, P)) is None       # equal singular values: q1 unidentified


def test_two_strata_null_has_at_most_six_values():
    rng = np.random.default_rng(4)
    units, progs = gene(rng, strata=2)
    out = rec.gene_test(units, progs, rng, draws=3000)
    assert len(np.unique(np.round(out["T2c"]["null"], 12))) <= 6


def test_common_programmes_only():
    rng = np.random.default_rng(5)
    units, progs = gene(rng, strata=2, planted=0.6)
    keep = np.arange(P) != 3
    m = units[1]["means"][:, keep]
    units[1] = rec.unit_from_means(m, units[1]["counts"], units[1]["c"][keep])
    progs[1] = NAMES[keep]
    out = rec.gene_test(units, progs, rng, draws=20)
    assert np.isfinite(out["T2c"]["obs"]) and out["T2c"]["null"].shape == (20,)


def test_permutation_p_and_panel():
    assert rec.permutation_p(1.0, np.zeros(99)) == pytest.approx(0.01)
    assert rec.permutation_p(0.0, np.zeros(99)) == pytest.approx(1.0)
    assert np.isnan(rec.permutation_p(np.nan, np.zeros(9)))
    res = [dict(T1=dict(obs=0.5, null=np.zeros(99))), dict(T1=dict(obs=np.nan, null=np.array([])))]
    assert rec.panel_test(res, "T1")["genes"] == 1


def test_sign_flip_null_and_whitening():
    """The sign-flip null of one gene has 2^(S - 1) distinct values (flipping every stratum changes nothing), so a gene
    needs many strata for a small p: 10 strata here (minimum about 0.002)."""
    rng = np.random.default_rng(6)
    units, progs = gene(rng, strata=10, planted=0.6)
    cal = rng.normal(size=(400, P))
    cov = rec.oas_covariance(cal)
    for s in units:
        units[s] = rec.unit_from_means(units[s]["means"], units[s]["counts"], units[s]["c"], cov)
    out = rec.gene_test(units, progs, rng, draws=2000)
    assert out["T2c"]["null_flip"].shape == (2000,)
    assert rec.permutation_p(out["T2c"]["obs"], out["T2c"]["null_flip"]) < 0.01
    W = rec.whitener(cov)
    assert np.allclose(W @ cov @ W, np.eye(P), atol=1e-8)
    res = rec.panel_test([out], "T2c")
    assert res["p_iut"] == max(res["p"], res["p_flip"])


def test_t2d_removes_both_axes_and_t2e_needs_anchoring():
    rng = np.random.default_rng(7)
    p = rng.normal(size=(3, P))
    q = rng.normal(size=P); q /= np.linalg.norm(q)
    u = rng.normal(size=P); u /= np.linalg.norm(u)
    r = rec.off_span(p, q, u)
    assert np.abs(r @ q).max() < 1e-10 and np.abs(r @ u).max() < 1e-10
    assert np.allclose(rec.off_span(p, q, q), rec.off(p, q))
    d = np.full(P, 0.01)
    assert not rec.anchored(d, np.array([100, 100, 100]), 300)
    assert rec.anchored(d * 100, np.array([100, 100, 100]), 300)
    assert not rec.anchored(d * 100, np.array([100, 100, 100]), None)


def test_triple_test_detects_recurrent_order_and_not_random():
    rng = np.random.default_rng(8)
    rec_trip = {s: np.array([-2.0, -1.0, 0.0]) + rng.normal(scale=0.2, size=3) for s in range(6)}
    out = rec.triple_test(rec_trip, rng, draws=3000)
    assert rec.permutation_p(out["obs"], out["null"]) < 0.01 and out["pairs"] == 15
    rand = {s: rng.normal(size=3) for s in range(6)}
    rand[2] = np.array([np.nan, 1.0, 2.0])
    out = rec.triple_test(rand, rng, draws=500)
    assert out["pairs"] == 10


def test_t2f_requires_a_determined_within_gene_axis():
    n = np.array([200, 200, 200])
    noise = np.sqrt(P * np.mean(1 / n + 1 / (n.sum() - n)))
    assert rec.determined(np.vstack([np.full(P, 1.0), np.zeros(P), np.zeros(P)]), n)
    assert not rec.determined(np.full((3, P), 0.1 * noise / np.sqrt(3 * P)), n)


def test_f4_uses_the_intersection_union_p():
    """Consultation 103, point 1: a test the pairing null rejects but the sign-flip null does not must not reject."""
    entries = {"N1": dict(p=0.0001, p_flip=0.4, p_iut=0.4), "N2a": dict(p=0.0001, p_flip=0.0001, p_iut=0.0001),
               "N2a_KD": dict(p=np.nan, p_flip=np.nan, p_iut=np.nan), "N3": dict(p=0.01, p_flip=0.02, p_iut=0.02)}
    out = rec.f4_holm(entries)
    assert not out["N1"]["rejects"] and out["N2a"]["rejects"]
    assert out["N2a_KD"]["p_iut"] == 1.0 and out["N3"]["p_holm"] == pytest.approx(0.06)


def test_gene_test_pairs_equals_gene_test_on_shared_programmes():
    """The pairwise-representation path draws the same permutations and signs and gives the same statistics."""
    rng = np.random.default_rng(9)
    units, progs = gene(rng, strata=4, planted=0.4)
    a = rec.gene_test(units, progs, np.random.default_rng(42), draws=300)
    pair_units = {pair: (units[pair[0]], units[pair[1]]) for pair in
                  [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}
    b = rec.gene_test_pairs(pair_units, np.random.default_rng(42), draws=300)
    for stat in rec.STATISTICS:
        assert (np.isnan(a[stat]["obs"]) and np.isnan(b[stat]["obs"])) or a[stat]["obs"] == b[stat]["obs"], stat
        assert np.array_equal(a[stat]["null"], b[stat]["null"]), stat


def test_depth_reading_categories():
    def h(p, rejects, available=True):
        return dict(p_iut=p, p_holm=p, rejects=rejects, available=available)
    primary = {"N1": h(0.01, True), "N2a": h(0.01, True), "N2a_KD": h(0.02, True), "N3": h(0.5, False), "X": h(0.01, True)}
    depth = {"N1": h(0.01, True), "N2a": h(0.3, False), "N2a_KD": h(0.02, True), "N3": h(0.01, True),
             "X": h(1.0, False, available=False)}
    out = rec.depth_reading(primary, depth)
    assert out["N1"]["category"] == "rejects in both"
    assert out["N2a"]["category"] == "depth-sensitive"
    assert out["N2a_KD"]["category"] == "identical (not applicable)"
    assert out["N3"]["category"] == "reverse discordance"
    assert out["X"]["category"] == "depth counterpart unavailable"
