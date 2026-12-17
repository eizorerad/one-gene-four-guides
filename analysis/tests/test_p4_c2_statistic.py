"""C2's statistic (TASK §0): pinned as NOT blind to the equal-strength one-guide addition, and pinned for the
identifiability limit recorded in run 20261026T110950Z_p4_c2_identifiability."""
import numpy as np
import pytest

from ogfg import p4_c2_statistic as st

P, S, G = 50, 6, 3


def _unit(rng):
    x = rng.normal(size=P)
    return x / np.linalg.norm(x)


def _gene(rng, amps, extra=None, offset=None):
    """One gene over S strata: a new gene direction per stratum, the same strengths, optional recurrent
    one-guide addition `extra = (guide, r)` or guide-common offset `offset`."""
    X = np.empty((S, G, P))
    for s in range(S):
        X[s] = np.outer(amps, _unit(rng)) * np.sqrt(P)
        if extra is not None:
            X[s, extra[0]] += extra[1]
        if offset is not None:
            X[s] += offset
    return X


def test_equal_strength_one_guide_addition_is_seen():
    """TASK §0 criterion 1: X = (av, av + r, av), r recurring with the spacer, noiseless. T2d gave exactly 0."""
    rng = np.random.default_rng(1)
    X = np.stack([_gene(rng, np.ones(G), extra=(1, 0.5 * _unit(rng) * np.sqrt(P))) for _ in range(20)])
    assert st.recurrence(X) > 0.3


def test_strength_only_noiseless_has_zero_residual():
    rng = np.random.default_rng(2)
    X = np.stack([_gene(rng, np.array([0.6, 1.0, 1.4])) for _ in range(5)])
    assert np.abs(st.strength_residuals(X)).max() < 1e-9
    assert st.recurrence(X) == 0.0


def test_recurrent_strength_with_noise_is_centred():
    """Strength that recurs is NOT a departure: with noise the statistic averages to about zero."""
    rng = np.random.default_rng(3)
    vals = []
    for _ in range(30):
        X = np.stack([_gene(rng, np.array([0.6, 1.0, 1.4])) for _ in range(40)])
        vals.append(st.recurrence(X + rng.normal(size=X.shape)))
    assert abs(np.mean(vals)) < 3 * np.std(vals) / np.sqrt(len(vals))


def test_identifiability_limit_unequal_strengths_and_common_offset_mimic():
    """Pinned LIMIT, not a feature: a guide-common departure under unequal recurrent strengths leaves the
    recurrent residual (I - P_a) 1 u^T, so the statistic is positive with no guide-specific term at all."""
    rng = np.random.default_rng(4)
    amps = np.array([0.6, 1.0, 1.4])
    X = np.stack([_gene(rng, amps, offset=0.4 * _unit(rng) * np.sqrt(P)) for _ in range(20)])
    assert st.recurrence(X) > 0.3
    # and with equal strengths the same offset leaves nothing: it is absorbed by the rank-1 fit
    Xe = np.stack([_gene(rng, np.ones(G), offset=0.4 * _unit(rng) * np.sqrt(P)) for _ in range(20)])
    assert abs(st.recurrence(Xe)) < 1e-6


def test_matches_svd_reference_implementation():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(7, S, G, P)) + np.stack([_gene(rng, np.array([0.8, 1.0, 1.2])) for _ in range(7)])
    Xf = X.reshape(-1, G, P)
    lead = np.linalg.svd(Xf, full_matrices=False)[2][:, 0, :]
    ref = (Xf - (Xf @ lead[:, :, None]) * lead[:, None, :]).reshape(X.shape)
    assert np.allclose(st.strength_residuals(X), ref, atol=1e-9)


def test_signed_not_absolute():
    """Reversing one stratum's residual orientation for every guide reverses that stratum's contributions,
    which |cos| could not register (defect 3 of decision 203)."""
    rng = np.random.default_rng(6)
    X = np.stack([_gene(rng, np.ones(G), extra=(0, 0.5 * _unit(rng) * np.sqrt(P))) for _ in range(10)])
    D = st.strength_residuals(X)
    U = st.unit_rows(D)
    same = np.einsum('gip,gip->', U[:, 0], U[:, 1])
    assert same > 0 and np.einsum('gip,gip->', -U[:, 0], U[:, 1]) == pytest.approx(-same)


def test_deprojection_removes_a_shared_recurrent_nuisance():
    """A guide-specific nuisance along ONE axis shared by all genes is removed by deprojecting k = 1."""
    rng = np.random.default_rng(7)
    w = _unit(rng)
    genes = []
    for _ in range(60):
        lam = rng.normal(size=G) * 0.5 * np.sqrt(P)
        genes.append(_gene(rng, np.ones(G)) + lam[None, :, None] * w)
    X = np.stack(genes) + 0.05 * rng.normal(size=(60, S, G, P))
    assert st.recurrence(X, k=0) > 0.3
    assert abs(st.recurrence(X, k=1)) < 0.05


# --- the soft-projected statistic (decision 205; design rounds 6-7) -------------------------------------------

def _soft_genes(rng, amps, n=20, S_list=None, own=None, offset=None):
    S_list = S_list or [S] * n
    out = []
    for Sg in S_list:
        X = np.stack([np.outer(amps, _unit(rng)) * np.sqrt(P) for _ in range(Sg)])
        if own is not None:
            X[:, own] += 0.25 * _unit(rng) * np.sqrt(P)
        if offset is not None:
            X = X + offset * _unit(rng) * np.sqrt(P)
        out.append(X)
    return out


def test_soft_projection_is_not_blind_to_section0_case():
    """TASK §0 criterion 1 for the decision-205 statistic: (av, av + r, av), equal strengths, noiseless."""
    genes = _soft_genes(np.random.default_rng(11), np.ones(G), own=1)
    assert st.soft_recurrence(genes, k=0, lam=1e-4) > 0.01
    assert st.soft_recurrence(genes, k=0, c_se=1.0) > 0.01


def test_hard_projection_is_blind_to_section0_case_pinned_limit():
    """Pinned LIMIT (round 6): with lambda = 0 the alternative tilts the pooled strength profile so that its own
    guide pattern is antiparallel to m, and the projection deletes it. Never use lambda = 0."""
    genes = _soft_genes(np.random.default_rng(11), np.ones(G), own=1)
    assert abs(st.soft_recurrence(genes, k=0, lam=0.0)) < 1e-9


def test_guide_common_offset_under_unequal_strengths_is_removed():
    genes = _soft_genes(np.random.default_rng(12), np.array([0.6, 1.0, 1.4]), offset=0.4)
    own = _soft_genes(np.random.default_rng(12), np.array([0.6, 1.0, 1.4]), own=1)
    assert abs(st.soft_recurrence(genes, k=0, lam=1e-4)) < 0.01 * st.soft_recurrence(own, k=0, lam=1e-4)


def test_strength_only_is_zero_and_uneven_layout_runs():
    rng = np.random.default_rng(13)
    genes = _soft_genes(rng, np.array([0.6, 1.0, 1.4]), S_list=[2, 3, 6, 21, 2, 5])
    assert abs(st.soft_recurrence(genes, k=0, lam=1e-4)) < 1e-9
    value, per_gene = st.soft_recurrence(genes, k=0, lam=1e-4, return_genes=True)
    assert per_gene.shape == (6,)


def test_genes_count_once_whatever_their_strata():
    """Gene-level weighting: a gene's contribution is the mean over its pairs, so replicating the same pattern
    over more strata does not change its weight."""
    rng = np.random.default_rng(14)
    short = _soft_genes(rng, np.ones(G), S_list=[3], own=1)[0]
    long_ = np.concatenate([short] * 4)                            # the same three strata, four times over
    _, g = st.soft_recurrence([short, long_], k=0, lam=1e-4, return_genes=True)
    assert g[1] == pytest.approx(g[0], rel=0.35)


def test_per_gene_sigma2_equals_scalar_when_constant():
    rng = np.random.default_rng(15)
    genes = _soft_genes(rng, np.array([0.8, 1.0, 1.2]), S_list=[2, 4, 6, 3], own=0)
    genes = [X + rng.normal(size=X.shape) for X in genes]
    a = st.soft_recurrence(genes, k=0, c_se=1.0, sigma2=0.7)
    b = st.soft_recurrence(genes, k=0, c_se=1.0, sigma2=np.full(4, 0.7))
    assert a == pytest.approx(b, rel=1e-12)


def test_strata_weighting_is_a_weighted_mean_of_the_per_gene_values():
    rng = np.random.default_rng(16)
    genes = [X + rng.normal(size=X.shape) for X in _soft_genes(rng, np.ones(G), S_list=[2, 3, 7, 21], own=1)]
    w = np.array([X.shape[0] - 1 for X in genes], float)
    values, per_gene = st.soft_recurrence_settings(genes, [{"lam": 1e-4}], k=0, weights=w)
    assert values[0] == pytest.approx(per_gene[0] @ w / w.sum())
    equal, _ = st.soft_recurrence_settings(genes, [{"lam": 1e-4}], k=0)
    assert equal[0] == pytest.approx(per_gene[0].mean())


def _strata_panel(rng, n=60, S=5, n_strata=12, axis=None, amp=0.0):
    strata_of = [np.sort(rng.choice(n_strata, size=S, replace=False)) for _ in range(n)]
    genes = []
    for g in range(n):
        X = np.stack([np.outer(np.array([0.8, 1.0, 1.2]), _unit(rng)) * np.sqrt(P) for _ in range(S)])
        if axis is not None:
            X = X + (amp * rng.normal(size=G))[None, :, None] * axis
        genes.append(X + rng.normal(size=X.shape))
    return genes, strata_of


def test_select_recurrent_axes_finds_a_planted_shared_recurrent_axis():
    rng = np.random.default_rng(21)
    axis = _unit(rng)
    genes, strata_of = _strata_panel(rng, axis=axis, amp=3.0)
    B, info = st.select_recurrent_axes(genes, strata_of, 12, np.random.default_rng(1))
    assert len(B) >= 1 and abs(B[0] @ axis) > 0.9


def test_select_recurrent_axes_mostly_empty_on_pure_noise():
    picked = 0
    for seed in range(10):
        genes, strata_of = _strata_panel(np.random.default_rng(100 + seed))
        B, _ = st.select_recurrent_axes(genes, strata_of, 12, np.random.default_rng(seed))
        picked += len(B)
    assert picked <= 3                     # parallel analysis at q 0.95: about 0.5 expected over 10 panels


def test_explicit_axes_equal_the_k_route():
    rng = np.random.default_rng(22)
    genes, _ = _strata_panel(rng)
    rows = np.concatenate([d.reshape(-1, P) for d in st.pooled_residuals(genes)])
    B = st.shared_subspace(rows[None], 2)
    a, _ = st.soft_recurrence_settings(genes, [{"lam": 1e-4}], k=2)
    b, _ = st.soft_recurrence_settings(genes, [{"lam": 1e-4}], B=B)
    assert a[0] == pytest.approx(b[0], rel=1e-10)


def test_alignment_null_does_not_select_randomly_oriented_own_directions():
    """Own directions recur, but each gene's points elsewhere: they must not be deprojected as nuisance (round 13)."""
    rng = np.random.default_rng(23)
    genes, strata_of = _strata_panel(rng)
    for g in range(0, 60, 3):                                       # a strong recurrent own direction in 20 genes
        genes[g] = genes[g] + (4.0 * rng.normal(size=G))[None, :, None] * _unit(rng)
    B, _ = st.select_recurrent_axes(genes, strata_of, 12, np.random.default_rng(2))
    assert len(B) == 0


def test_alignment_null_keeps_an_axis_shared_by_all_genes():
    rng = np.random.default_rng(24)
    axis = _unit(rng)
    genes, strata_of = _strata_panel(rng, axis=axis, amp=3.0)
    B, info = st.select_recurrent_axes(genes, strata_of, 12, np.random.default_rng(3))
    assert len(B) >= 1 and abs(B[0] @ axis) > 0.9


def _select_direct(genes, rng, k_max=6, n_rot=20, q=0.95):
    """The pre-2026-10-27 direct form of `select_recurrent_axes`, kept here as the reference the factor form must equal."""
    D = st.pooled_residuals(genes)
    Cs = st.gene_cross_matrices(D)
    n, P = Cs.shape[0], Cs.shape[1]
    vals, vecs = np.linalg.eigh(Cs.sum(axis=0))
    vals, vecs = vals[::-1][:k_max], vecs[:, ::-1][:, :k_max].T
    null = np.empty((n_rot, k_max))
    rows = np.arange(n)[:, None, None]
    for b in range(n_rot):
        perm = np.argsort(rng.random((n, P)), axis=1)
        sgn = rng.choice([-1.0, 1.0], size=(n, P))
        rot = Cs[rows, perm[:, :, None], perm[:, None, :]] * (sgn[:, :, None] * sgn[:, None, :])
        null[b] = np.linalg.eigvalsh(rot.sum(axis=0))[::-1][:k_max]
    thresh = np.quantile(null, q, axis=0)
    k = 0
    while k < k_max and vals[k] > thresh[k]:
        k += 1
    return vecs[:k], vals, thresh


def test_factor_form_selection_equals_the_direct_form_on_the_same_random_stream():
    rng = np.random.default_rng(11)
    P, axis = 12, np.ones(12) / np.sqrt(12)
    genes = []
    for g in range(25):
        S = 2 + g % 5
        X = rng.normal(size=(S, 3, P)) * 0.3 + rng.normal(size=(1, 3, 1)) * axis * (0.8 if g % 2 else 0.0)
        genes.append(X)
    strata_of = [np.arange(X.shape[0]) for X in genes]
    for seed in (1, 2, 3):
        B, info = st.select_recurrent_axes(genes, strata_of, 6, np.random.default_rng(seed), k_max=4, n_rot=15)
        B0, vals, thresh = _select_direct(genes, np.random.default_rng(seed), k_max=4, n_rot=15)
        np.testing.assert_allclose([i["eigenvalue"] for i in info], vals, atol=1e-10)
        np.testing.assert_allclose([i["null_q"] for i in info], thresh, atol=1e-10)
        assert B.shape == B0.shape
        if len(B):
            np.testing.assert_allclose(np.abs(B @ B0.T), np.eye(len(B)), atol=1e-8)


def test_lambda_1e5_keeps_section0_case_and_cuts_the_mild_imbalance_leak():
    """Round 15 chose lambda = 1e-5 (protocol v3 §3). Noiseless fixtures, not bounds: the §0 case stays seen (0.0195
    against 0.0202 at 1e-4), and a guide-common offset at mild imbalance leaks about 2.5e-3 of an own direction instead
    of about 1.8e-2 at 1e-4."""
    genes = _soft_genes(np.random.default_rng(11), np.ones(G), own=1)
    assert st.soft_recurrence(genes, k=0, lam=1e-5) > 0.01
    mild = np.array([0.9, 1.0, 1.1])
    offset = _soft_genes(np.random.default_rng(12), mild, offset=0.4)
    own = _soft_genes(np.random.default_rng(12), mild, own=1)
    ratio = st.soft_recurrence(offset, k=0, lam=1e-5) / st.soft_recurrence(own, k=0, lam=1e-5)
    assert abs(ratio) < 0.005
    assert abs(st.soft_recurrence(offset, k=0, lam=1e-4) / st.soft_recurrence(own, k=0, lam=1e-4)) > 0.01


def test_own_direction_projection_zeroes_stratum_varying_strengths_along_a_recurrent_direction():
    """Consultation 209 (Kimi): with stratum-varying strength ratios along a recurrent gene direction the pooled-profile
    residual recurs (the statistic is far from zero, and negative); removing each stratum's own gene direction makes it
    exactly zero noiselessly, by either direction estimate, while the §0 case stays seen."""
    rng = np.random.default_rng(3)
    vary = []
    for _ in range(20):
        v = _unit(rng) * np.sqrt(P)
        vary.append(np.stack([np.outer(np.array([0.8, 1.0, 1.2]) * (1 + 0.3 * rng.normal(size=3)), v) for _ in range(6)]))
    s0 = lambda genes, vp: st.soft_recurrence_settings(genes, [{"lam": 1e-5}], k=0, vproj=vp)[0][0]
    assert abs(s0(vary, False)) > 1e-3
    own = _soft_genes(np.random.default_rng(11), np.ones(G), own=1)
    for vp in ("svd", "profile"):
        assert abs(s0(vary, vp)) < 1e-12
        assert s0(own, vp) > 0.01
    cells = [np.full((X.shape[0], G), 300.0) for X in vary]
    assert abs(st.soft_recurrence_settings(vary, [{"lam": 1e-5}], k=0, vproj="profile", cells=cells)[0][0]) < 1e-12
