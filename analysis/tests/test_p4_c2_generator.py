"""C2's calibration generator: the real layout, per-guide noise, the shared NT anchor and depth."""
import numpy as np
import pytest

from ogfg import p4_c2_generator as gen


@pytest.fixture(scope="module")
def layout():
    from pathlib import Path
    fixture = Path(__file__).resolve().parent / "fixtures" / "panel"
    gen_root = gen.ROOT
    if (gen_root / gen.LAYOUT).exists() and (gen_root / gen.STRATA_NT).exists():
        return gen.Layout()
    return gen.Layout(root=fixture)


def test_layout_is_the_real_panel(layout):
    assert len(layout.genes) == 151
    assert layout.S_g.min() == 2 and layout.S_g.max() == 21
    assert int((layout.S_g * (layout.S_g - 1) // 2).sum()) == 2476
    assert all(c.shape == (S, 3) for c, S in zip(layout.cells, layout.S_g))
    assert min(c.min() for c in layout.cells) >= 100


def test_shared_anchor_is_identical_across_guides_and_genes_in_a_stratum(layout):
    P = 5
    zero = [np.zeros((S, 3, P)) for S in layout.S_g]
    chol = np.eye(P)
    rng = np.random.default_rng(0)
    # make per-guide noise vanish so only the anchor and depth remain
    big = gen.Layout.__new__(gen.Layout); big.__dict__.update(layout.__dict__)
    big.cells = [np.full_like(c, 1e24) for c in layout.cells]
    X = gen.generate(big, zero, rng, chol, depth_slope=0.0)
    # every guide of every gene in the same stratum sees the same anchor
    seen = {}
    for g, Xg in enumerate(X):
        for row, s in enumerate(big.stratum_idx[g]):
            assert np.allclose(Xg[row], Xg[row][0])
            seen.setdefault(s, []).append(Xg[row][0])
    assert all(np.allclose(v, v[0]) for v in seen.values())


def test_guide_mean_noise_scales_with_cells(layout):
    P = 200
    zero = [np.zeros((S, 3, P)) for S in layout.S_g]
    X = gen.generate(layout, zero, np.random.default_rng(1), np.eye(P), depth_slope=0.0, anchor=False)
    g = int(np.argmax(layout.S_g))
    var = X[g].var(axis=-1)
    assert np.allclose(var * layout.cells[g], 1.0, atol=0.35)


def test_depth_shift_follows_the_measured_law(layout):
    P = 4
    zero = [np.zeros((S, 3, P)) for S in layout.S_g]
    big = gen.Layout.__new__(gen.Layout); big.__dict__.update(layout.__dict__)
    big.cells = [np.full_like(c, 1e24) for c in layout.cells]
    big.n_nt = np.full_like(layout.n_nt, 1e24)
    X = gen.generate(big, zero, np.random.default_rng(2), np.eye(P))
    assert np.allclose(X[0][..., 0], gen.DEPTH_SLOPE_PER_LOG2 * layout.depth[0], atol=1e-5)


def test_depth_sign_known_answer():
    """L7, as a known answer rather than a restatement of the implementation: a guide at HALF its NT pool's depth
    (offset -1 log2) moves every programme by -0.743 SD; at double depth by +0.743 (consultation 208 caught the
    reversed sign that the previous test merely repeated)."""
    lay = gen.Layout.__new__(gen.Layout)
    lay.strata, lay.n_nt = ["s0"], np.array([1e24])
    lay.genes, lay.stratum_idx, lay.S_g = ["x"], [np.array([0])], np.array([1])
    lay.cells, lay.depth = [np.full((1, 3), 1e24)], [np.array([[-1.0, 0.0, 1.0]])]
    X = gen.generate(lay, [np.zeros((1, 3, 2))], np.random.default_rng(0), np.eye(2))[0]
    assert X[0, 0] == pytest.approx([-0.743, -0.743], abs=1e-6)
    assert X[0, 1] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert X[0, 2] == pytest.approx([0.743, 0.743], abs=1e-6)
