"""Budget, known geometry and exact finite-population checks."""
from itertools import combinations, product

import numpy as np
import pytest
from scipy.spatial.distance import cosine

from ogfg.guide_transfer import expected_mse, pair_metrics, source_sets


def test_all_designs_exclude_heldout_and_keep_total_budget():
    for h in range(4):
        for k, count in [(1, 3), (2, 3), (3, 1)]:
            designs = source_sets(h, k)
            assert len(designs) == count and len(set(designs)) == count
            for sources in designs:
                assert h not in sources and len(set(sources)) == k
                assert sum(60 // k for _ in sources) == 60


def test_scalar_distances_zero_and_pooling_can_hurt_one_heldout():
    vectors = np.array([[1., 0.], [1., 0.], [-1., 2.], [-1., 2.]])
    single = np.mean([cosine(vectors[g], vectors[0]) for g in [1, 2, 3]])
    pooled = pair_metrics(vectors[1:].mean(axis=0), vectors[0])
    assert pooled['cosine'] == pytest.approx(cosine(vectors[1:].mean(axis=0), vectors[0]))
    assert pooled['cosine'] > single
    assert np.isnan(pair_metrics(np.zeros(2), vectors[0])['cosine'])
    assert pair_metrics(np.zeros(2), vectors[0])['mse'] == .5


def test_noiseless_global_mse_identity_is_not_a_discovery():
    vectors = np.random.default_rng(703).normal(size=(4, 7))
    errors = {}
    for k in (1, 2, 3):
        errors[k] = np.mean([np.mean((vectors[list(s)].mean(axis=0) - vectors[h]) ** 2)
                            for h in range(4) for s in source_sets(h, k)])
    for k in (1, 2, 3):
        assert errors[k] == pytest.approx(errors[1] * (k + 1) / (2 * k))


def test_finite_population_formula_matches_exhaustive_cell_samples():
    rng = np.random.default_rng(527)
    groups = [rng.normal(size=(4 + i % 2, 3)) + i for i in range(4)]
    build, evaluation = np.array([.1, -.2, .3]), np.array([-.05, .3, .01])
    for k in (1, 2, 3):
        budget, reference, h = k, 2, 3  # one cell per source; all subsets enumerated
        sources = tuple(range(k))
        observed = []
        for chosen in product(*[range(len(groups[g])) for g in sources]):
            query = np.mean([groups[g][i] for g, i in zip(sources, chosen)], axis=0) - build
            for ref_indices in combinations(range(len(groups[h])), reference):
                ref = groups[h][list(ref_indices)].mean(axis=0) - evaluation
                observed.append(np.mean((query - ref) ** 2))
        diagnostic = expected_mse(groups, sources, h, budget, reference, build, evaluation)
        assert np.mean(observed) == pytest.approx(diagnostic['expected_mse'], abs=1e-12)
    with pytest.raises(ValueError):
        expected_mse(groups, (0, 3), 3, 2, 2, build, evaluation)
