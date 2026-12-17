"""Numerical and failure-mode checks for the exploratory common-direction model."""
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from ogfg.common_direction import (Settings, compare_responses, compare_models, fit_common,
                                   sample_weights, simulate_split, split_cells)


def test_known_geometry_and_undefined_zero():
    common = np.arange(1, 5)[None, :, None] * np.array([[[1., 0., 0.]]])
    got = compare_responses(common, 3 * common)
    assert np.allclose(got[["same", "other", "E"]], 0)
    assert got.same_RMSE.iloc[0] > 0
    assert compare_responses(common * 0, common * 0).E.isna().all()
    rotated = common.copy()
    angle = np.pi / 4
    rotated[0, 2] = 3 * np.array([np.cos(angle), np.sin(angle), 0])
    assert compare_responses(rotated, rotated).E.iloc[0] == pytest.approx(.5 * (1 - np.cos(angle)))


def test_metrics_match_independent_scipy_distances():
    rng = np.random.default_rng(21)
    a, b = rng.normal(size=(2, 7, 4, 9))
    got = compare_responses(a, b)
    off = ~np.eye(4, dtype=bool)
    for repeat in range(7):
        cosine = cdist(a[repeat], b[repeat], 'cosine')
        rmse = cdist(a[repeat], b[repeat], 'euclidean') / 3
        assert got.same.iloc[repeat] == pytest.approx(np.diag(cosine).mean())
        assert got.other.iloc[repeat] == pytest.approx(cosine[off].mean())
        assert got.same_RMSE.iloc[repeat] == pytest.approx(np.diag(rmse).mean())
        assert got.other_RMSE.iloc[repeat] == pytest.approx(rmse[off].mean())


def test_opposite_projection_is_retained_as_unavailable():
    R = np.array([[3., 0.], [2., 0.], [1., 0.], [-1., 0.]])
    model = fit_common({'cal': np.zeros(2)}, [np.tile(r, (5, 1)) for r in R], Settings().scenarios)
    assert model['reasons']['fitted'] == 'nonpositive_amplitude'
    assert 'fitted' not in model['means']
    assert model['reasons']['original_norms'] == model['reasons']['zero'] == 'available'
    assert model['amplitudes'][-1] < 0


def test_tied_axis_disables_direction_models_but_retains_zero():
    R = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    model = fit_common({'cal': np.zeros(2)}, [np.tile(r, (5, 1)) for r in R], Settings().scenarios)
    assert not model['identified']
    assert set(model['means']) == {'zero'}
    assert model['reasons']['fitted'] == model['reasons']['original_norms'] == 'axis_unidentified'


def test_split_partition_covariance_and_paired_simulation():
    cfg = Settings(construction=8, reference=5, repeats=3, simulations=4, splits=2)
    rng = np.random.default_rng(105)
    d = dict(target_index=9, groups=[rng.normal(size=(60, 5)) + a for a in [1, 2, 3, 4]],
             cal=np.zeros(5), build=np.full(5, .01), eval=np.full(5, -.01))
    fitting, assessment, orders = split_cells(d, 0, cfg)
    assert all(len(g) == 24 for g in fitting)
    for source, fit, test, order in zip(d['groups'], fitting, assessment, orders):
        assert np.array_equal(np.sort(order), np.arange(60))
        assert np.array_equal(np.concatenate([fit, test]), source[order])
    weights = [sample_weights(len(g), d['target_index'], i, cfg) for i, g in enumerate(assessment)]
    for g, (matrices, (build, reference)) in zip(assessment, weights):
        assert all(set(a).isdisjoint(b) for a, b in zip(build, reference))
        np.testing.assert_allclose(matrices[0] @ g, g[build].mean(axis=1))
        np.testing.assert_allclose(matrices[1] @ g, g[reference].mean(axis=1))
    model = fit_common(d, fitting, cfg.scenarios)
    for g, residual in zip(fitting, model['residuals']):
        np.testing.assert_allclose(residual.T @ residual / len(residual), np.cov(g, rowvar=False), atol=1e-10)
    result = simulate_split(d, model, assessment, weights, cfg)
    assert len(result) == cfg.simulations * len(cfg.scenarios)
    paired = result.pivot(index='simulation', columns='scenario', values='same_RMSE').to_numpy()
    assert np.allclose(paired, paired[:, :1], rtol=0, atol=1e-12)


def test_summary_keeps_unavailable_model_and_full_denominator():
    observed = pd.DataFrame([dict(target='X', split=i, same=.3, other=.4, E=.1,
        same_RMSE=.2, other_RMSE=.3, construction_norm=1., reference_norm=1.) for i in range(2)])
    status = pd.DataFrame([dict(target='X', split=i, scenario='fitted', status='nonpositive_amplitude') for i in range(2)])
    comparison, summary = compare_models(observed, pd.DataFrame(), status)
    assert len(comparison) == 2 and comparison.model_E.isna().all()
    assert summary.total_splits.iloc[0] == summary.unavailable_splits.iloc[0] == 2
    assert summary.available_splits.iloc[0] == 0
