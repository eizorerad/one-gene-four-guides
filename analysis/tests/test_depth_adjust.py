import numpy as np
import pandas as pd
import pytest

from ogfg.depth_adjust import adjusted_pair_data, residualise


def toy(seed=0, cells=600, features=5):
    rng = np.random.default_rng(seed)
    log2_umi = rng.normal(12, 0.5, size=cells)
    slope = np.array([0.8, -0.3, 0.0, 1.5, 0.2])[:features]
    z = 2.0 + np.outer(log2_umi - 12, slope) + rng.normal(scale=0.05, size=(cells, features))
    return z, log2_umi, slope


def test_recovers_planted_slope_from_calibration_rows_only():
    z, u, slope = toy()
    cal = np.arange(200)
    adjusted, fitted, centre = residualise(z, u, cal)
    assert np.allclose(fitted, slope, atol=0.02)
    assert centre == pytest.approx(u[cal].mean())
    # the residual no longer depends on depth, in calibration and in every other row
    for rows in (cal, np.arange(200, 600)):
        assert np.allclose(np.polyfit(u[rows], adjusted[rows], 1)[0], 0, atol=0.03)


def test_slope_ignores_non_calibration_rows():
    z, u, _ = toy(1)
    cal = np.arange(150)
    _, before, _ = residualise(z, u, cal)
    shifted = z.copy()
    shifted[300:] += 5 * (u[300:, None] - 12)            # a "guide" with its own depth relation
    _, after, _ = residualise(shifted, u, cal)
    assert np.array_equal(before, after)


def test_intercept_kept_and_calibration_mean_unchanged():
    z, u, _ = toy(2)
    cal = np.arange(250)
    adjusted, _, _ = residualise(z, u, cal)
    assert np.allclose(adjusted[cal].mean(axis=0), z[cal].mean(axis=0), atol=1e-12)
    # equals the notebook-01.5 expression exactly
    centred = u - u[cal].mean()
    slope = np.linalg.lstsq(np.c_[np.ones(len(cal)), centred[cal]], z[cal], rcond=None)[0][1]
    assert np.array_equal(adjusted, z - np.outer(centred, slope))


def test_depth_free_feature_changes_only_by_its_noise_slope():
    rng = np.random.default_rng(3)
    u = rng.normal(12, 0.5, size=400)
    z = rng.normal(size=(400, 1))
    adjusted, slope, _ = residualise(z, u, np.arange(400))
    assert abs(slope[0]) < 0.3
    assert np.allclose(adjusted, z - np.outer(u - u.mean(), slope))


def test_pair_reconstruction_is_exact_without_adjustment_and_uses_own_calibration():
    rng = np.random.default_rng(4)
    n = 90
    source_rows = np.arange(n) * 3 + 1                    # relevant rows are a subset of the object's rows
    roles = np.full(400, "perturbation", dtype=object)
    roles[source_rows[:15]], roles[source_rows[15:30]], roles[source_rows[30:45]] = "calibration", "construction", "evaluation"
    S = rng.normal(size=(n, 3))
    scale = np.array([0.5, 2.0, 1.0])
    z = S / scale
    guides = [source_rows[45 + 10 * g: 55 + 10 * g] for g in range(4)]
    d = {"score_rows": source_rows, "raw_scores": S, "scale": scale, "source_rows": guides,
         "groups": [z[45 + 10 * g: 55 + 10 * g] for g in range(4)],
         "cal": z[:15].mean(axis=0), "build": z[15:30].mean(axis=0), "eval": z[30:45].mean(axis=0), "target": "T"}
    log2_umi = rng.normal(12, 0.4, size=400)
    same, slope = adjusted_pair_data(d, log2_umi, roles, adjust=False)
    assert not slope.any()
    for a, b in zip(same["groups"], d["groups"]):
        assert np.array_equal(a, b)
    for key in ("cal", "build", "eval"):
        assert np.array_equal(same[key], d[key])
    adjusted, slope = adjusted_pair_data(d, log2_umi, roles)
    expected, expected_slope, _ = residualise(z, log2_umi[source_rows], np.arange(15))
    assert np.allclose(slope, expected_slope)
    assert np.allclose(adjusted["groups"][2], expected[65:75])
    assert np.allclose(adjusted["build"], expected[15:30].mean(axis=0))
