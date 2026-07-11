import numpy as np
import pytest

from eos.analytics.forecasters._har_regression import (
    build_har_features,
    fit_har_ols,
)


def test_build_features_shape() -> None:
    rv = np.arange(50, dtype=float)
    features, targets = build_har_features(rv, window_d=1, window_w=5, window_m=22)
    # window_m = 22 means we need 22 lookback rows; (50 - 22) = 28 (feature, target) pairs
    assert features.shape == (28, 4)
    assert targets.shape == (28,)


def test_build_features_first_column_is_constant_ones() -> None:
    rv = np.arange(50, dtype=float)
    features, _ = build_har_features(rv, window_d=1, window_w=5, window_m=22)
    np.testing.assert_array_equal(features[:, 0], np.ones(features.shape[0]))


def test_build_features_target_is_one_step_ahead() -> None:
    rv = np.arange(10, dtype=float)
    # Use small windows so n - window_m is bigger
    features, targets = build_har_features(rv, window_d=1, window_w=2, window_m=3)
    # First feature row uses lookback ending at rv[2]; target is rv[3]
    # window_m = 3 means we use rv[0], rv[1], rv[2] as lookback for first feature row
    # Last feature row uses lookback ending at rv[8]; target is rv[9]
    # So len(features) = len(targets) = 10 - 3 = 7
    assert features.shape == (7, 4)
    np.testing.assert_array_equal(targets, rv[3:])


def test_build_features_d_w_m_values() -> None:
    rv = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    features, targets = build_har_features(rv, window_d=1, window_w=2, window_m=3)
    # First feature row corresponds to t = 2 (lookback ends at index 2):
    #   feat_d = rv[2]            = 2.0
    #   feat_w = mean(rv[1:3])    = (1.0 + 2.0) / 2 = 1.5
    #   feat_m = mean(rv[0:3])    = (0.0 + 1.0 + 2.0) / 3 = 1.0
    #   target = rv[3]            = 3.0
    np.testing.assert_allclose(features[0], [1.0, 2.0, 1.5, 1.0])
    assert targets[0] == pytest.approx(3.0)


def test_build_features_rejects_short_series() -> None:
    rv = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="too short"):
        build_har_features(rv, window_d=1, window_w=2, window_m=3)


def test_fit_har_ols_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    x_d = rng.normal(size=n)
    x_w = rng.normal(size=n)
    x_m = rng.normal(size=n)
    eps = rng.normal(0, 0.01, size=n)
    beta_true = np.array([0.1, 0.4, 0.3, 0.2])
    targets = (
        beta_true[0]
        + beta_true[1] * x_d
        + beta_true[2] * x_w
        + beta_true[3] * x_m
        + eps
    )
    features = np.column_stack([np.ones(n), x_d, x_w, x_m])
    beta_hat = fit_har_ols(features, targets)
    np.testing.assert_allclose(beta_hat, beta_true, atol=0.02)


def test_fit_har_ols_rejects_singular_features() -> None:
    features = np.zeros((10, 4))
    targets = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="singular"):
        fit_har_ols(features, targets)
