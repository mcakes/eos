from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.regression import weighted_ols


def test_unweighted_beta_se_matches_closed_form_ols() -> None:
    """Equal weights must reproduce the textbook OLS standard errors exactly.

    Computed from the normal equations independently of the implementation:
    se = sqrt(diag(sigma^2 (X'X)^-1)), sigma^2 = RSS / (n - k - 1).
    """
    rng = np.random.default_rng(0)
    n, k = 200, 3
    x = rng.normal(size=(n, k))
    beta_true = np.array([1.0, -0.5, 0.25])
    y = 2.0 + x @ beta_true + rng.normal(scale=0.5, size=n)

    result = weighted_ols(y, x)

    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ coef
    sigma_sq = residuals @ residuals / (n - k - 1)
    expected = np.sqrt(np.diag(sigma_sq * np.linalg.inv(design.T @ design)))[1:]

    np.testing.assert_allclose(result.beta_se, expected, rtol=1e-8)


def test_weighted_beta_se_uses_the_sandwich_not_the_precision_form() -> None:
    """Decay weights on homoskedastic errors need the sandwich, not (D'WD)^-1.

    The two forms disagree materially under exponential weighting, so this test
    pins the correct one. Both are computed here from first principles.
    """
    rng = np.random.default_rng(1)
    n, k = 200, 2
    x = rng.normal(size=(n, k))
    y = 1.0 + x @ np.array([0.7, -0.3]) + rng.normal(scale=0.4, size=n)
    weights = np.exp(-np.arange(n)[::-1] / 50.0)

    result = weighted_ols(y, x, weights)

    w = weights / weights.sum()
    design = np.column_stack([np.ones(n), x])
    dwd_inv = np.linalg.inv(design.T @ (w[:, None] * design))
    dw2d = design.T @ (w[:, None] ** 2 * design)
    sandwich = dwd_inv @ dw2d @ dwd_inv
    sigma_sq = result.residual_vol**2
    expected = np.sqrt(np.diag(sigma_sq * sandwich))[1:]

    np.testing.assert_allclose(result.beta_se, expected, rtol=1e-8)

    naive = np.sqrt(np.diag(sigma_sq * dwd_inv))[1:]
    assert not np.allclose(result.beta_se, naive, rtol=1e-3), (
        "sandwich and precision-form SEs must differ under decay weights; "
        "if they agree the test has no power"
    )


def test_beta_se_shrinks_with_sample_size() -> None:
    """Quadrupling n should roughly halve the standard error."""
    rng = np.random.default_rng(2)

    def se_at(n: int) -> float:
        x = rng.normal(size=(n, 1))
        y = x[:, 0] * 0.5 + rng.normal(scale=1.0, size=n)
        return float(weighted_ols(y, x).beta_se[0])

    assert se_at(2000) == pytest.approx(se_at(500) / 2.0, rel=0.25)
