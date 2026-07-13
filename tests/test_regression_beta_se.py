from __future__ import annotations

import numpy as np
import pytest

from eos.analytics.regression import weighted_ols
from eos.analytics.returns import exponential_weights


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


def test_residual_vol_matches_closed_form_dof_correction_under_uniform_weights() -> None:
    """Under equal weights, `residual_vol` must equal `sqrt(RSS / (n - k - 1))` exactly.

    This is the regression guard proving the general dof correction (see the
    Monte Carlo test below) is a strict generalisation of the textbook formula,
    not a replacement of it: with `w_i = 1/n`, `1 - trace(gram_inv @ meat)`
    collapses algebraically to `(n - k - 1) / n`, so `sigma^2 = ss_res / that`
    equals `RSS / (n - k - 1)` bit-for-bit (`ss_res` being the weighted mean
    `RSS / n`).
    """
    rng = np.random.default_rng(3)
    n, k = 150, 3
    x = rng.normal(size=(n, k))
    beta_true = np.array([1.2, -0.4, 0.6])
    y = 0.5 + x @ beta_true + rng.normal(scale=0.7, size=n)

    result = weighted_ols(y, x)

    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    rss = float(np.sum((y - design @ coef) ** 2))
    expected_residual_vol = np.sqrt(rss / (n - k - 1))

    assert result.residual_vol == pytest.approx(expected_residual_vol, rel=1e-8)


def test_extreme_weight_concentration_raises_instead_of_crashing() -> None:
    """A half_life so short it puts (near-)all weight on a handful of rows must
    raise, not divide by zero.

    With `half_life=0.1` over `n=100` observations, weight decays by half every
    tenth of a period, so only the last few rows carry any weight at all — the
    dof correction's `1 - trace(gram_inv @ meat)` collapses to (numerically)
    zero. Before this guard existed, that produced an unhandled
    ZeroDivisionError deep inside `np.sqrt(ss_res / dof_factor)`.
    """
    rng = np.random.default_rng(11)
    n, k = 100, 3
    x = rng.normal(size=(n, k))
    y = 1.0 + x @ np.array([0.5, -0.2, 0.1]) + rng.normal(scale=0.3, size=n)
    weights = exponential_weights(n, 0.1)

    with pytest.raises(ValueError, match="observations"):
        weighted_ols(y, x, weights)


def test_moderate_weight_concentration_raises_rather_than_returning_inflated_se() -> None:
    """Below one effective residual degree of freedom, the variance estimate is
    not just noisy, it is statistically undefined — there is nothing left to
    average over. This must raise before ever reaching `beta_se`.

    `n_eff_residual := dof_factor * n` is the weighted generalisation of the
    classical residual dof `n - k - 1` (they're algebraically identical under
    flat weights — see the closed-form test above). The old, weight-blind
    guard demanded `n - k - 1 >= 1`; its natural generalisation demands
    `n_eff_residual >= 1`. With `half_life=0.3`, `n=100`, `k=3`, weight decays
    by half every 0.3 periods, so effectively only ~1-2 of the 100 rows carry
    any weight — nowhere near enough to spend 4 degrees of freedom on an
    intercept and 3 slopes and still have one left for the residual.
    """
    rng = np.random.default_rng(12)
    n, k = 100, 3
    x = rng.normal(size=(n, k))
    y = 1.0 + x @ np.array([0.5, -0.2, 0.1]) + rng.normal(scale=0.3, size=n)
    weights = exponential_weights(n, 0.3)

    with pytest.raises(ValueError) as exc_info:
        weighted_ols(y, x, weights)

    message = str(exc_info.value)
    assert "observations" in message or "weight" in message, (
        f"error should name the real problem (weight concentration), got: {message!r}"
    )


def test_library_defaults_and_uniform_weights_are_nowhere_near_the_guard() -> None:
    """Regression guard: the guard above must not fire on legitimate usage.

    `attribute_move`'s actual defaults are `half_life=63`, `n=252` (a trading
    year). With `k` in the low single digits, effective residual dof there is
    in the hundreds — three orders of magnitude clear of the `>= 1` floor.
    Equal weights at the smallest n the shape guard (`n <= k + 1`) already
    allows (`n = k + 2`) sit *exactly* on the new floor (`n_eff_residual =
    n - k - 1 = 1`), which is deliberate: the new guard should reject nothing
    the old one didn't already forbid via the shape check.
    """
    rng = np.random.default_rng(13)

    n, k = 252, 3
    x = rng.normal(size=(n, k))
    y = 1.0 + x @ np.array([0.5, -0.2, 0.1]) + rng.normal(scale=0.3, size=n)
    weights = exponential_weights(n, 63)
    result = weighted_ols(y, x, weights)
    assert np.isfinite(result.residual_vol)
    assert np.all(np.isfinite(result.beta_se))

    # Boundary case: n = k + 2 under flat weights gives exactly 1 residual dof.
    n_boundary, k_boundary = 5, 3
    x_boundary = rng.normal(size=(n_boundary, k_boundary))
    y_boundary = (
        1.0 + x_boundary @ np.array([0.5, -0.2, 0.1]) + rng.normal(scale=0.1, size=n_boundary)
    )
    boundary_result = weighted_ols(y_boundary, x_boundary)
    assert np.isfinite(boundary_result.residual_vol)


def test_residual_vol_is_unbiased_under_decay_weights_monte_carlo() -> None:
    """`sigma^2` must be recoverable from repeated sampling under decay weights.

    This is the load-bearing test: it derives the target from first principles
    (simulate from a *known* `sigma_true`, average the estimator, compare to
    the truth) rather than by re-deriving what `weighted_ols` computes
    internally, so it cannot pass merely because implementation and test share
    a bug.

    Under a short half_life the naive `ss_res * n / (n - k - 1)` correction —
    valid only for uniform weights — is biased low by several percent, because
    exponential decay concentrates effective degrees of freedom in the most
    recent, most heavily weighted observations. The correct unbiased estimator
    is `ss_res / (1 - trace(gram_inv @ meat))` (see `weighted_ols`). With
    `half_life=20`, `n=250` the effective sample size is ~58 and the naive
    estimator's bias is about -4%, roughly 15 Monte Carlo standard errors away
    from zero at the sample size used here — so this test has real power to
    catch a regression back to the naive formula.
    """
    rng = np.random.default_rng(7)
    n, k = 250, 2
    half_life = 20
    weights = exponential_weights(n, half_life)

    x = rng.normal(size=(n, k))
    design = np.column_stack([np.ones(n), x])
    beta_true = np.array([1.0, 0.7, -0.3])
    sigma_true = 0.4

    n_sims = 4000
    sigma_sq_hats = np.empty(n_sims)
    for i in range(n_sims):
        y = design @ beta_true + rng.normal(scale=sigma_true, size=n)
        result = weighted_ols(y, x, weights)
        sigma_sq_hats[i] = result.residual_vol**2

    mc_mean = float(sigma_sq_hats.mean())
    mc_se = float(sigma_sq_hats.std(ddof=1) / np.sqrt(n_sims))
    sigma_sq_true = sigma_true**2

    # mc_se here is ~0.0005 (~0.3% of sigma_sq_true); a naive dof correction
    # is biased low by ~4%, i.e. ~15 mc_se away. 1.5% is comfortably above
    # Monte Carlo noise and comfortably below the naive bias, so the test is
    # both stable and has power to catch a regression.
    assert mc_mean == pytest.approx(sigma_sq_true, rel=0.015), (
        f"estimator biased: mean sigma^2 hat={mc_mean:.5f} vs true={sigma_sq_true:.5f} "
        f"(mc_se={mc_se:.5f})"
    )
