from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from eos.analytics.forecasters._heavy_univariate import (
    HEAVYUnivariateFit,
    fit_heavy_univariate,
    step_h,
)


def test_step_h_matches_formula() -> None:
    omega_eff = (1.0 - 0.3 - 0.6) * 0.04
    expected = omega_eff + 0.3 * 0.05 + 0.6 * 0.045
    got = step_h(
        h_prev=0.045, rc_prev=0.05, alpha=0.3, beta=0.6, h_bar=0.04,
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_step_h_rejects_invalid_params() -> None:
    with pytest.raises(ValueError, match="alpha"):
        step_h(h_prev=0.04, rc_prev=0.04, alpha=-0.1, beta=0.5, h_bar=0.04)
    with pytest.raises(ValueError, match="alpha\\+beta"):
        step_h(h_prev=0.04, rc_prev=0.04, alpha=0.6, beta=0.6, h_bar=0.04)


def test_fit_heavy_univariate_returns_frozen_fit() -> None:
    rng = np.random.default_rng(0)
    n = 500
    h = np.empty(n)
    rc = np.empty(n)
    h[0] = 0.04
    h_bar = 0.04
    alpha_true, beta_true = 0.3, 0.6
    for t in range(n):
        rc[t] = h[t] * rng.chisquare(20) / 20
        if t + 1 < n:
            h[t + 1] = (
                (1 - alpha_true - beta_true) * h_bar
                + alpha_true * rc[t] + beta_true * h[t]
            )
    returns = rng.normal(scale=np.sqrt(h))
    fit = fit_heavy_univariate(returns=returns, rc_series=rc)
    assert isinstance(fit, HEAVYUnivariateFit)
    assert fit.n_obs == n
    with pytest.raises(FrozenInstanceError):
        fit.alpha = 0.4  # type: ignore[misc]


def test_fit_heavy_univariate_recovers_params() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    h = np.empty(n)
    rc = np.empty(n)
    h[0] = 0.04
    h_bar = 0.04
    alpha_true, beta_true = 0.35, 0.6
    for t in range(n):
        rc[t] = h[t] * rng.chisquare(20) / 20
        if t + 1 < n:
            h[t + 1] = (
                (1 - alpha_true - beta_true) * h_bar
                + alpha_true * rc[t] + beta_true * h[t]
            )
    returns = rng.normal(scale=np.sqrt(h))
    fit = fit_heavy_univariate(returns=returns, rc_series=rc)
    assert fit.alpha == pytest.approx(alpha_true, abs=0.1)
    assert fit.beta == pytest.approx(beta_true, abs=0.1)


def test_fit_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length"):
        fit_heavy_univariate(
            returns=np.array([0.01, 0.02]), rc_series=np.array([0.04]),
        )


def test_fit_rejects_non_finite_inputs() -> None:
    with pytest.raises(ValueError, match="finite"):
        fit_heavy_univariate(
            returns=np.array([0.01, float("nan")]),
            rc_series=np.array([0.04, 0.04]),
        )
