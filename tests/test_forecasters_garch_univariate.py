import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators._garch_marginals import fit_garch_marginal
from eos.analytics.forecasters._garch_univariate import (
    fit_univariate_garch,
    step_variance,
)


def _simulate(seed: int = 0, n: int = 2000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 0.05, 0.1, 0.85
    h = np.zeros(n)
    eps = np.zeros(n)
    h[0] = omega / max(1.0 - alpha - beta, 1e-6)
    for t in range(n):
        eps[t] = rng.standard_normal() * np.sqrt(h[t])
        if t + 1 < n:
            h[t + 1] = omega + alpha * eps[t] ** 2 + beta * h[t]
    return eps


def test_step_variance_matches_formula() -> None:
    omega, alpha, beta = 0.1, 0.05, 0.9
    h_prev, eps_prev = 0.04, 0.2
    expected = omega + alpha * eps_prev ** 2 + beta * h_prev
    assert step_variance(
        h_prev=h_prev, eps_prev=eps_prev,
        omega=omega, alpha=alpha, beta=beta,
    ) == pytest.approx(expected, rel=1e-12)


def test_step_variance_rejects_negative_h_prev() -> None:
    with pytest.raises(ValueError, match="h_prev"):
        step_variance(
            h_prev=-0.1, eps_prev=0.0, omega=0.1, alpha=0.05, beta=0.9,
        )


def test_fit_univariate_garch_wraps_fit_garch_marginal() -> None:
    series = pd.Series(_simulate())
    direct = fit_garch_marginal(series, symbol="X")
    wrapped = fit_univariate_garch(series, symbol="X")
    assert wrapped.params == direct.params
    np.testing.assert_array_equal(wrapped.std_residuals, direct.std_residuals)
    np.testing.assert_array_equal(
        wrapped.conditional_variance, direct.conditional_variance,
    )
