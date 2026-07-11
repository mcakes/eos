from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators._garch_marginals import (
    GARCHParams,
    fit_garch_marginal,
)
from eos.analytics.estimators.exceptions import MarginalGARCHFitFailed


def _simulate_garch(
    *, omega: float, alpha: float, beta: float, mu: float, n: int, seed: int,
) -> np.ndarray:
    """Simulate one path of GARCH(1,1) Gaussian innovations."""
    rng = np.random.default_rng(seed)
    h = np.zeros(n)
    eps = np.zeros(n)
    h[0] = omega / max(1.0 - alpha - beta, 1e-6)
    for t in range(n):
        eps[t] = rng.standard_normal() * np.sqrt(h[t])
        if t + 1 < n:
            h[t + 1] = omega + alpha * eps[t] ** 2 + beta * h[t]
    return mu + eps


def test_fit_garch_marginal_recovers_known_params() -> None:
    series = _simulate_garch(omega=0.05, alpha=0.1, beta=0.85, mu=0.0, n=10_000, seed=0)
    fit = fit_garch_marginal(pd.Series(series), symbol="X")
    assert fit.params.alpha_g == pytest.approx(0.1, abs=0.05)
    assert fit.params.beta_g == pytest.approx(0.85, abs=0.05)
    assert fit.params.omega == pytest.approx(0.05, rel=0.5)


def test_fit_garch_marginal_returns_standardised_residuals() -> None:
    series = _simulate_garch(omega=0.1, alpha=0.05, beta=0.9, mu=0.0, n=5_000, seed=1)
    fit = fit_garch_marginal(pd.Series(series), symbol="X")
    assert fit.std_residuals.std() == pytest.approx(1.0, abs=0.1)
    assert len(fit.std_residuals) == len(series)
    assert len(fit.conditional_variance) == len(series)


def test_fit_garch_marginal_rejects_constant_series() -> None:
    constant = pd.Series([0.5] * 1000)
    with pytest.raises(MarginalGARCHFitFailed):
        fit_garch_marginal(constant, symbol="CONST")


def test_garch_params_is_a_frozen_dataclass() -> None:
    p = GARCHParams(mu=0.0, omega=0.1, alpha_g=0.05, beta_g=0.9)
    assert p.mu == 0.0
    with pytest.raises(FrozenInstanceError):
        p.mu = 1.0  # type: ignore[misc]
