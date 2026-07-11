import numpy as np
import pytest

from eos.analytics.estimators._cdcc_optimizer import optimize_cdcc_params
from eos.analytics.estimators._cdcc_recursion import cdcc_step, correlation_from_q
from eos.analytics.estimators.exceptions import DCCOptimizationFailed


def _simulate_cdcc_residuals(
    *, alpha: float, beta: float, q_bar: np.ndarray, n: int, seed: int,
) -> np.ndarray:
    """Simulate standardised residuals z_t under cDCC dynamics."""
    rng = np.random.default_rng(seed)
    n_assets = q_bar.shape[0]
    q = q_bar.copy()
    z_path = np.zeros((n, n_assets))
    for t in range(n):
        r = correlation_from_q(q)
        z_path[t] = rng.multivariate_normal(np.zeros(n_assets), r)
        q = cdcc_step(q, z_path[t], q_bar=q_bar, alpha=alpha, beta=beta)
    return z_path


def test_optimizer_recovers_known_alpha_beta() -> None:
    q_bar = np.array([[1.0, 0.4], [0.4, 1.0]])
    z = _simulate_cdcc_residuals(alpha=0.05, beta=0.9, q_bar=q_bar, n=5000, seed=0)
    sample_q_bar = np.corrcoef(z, rowvar=False)
    assert isinstance(sample_q_bar, np.ndarray)
    alpha_hat, beta_hat, ll = optimize_cdcc_params(z, q_bar=sample_q_bar)
    assert alpha_hat == pytest.approx(0.05, abs=0.05)
    assert beta_hat == pytest.approx(0.9, abs=0.1)
    assert np.isfinite(ll)


def test_optimizer_respects_alpha_plus_beta_strict_one() -> None:
    rng = np.random.default_rng(1)
    z = rng.standard_normal((500, 2))
    sample_q_bar = np.corrcoef(z, rowvar=False)
    assert isinstance(sample_q_bar, np.ndarray)
    alpha_hat, beta_hat, _ = optimize_cdcc_params(z, q_bar=sample_q_bar)
    assert alpha_hat + beta_hat < 1.0
    assert alpha_hat >= 0.0
    assert beta_hat >= 0.0


def test_optimizer_raises_on_non_pd_q_bar() -> None:
    q_bar = np.array([[1.0, 1.5], [1.5, 1.0]])  # not PD
    rng = np.random.default_rng(2)
    z = rng.standard_normal((200, 2))
    with pytest.raises(DCCOptimizationFailed):
        optimize_cdcc_params(z, q_bar=q_bar)
