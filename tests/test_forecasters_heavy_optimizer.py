import numpy as np
import pytest

from eos.analytics.estimators.exceptions import HEAVYOptimizationFailed
from eos.analytics.forecasters._heavy_optimizer import (
    fit_h_equation,
    fit_m_equation,
)
from eos.analytics.forecasters._heavy_recursion import (
    covariance_target,
    heavy_step,
)


def _simulate_h_path(
    *, n: int, alpha: float, beta: float, h_bar: np.ndarray, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate (daily_returns, rc_history) under known H dynamics.
    Returns are r_t ~ N(0, H_t) where H_t follows the HEAVY recursion
    driven by the previous RC. RC is taken as r_t * r_t' (a noisy proxy for
    the integrated cov)."""
    rng = np.random.default_rng(seed)
    p = h_bar.shape[0]
    h_t = h_bar.copy()
    rc_hist = np.empty((n, p, p))
    rets = np.empty((n, p))
    for t in range(n):
        r = rng.multivariate_normal(np.zeros(p), h_t)
        rets[t] = r
        rc = np.outer(r, r)
        rc_hist[t] = rc
        h_t = heavy_step(h_t, rc, target=h_bar, alpha=alpha, beta=beta)
    return rets, rc_hist


def _simulate_m_path(
    *, n: int, alpha: float, beta: float, m_bar: np.ndarray, seed: int,
) -> np.ndarray:
    """Simulate an RC series under known M dynamics. RC_t is sampled around
    M_t with mild noise."""
    rng = np.random.default_rng(seed)
    p = m_bar.shape[0]
    m_t = m_bar.copy()
    rc_hist = np.empty((n, p, p))
    for t in range(n):
        # Wishart-like sample: small-df Wishart approximated as
        # M_t + symmetric Gaussian noise, then PD-projected via outer-product
        a = rng.standard_normal((p, p))
        sym_noise = 0.05 * (a + a.T) / 2
        rc = m_t + sym_noise @ sym_noise.T
        rc_hist[t] = rc
        m_t = heavy_step(m_t, rc, target=m_bar, alpha=alpha, beta=beta)
    return rc_hist


def test_fit_h_recovers_known_alpha_beta() -> None:
    h_bar = np.array([[1.0, 0.3], [0.3, 1.0]])
    rets, rc_hist = _simulate_h_path(
        n=2000, alpha=0.05, beta=0.9, h_bar=h_bar, seed=0,
    )
    h_bar_hat = covariance_target(rc_hist)
    alpha_hat, beta_hat, ll = fit_h_equation(rets, rc_hist, h_bar=h_bar_hat)
    assert alpha_hat == pytest.approx(0.05, abs=0.05)
    assert beta_hat == pytest.approx(0.9, abs=0.1)
    assert np.isfinite(ll)


def test_fit_h_respects_feasibility() -> None:
    rng = np.random.default_rng(1)
    n, p = 200, 2
    rets = rng.standard_normal((n, p))
    rc_hist = np.stack([np.eye(p) for _ in range(n)])
    h_bar = covariance_target(rc_hist)
    alpha_hat, beta_hat, _ = fit_h_equation(rets, rc_hist, h_bar=h_bar)
    assert alpha_hat + beta_hat < 1.0
    assert alpha_hat >= 0.0
    assert beta_hat >= 0.0


def test_fit_m_recovers_known_alpha_beta() -> None:
    m_bar = np.array([[1.0, 0.2], [0.2, 1.0]])
    rc_hist = _simulate_m_path(
        n=2000, alpha=0.05, beta=0.9, m_bar=m_bar, seed=0,
    )
    m_bar_hat = covariance_target(rc_hist)
    alpha_hat, beta_hat, ll = fit_m_equation(rc_hist, m_bar=m_bar_hat)
    assert alpha_hat == pytest.approx(0.05, abs=0.1)
    assert beta_hat == pytest.approx(0.9, abs=0.15)
    assert np.isfinite(ll)


def test_fit_h_raises_on_non_pd_h_bar() -> None:
    rets = np.zeros((50, 2))
    rc_hist = np.stack([np.eye(2) for _ in range(50)])
    h_bar = np.array([[1.0, 1.5], [1.5, 1.0]])  # not PD
    with pytest.raises(HEAVYOptimizationFailed):
        fit_h_equation(rets, rc_hist, h_bar=h_bar)


def test_fit_m_raises_on_non_pd_m_bar() -> None:
    rc_hist = np.stack([np.eye(2) for _ in range(50)])
    m_bar = np.array([[1.0, 1.5], [1.5, 1.0]])  # not PD
    with pytest.raises(HEAVYOptimizationFailed):
        fit_m_equation(rc_hist, m_bar=m_bar)
