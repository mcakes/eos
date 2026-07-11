"""Recovery test for the realized kernel estimator on simulated noisy data.

Validates BNHLS's theoretical claim: under iid microstructure noise, the
naive realized variance is biased upward by ~2nω², while the realized
kernel with optimal bandwidth produces an estimate close to the true
integrated covariance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eos.analytics.estimators.realized_kernel import realized_kernel_covariance


def _simulate_noisy_log_prices(
    *, n: int, sigma_signal: float, sigma_noise: float, seed: int,
) -> pd.DataFrame:
    """Simulate two correlated Brownian motions in log-prices, observed with
    iid Gaussian microstructure noise. Returns are differences of noisy log-
    prices and inherit MA(1) structure."""
    rng = np.random.default_rng(seed)
    cov_signal = sigma_signal**2 * np.array([[1.0, 0.5], [0.5, 1.0]])
    signal_increments = rng.multivariate_normal(
        mean=np.zeros(2), cov=cov_signal, size=n,
    )
    log_prices_clean = np.cumsum(signal_increments, axis=0)
    noise = rng.normal(0, sigma_noise, size=(n + 1, 2))
    log_prices_noisy = np.vstack([np.zeros((1, 2)), log_prices_clean]) + noise
    noisy_returns = np.diff(log_prices_noisy, axis=0)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1s", tz="UTC")
    return pd.DataFrame(noisy_returns, index=idx, columns=["A", "B"])


def test_naive_sample_cov_is_biased_upward_on_diagonal() -> None:
    """Sample cov diagonal is roughly true_var + 2·ω² (under iid noise model)."""
    n = 5000
    sigma_signal = 0.0001
    sigma_noise = 0.0005
    rets = _simulate_noisy_log_prices(
        n=n, sigma_signal=sigma_signal, sigma_noise=sigma_noise, seed=0,
    )
    arr = rets.to_numpy(dtype=float)
    sample_cov = arr.T @ arr / n
    true_var = sigma_signal**2
    assert sample_cov[0, 0] > 3 * true_var
    assert sample_cov[1, 1] > 3 * true_var


def test_realized_kernel_recovers_diagonal_better_than_sample_cov() -> None:
    """The kernel with data-driven bandwidth should be much closer to the true
    signal variance than the naive sample cov is."""
    n = 5000
    sigma_signal = 0.0001
    sigma_noise = 0.0005
    rets = _simulate_noisy_log_prices(
        n=n, sigma_signal=sigma_signal, sigma_noise=sigma_noise, seed=1,
    )
    arr = rets.to_numpy(dtype=float)
    sample_cov = arr.T @ arr / n
    rk_cov = realized_kernel_covariance(rets, kernel="parzen", bandwidth=None)

    true_var = sigma_signal**2
    sample_bias = abs(sample_cov[0, 0] - true_var)
    rk_bias = abs(rk_cov.iloc[0, 0] - true_var)

    # Kernel beats sample cov by at least 2x.
    assert rk_bias < sample_bias / 2


def test_realized_kernel_output_is_psd_on_noisy_data() -> None:
    rets = _simulate_noisy_log_prices(
        n=5000, sigma_signal=0.0001, sigma_noise=0.0005, seed=2,
    )
    rk_cov = realized_kernel_covariance(rets, kernel="parzen", bandwidth=None)
    eigs = np.linalg.eigvalsh(rk_cov.to_numpy())
    assert (eigs >= -1e-10).all()
