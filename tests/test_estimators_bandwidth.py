import numpy as np
import pandas as pd

from eos.analytics.estimators._bandwidth import _BandwidthResult, optimal_bandwidth


def _aligned_clean_returns(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Simulated zero-mean Gaussian returns — no microstructure noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")
    sigma = 0.001
    return pd.DataFrame(
        {"AAPL": rng.normal(0, sigma, size=n),
         "MSFT": rng.normal(0, sigma, size=n)},
        index=idx,
    )


def _noisy_tick_returns(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Simulated returns with microstructure noise: signal + iid Gaussian noise
    on log-prices, differenced to returns. Returns inherit MA(1) structure."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1s", tz="UTC")
    sigma_signal = 0.0001
    sigma_noise = 0.0005   # 5x signal — substantial noise
    signal = rng.normal(0, sigma_signal, size=n)
    noise = rng.normal(0, sigma_noise, size=n + 1)
    # noisy log-price = cumsum(signal) + noise; noisy return = diff(noisy log-price)
    noisy_returns = signal + np.diff(noise)
    return pd.DataFrame({"AAPL": noisy_returns, "MSFT": noisy_returns}, index=idx)


def test_bandwidth_result_has_expected_fields() -> None:
    rets = _aligned_clean_returns()
    result = optimal_bandwidth(rets)
    assert isinstance(result, _BandwidthResult)
    assert isinstance(result.H, int)
    assert isinstance(result.noise_variance, float)
    assert isinstance(result.integrated_quarticity, float)
    assert result.H >= 0


def test_bandwidth_small_on_aligned_clean_data() -> None:
    """Aligned 1-min synthetic returns have ~no microstructure noise →
    estimated noise variance is tiny → optimal H stays small relative to n.
    Loose bound: the assertion captures 'kernel doesn't blow up on clean
    data', not an exact analytic value (finite-sample noise produces small
    nonzero ω̂² that scales H above 0)."""
    rets = _aligned_clean_returns(n=2000, seed=0)
    result = optimal_bandwidth(rets)
    assert result.H <= 20


def test_bandwidth_larger_on_noisy_tick_data() -> None:
    """Substantially noisy data → estimated noise variance is much larger →
    optimal H is larger."""
    clean = optimal_bandwidth(_aligned_clean_returns(n=5000, seed=0))
    noisy = optimal_bandwidth(_noisy_tick_returns(n=5000, seed=0))
    assert noisy.H > clean.H
    assert noisy.noise_variance > clean.noise_variance


def test_bandwidth_clips_negative_noise_variance_at_zero() -> None:
    """Finite-sample lag-1 autocovariance can be positive (would imply
    negative ω̂²); the estimator must clip at 0."""
    rets = _aligned_clean_returns(n=500, seed=42)
    result = optimal_bandwidth(rets)
    assert result.noise_variance >= 0.0


def test_bandwidth_handles_minimal_input() -> None:
    """Two observations is the smallest case where lag-1 autocov is defined."""
    idx = pd.date_range("2024-01-02 09:30", periods=2, freq="1min", tz="UTC")
    rets = pd.DataFrame({"AAPL": [0.01, 0.02], "MSFT": [0.01, 0.02]}, index=idx)
    result = optimal_bandwidth(rets)
    assert result.H >= 0
