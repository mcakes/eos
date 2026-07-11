import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.realized_kernel import realized_kernel_covariance


def _returns(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        rng.normal(0, 0.01, size=(n, 3)),
        index=idx,
        columns=["A", "B", "C"],
    )


def test_h_zero_equals_sample_cov_with_ddof_zero() -> None:
    rets = _returns(n=100)
    out = realized_kernel_covariance(rets, kernel="parzen", bandwidth=0)
    arr = rets.to_numpy(dtype=float)
    expected = arr.T @ arr / arr.shape[0]
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-12)


def test_output_is_psd_with_h_positive() -> None:
    rets = _returns(n=200)
    out = realized_kernel_covariance(rets, kernel="parzen", bandwidth=10)
    eigs = np.linalg.eigvalsh(out.to_numpy())
    assert (eigs >= -1e-10).all()


def test_output_preserves_symbol_index() -> None:
    rets = _returns(n=100)
    out = realized_kernel_covariance(rets, kernel="parzen", bandwidth=5)
    assert list(out.columns) == ["A", "B", "C"]
    assert list(out.index) == ["A", "B", "C"]


def test_output_is_symmetric() -> None:
    rets = _returns(n=100)
    out = realized_kernel_covariance(rets, kernel="parzen", bandwidth=5)
    np.testing.assert_allclose(out.to_numpy(), out.to_numpy().T, rtol=1e-12)


def test_data_driven_bandwidth_default() -> None:
    """When bandwidth=None, the function uses optimal_bandwidth(returns)."""
    rets = _returns(n=500)
    out = realized_kernel_covariance(rets, kernel="parzen", bandwidth=None)
    eigs = np.linalg.eigvalsh(out.to_numpy())
    assert (eigs >= -1e-10).all()
    # On clean data, optimal H is tiny → result is close to sample cov
    arr = rets.to_numpy(dtype=float)
    sample = arr.T @ arr / arr.shape[0]
    np.testing.assert_allclose(out.to_numpy(), sample, atol=1e-3)


def test_rejects_non_finite_input() -> None:
    rets = _returns()
    rets.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        realized_kernel_covariance(rets)


def test_rejects_negative_bandwidth() -> None:
    rets = _returns()
    with pytest.raises(ValueError, match="bandwidth"):
        realized_kernel_covariance(rets, bandwidth=-1)


def test_rejects_unknown_kernel() -> None:
    rets = _returns()
    with pytest.raises(ValueError, match="kernel"):
        realized_kernel_covariance(rets, kernel="bogus", bandwidth=5)


def test_rejects_bandwidth_at_or_above_n() -> None:
    rets = _returns(n=20)
    with pytest.raises(ValueError, match="bandwidth"):
        realized_kernel_covariance(rets, bandwidth=20)


def test_rejects_too_few_observations() -> None:
    idx = pd.date_range("2024-01-02 09:30", periods=1, freq="1min", tz="UTC")
    rets = pd.DataFrame({"A": [0.01]}, index=idx)
    with pytest.raises(ValueError, match="observations"):
        realized_kernel_covariance(rets, bandwidth=0)


def test_refresh_time_no_op_on_aligned_data() -> None:
    """When refresh_time=True on already-aligned data, the result is identical
    to refresh_time=False (the alignment step is a no-op)."""
    rets = _returns(n=100)
    out_with = realized_kernel_covariance(rets, bandwidth=5, refresh_time=True)
    out_without = realized_kernel_covariance(rets, bandwidth=5, refresh_time=False)
    np.testing.assert_allclose(out_with.to_numpy(), out_without.to_numpy())
