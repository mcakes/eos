from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.base import CovarianceEstimator, FittedCovariance
from eos.analytics.estimators.eigenvalue_clipped import (
    EigenvalueClippedCovariance,
    _FittedClipped,
)


def _make_returns(rng: np.random.Generator, t: int, n: int) -> pd.DataFrame:
    x = rng.standard_normal((t, n))
    return pd.DataFrame(x, columns=[f"C{i}" for i in range(n)])


def test_implements_covariance_estimator_protocol() -> None:
    est = EigenvalueClippedCovariance()
    assert isinstance(est, CovarianceEstimator)


def test_fit_returns_fitted_covariance() -> None:
    rng = np.random.default_rng(0)
    returns = _make_returns(rng, t=200, n=5)
    fit = EigenvalueClippedCovariance().fit(returns)
    assert isinstance(fit, _FittedClipped)
    assert isinstance(fit, FittedCovariance)
    assert fit.covariance.shape == (5, 5)
    assert fit.correlation.shape == (5, 5)
    assert fit.n_obs == 200
    assert list(fit.covariance.columns) == [f"C{i}" for i in range(5)]


def test_covariance_is_psd() -> None:
    rng = np.random.default_rng(1)
    returns = _make_returns(rng, t=200, n=10)
    fit = EigenvalueClippedCovariance().fit(returns)
    eigs = np.linalg.eigvalsh(fit.covariance.to_numpy())
    assert (eigs > 0).all()


def test_clips_bulk_to_constant() -> None:
    """For pure-noise returns (q small enough that MP bulk is well-defined),
    all clipped eigenvalues should be ≈ equal to one another (within
    floating-point tolerance), because every eigenvalue lands in the bulk."""
    rng = np.random.default_rng(2)
    returns = _make_returns(rng, t=2000, n=10)
    fit = EigenvalueClippedCovariance().fit(returns)
    eigs = np.linalg.eigvalsh(fit.covariance.to_numpy())
    # All eigenvalues land in MP bulk → all clipped to bulk_avg
    assert eigs.max() - eigs.min() < 1e-10


def test_keeps_signal_eigenvalues_above_mp_edge() -> None:
    """Construct returns with one strong common factor → top eigenvalue
    should escape the MP bulk and survive clipping."""
    rng = np.random.default_rng(3)
    n = 20
    t = 500
    factor = rng.standard_normal(t)
    loadings = rng.uniform(0.5, 1.0, n)
    idio = rng.standard_normal((t, n)) * 0.3
    x = factor[:, None] * loadings[None, :] + idio
    returns = pd.DataFrame(x, columns=[f"C{i}" for i in range(n)])
    fit = EigenvalueClippedCovariance().fit(returns)
    eigs = np.linalg.eigvalsh(fit.covariance.to_numpy())
    # Top eigenvalue (signal) should be much larger than the bulk
    assert eigs[-1] > 5.0 * eigs[0]


def test_n_signal_keep_forces_top_k_as_signal() -> None:
    """Even on pure-noise returns, n_signal_keep=2 should preserve the top
    two raw sample eigenvalues."""
    rng = np.random.default_rng(4)
    returns = _make_returns(rng, t=300, n=10)
    raw_cov = np.cov(returns.to_numpy(), rowvar=False, ddof=1)
    raw_eigs = np.linalg.eigvalsh(raw_cov)
    fit = EigenvalueClippedCovariance(n_signal_keep=2).fit(returns)
    clipped_eigs = np.linalg.eigvalsh(fit.covariance.to_numpy())
    # Top two clipped eigenvalues match the top two raw sample eigenvalues
    np.testing.assert_allclose(clipped_eigs[-2:], raw_eigs[-2:], rtol=1e-10)


def test_rejects_t_below_n_plus_2() -> None:
    rng = np.random.default_rng(5)
    returns = _make_returns(rng, t=4, n=5)
    with pytest.raises(ValueError, match="T >= N \\+ 2"):
        EigenvalueClippedCovariance().fit(returns)


def test_rejects_non_finite_input() -> None:
    rng = np.random.default_rng(6)
    returns = _make_returns(rng, t=50, n=5)
    returns.iloc[3, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        EigenvalueClippedCovariance().fit(returns)


def test_rejects_empty_input() -> None:
    returns = pd.DataFrame()
    with pytest.raises(ValueError, match="non-empty"):
        EigenvalueClippedCovariance().fit(returns)


def test_rejects_n_signal_keep_at_or_above_n() -> None:
    rng = np.random.default_rng(7)
    returns = _make_returns(rng, t=200, n=5)
    with pytest.raises(ValueError, match="must be < N"):
        EigenvalueClippedCovariance(n_signal_keep=5).fit(returns)
    with pytest.raises(ValueError, match="must be < N"):
        EigenvalueClippedCovariance(n_signal_keep=10).fit(returns)
