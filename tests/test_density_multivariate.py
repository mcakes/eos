"""Tests for eos.analytics.density.multivariate.MultivariateDensityForecast."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula
from eos.analytics.density.multivariate import MultivariateDensityForecast


def _default_mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _gaussian_collapse_mixing(eps: float = 1e-7) -> MVMixingDistribution:
    """Mixing concentrated on w=1 so NMVM logpdf collapses to Gaussian."""
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([eps, 1.0 - 2 * eps, eps]),
    )


def _d3_forecast(
    *, mu: np.ndarray, sigma: np.ndarray, correlation: np.ndarray,
    gamma: np.ndarray | None = None,
    mixing: MVMixingDistribution | None = None,
) -> MultivariateDensityForecast:
    if gamma is None:
        gamma = np.zeros(3)
    if mixing is None:
        mixing = _gaussian_collapse_mixing()
    return MultivariateDensityForecast(
        symbols=("SPX", "RUT", "NDX"),
        mu=mu, sigma=sigma,
        copula=NMVMCopula(
            correlation=correlation, gamma=gamma, mixing=mixing,
        ),
    )


class TestMultivariateDensityForecastConstruction:
    def test_valid_d3(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        assert f.d == 3
        assert f.symbols == ("SPX", "RUT", "NDX")

    def test_rejects_mu_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="mu"):
            MultivariateDensityForecast(
                symbols=("A", "B", "C"),
                mu=np.zeros(2),
                sigma=np.ones(3),
                copula=NMVMCopula(
                    correlation=np.eye(3), gamma=np.zeros(3),
                    mixing=_default_mixing(),
                ),
            )

    def test_rejects_sigma_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="sigma"):
            MultivariateDensityForecast(
                symbols=("A", "B", "C"),
                mu=np.zeros(3),
                sigma=np.ones(2),
                copula=NMVMCopula(
                    correlation=np.eye(3), gamma=np.zeros(3),
                    mixing=_default_mixing(),
                ),
            )

    def test_rejects_symbols_vs_copula_d_mismatch(self) -> None:
        with pytest.raises(ValueError, match=r"copula\.d"):
            MultivariateDensityForecast(
                symbols=("A", "B"),
                mu=np.zeros(2),
                sigma=np.ones(2),
                copula=NMVMCopula(
                    correlation=np.eye(3), gamma=np.zeros(3),
                    mixing=_default_mixing(),
                ),
            )

    def test_rejects_nonpositive_sigma(self) -> None:
        with pytest.raises(ValueError, match="sigma"):
            MultivariateDensityForecast(
                symbols=("A", "B", "C"),
                mu=np.zeros(3),
                sigma=np.array([1.0, 0.0, 1.0]),
                copula=NMVMCopula(
                    correlation=np.eye(3), gamma=np.zeros(3),
                    mixing=_default_mixing(),
                ),
            )

    def test_rejects_empty_symbol(self) -> None:
        with pytest.raises(ValueError, match="symbol"):
            MultivariateDensityForecast(
                symbols=("A", "", "C"),
                mu=np.zeros(3), sigma=np.ones(3),
                copula=NMVMCopula(
                    correlation=np.eye(3), gamma=np.zeros(3),
                    mixing=_default_mixing(),
                ),
            )

    def test_rejects_duplicate_symbols(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            MultivariateDensityForecast(
                symbols=("A", "A", "C"),
                mu=np.zeros(3), sigma=np.ones(3),
                copula=NMVMCopula(
                    correlation=np.eye(3), gamma=np.zeros(3),
                    mixing=_default_mixing(),
                ),
            )


class TestMultivariateDensityForecastLogpdf:
    def test_scalar_input_returns_float(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        result = f.logpdf(np.array([0.0, 0.0, 0.0]))
        assert isinstance(result, (float, np.floating))

    def test_batch_input_returns_array(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        x = np.zeros((5, 3))
        result = f.logpdf(x)
        assert result.shape == (5,)

    def test_rejects_dim_mismatch(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        with pytest.raises(ValueError, match="d=3"):
            f.logpdf(np.zeros(2))

    def test_rejects_non_finite_input(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        with pytest.raises(ValueError, match="finite"):
            f.logpdf(np.array([0.0, np.nan, 0.0]))

    def test_gaussian_collapse_matches_mvn_oracle(self) -> None:
        """Independent oracle: when NMVM collapses to Gaussian (γ=0, π
        concentrated on w=1), the joint density equals
        scipy.stats.multivariate_normal(mu, Σ_full) where
        Σ_full = diag(σ) · ρ · diag(σ)."""
        rho = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.2],
            [0.3, 0.2, 1.0],
        ])
        sigma = np.array([0.2, 0.3, 0.25])
        mu = np.array([0.01, -0.005, 0.02])
        f = _d3_forecast(
            mu=mu, sigma=sigma, correlation=rho,
            gamma=np.zeros(3),
            mixing=_gaussian_collapse_mixing(eps=1e-7),
        )
        full_cov = np.diag(sigma) @ rho @ np.diag(sigma)
        mvn = multivariate_normal(mean=mu, cov=full_cov)
        rng = np.random.default_rng(0)
        for _ in range(10):
            x = mu + sigma * rng.standard_normal(3)
            got = float(f.logpdf(x))
            expected = float(mvn.logpdf(x))
            assert got == pytest.approx(expected, abs=1e-3)


class TestMultivariateDensityForecastSample:
    def test_shape(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        rng = np.random.default_rng(0)
        x = f.sample(200, rng)
        assert x.shape == (200, 3)

    def test_reproducibility(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        x1 = f.sample(100, np.random.default_rng(42))
        x2 = f.sample(100, np.random.default_rng(42))
        np.testing.assert_array_equal(x1, x2)

    def test_rejects_nonpositive_n(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="n"):
            f.sample(0, rng)


class TestMultivariateDensityForecastMarginalQuantile:
    def test_median_returns_mu(self) -> None:
        mu = np.array([1.0, 2.0, 3.0])
        sigma = np.array([0.5, 0.6, 0.7])
        f = _d3_forecast(
            mu=mu, sigma=sigma, correlation=np.eye(3),
        )
        assert f.marginal_quantile("SPX", 0.5) == pytest.approx(1.0, abs=1e-12)
        assert f.marginal_quantile("RUT", 0.5) == pytest.approx(2.0, abs=1e-12)
        assert f.marginal_quantile("NDX", 0.5) == pytest.approx(3.0, abs=1e-12)

    def test_q_975_returns_mu_plus_1_96_sigma(self) -> None:
        mu = np.zeros(3)
        sigma = np.array([1.0, 2.0, 0.5])
        f = _d3_forecast(
            mu=mu, sigma=sigma, correlation=np.eye(3),
        )
        for i, sym in enumerate(("SPX", "RUT", "NDX")):
            assert f.marginal_quantile(sym, 0.975) == pytest.approx(
                sigma[i] * 1.959963984540054, abs=1e-6,
            )

    def test_rejects_unknown_symbol(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        with pytest.raises(ValueError, match="BTC"):
            f.marginal_quantile("BTC", 0.5)

    def test_rejects_q_out_of_range(self) -> None:
        f = _d3_forecast(
            mu=np.zeros(3), sigma=np.ones(3),
            correlation=np.eye(3),
        )
        with pytest.raises(ValueError, match="q"):
            f.marginal_quantile("SPX", 0.0)
        with pytest.raises(ValueError, match="q"):
            f.marginal_quantile("SPX", 1.0)
        with pytest.raises(ValueError, match="q"):
            f.marginal_quantile("SPX", 1.5)
