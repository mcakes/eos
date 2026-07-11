import numpy as np
import pandas as pd
import pytest

from eos.analytics.copulas.gaussian import GaussianCopula
from eos.analytics.copulas.student_t import StudentTCopula
from eos.analytics.density.pairwise import BivariateDensityForecast
from eos.analytics.forecasters.pair_copula_garch import (
    PairCopulaGARCHForecaster,
    _FittedPairCopulaGARCH,
)


def _simulate_pair(
    *, rho: float = 0.4, n: int = 1500, seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
    # Per-leg GARCH-like volatility paths so the data is not iid Gaussian.
    omega, a, b = 0.02, 0.05, 0.9
    out = np.zeros((n, 2))
    h = np.array([omega / (1 - a - b), omega / (1 - a - b)])
    for t in range(n):
        out[t] = z[t] * np.sqrt(h)
        h = omega + a * out[t] ** 2 + b * h
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(out, index=idx, columns=["A", "B"])


def test_fit_returns_fitted_pair_copula_garch() -> None:
    returns = _simulate_pair()
    fit = PairCopulaGARCHForecaster(copula_kind="gaussian").fit(returns)
    assert isinstance(fit, _FittedPairCopulaGARCH)
    assert fit.symbol_a == "A"
    assert fit.symbol_b == "B"
    assert fit.n_obs == len(returns)
    assert fit.copula_kind == "gaussian"


def test_fit_rejects_returns_with_wrong_column_count() -> None:
    bad = pd.DataFrame(
        {"A": [0.01], "B": [0.02], "C": [0.03]},
        index=pd.to_datetime(["2024-01-01"]),
    )
    with pytest.raises(ValueError, match="exactly 2"):
        PairCopulaGARCHForecaster(copula_kind="gaussian").fit(bad)


def test_fit_rejects_non_finite_returns() -> None:
    bad = pd.DataFrame(
        {"A": [0.01, np.nan], "B": [0.02, 0.03]},
        index=pd.date_range("2024-01-01", periods=2),
    )
    with pytest.raises(ValueError, match="finite"):
        PairCopulaGARCHForecaster(copula_kind="gaussian").fit(bad)


def test_forecast_path_yields_density_objects_with_gaussian_copula() -> None:
    returns = _simulate_pair()
    train, test = returns.iloc[:1200], returns.iloc[1200:]
    forecaster = PairCopulaGARCHForecaster(copula_kind="gaussian")
    fit = forecaster.fit(train)
    pairs = list(forecaster.forecast_path(fit, test))
    assert len(pairs) == len(test)
    for _ts, density in pairs:
        assert isinstance(density, BivariateDensityForecast)
        assert isinstance(density.copula, GaussianCopula)
        assert density.sigma_a > 0 and density.sigma_b > 0


def test_forecast_path_yields_student_t_copula_when_configured() -> None:
    returns = _simulate_pair()
    train, test = returns.iloc[:1200], returns.iloc[1200:]
    forecaster = PairCopulaGARCHForecaster(copula_kind="student_t")
    fit = forecaster.fit(train)
    pairs = list(forecaster.forecast_path(fit, test))
    assert all(isinstance(d.copula, StudentTCopula) for _, d in pairs)


def test_forecast_path_rejects_mismatched_columns() -> None:
    returns = _simulate_pair()
    forecaster = PairCopulaGARCHForecaster(copula_kind="gaussian")
    fit = forecaster.fit(returns.iloc[:1200])
    bad = returns.iloc[1200:].rename(columns={"A": "X"})
    with pytest.raises(ValueError, match="columns"):
        list(forecaster.forecast_path(fit, bad))


def test_forecast_path_rejects_non_finite_observations() -> None:
    returns = _simulate_pair()
    forecaster = PairCopulaGARCHForecaster(copula_kind="gaussian")
    fit = forecaster.fit(returns.iloc[:1200])
    bad = returns.iloc[1200:].copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        list(forecaster.forecast_path(fit, bad))


@pytest.mark.parametrize("kind", [
    "gaussian", "student_t", "clayton", "clayton_180", "skew_t",
])
def test_forecast_path_for_each_kind_yields_finite_logpdf(kind: str) -> None:
    # Use a smaller n_train to keep skew-t fit time reasonable.
    returns = _simulate_pair(n=350)
    train, test = returns.iloc[:300], returns.iloc[300:]
    forecaster = PairCopulaGARCHForecaster(copula_kind=kind)
    fit = forecaster.fit(train)
    count = 0
    for ts, forecast in forecaster.forecast_path(fit, test):
        assert isinstance(forecast, BivariateDensityForecast)
        val = forecast.logpdf(0.0, 0.0)
        assert np.isfinite(val), f"logpdf is non-finite for kind={kind} at {ts}"
        count += 1
    assert count == len(test)


# ---------------------------------------------------------------------------
# NMVM tests
# ---------------------------------------------------------------------------

from eos.analytics.copulas.nmvm import MVMixingDistribution, NMVMCopula  # noqa: E402
from eos.analytics.forecasters.pair_copula_garch import (  # noqa: E402, F811
    PairCopulaGARCHForecaster,
)


def _mixing() -> MVMixingDistribution:
    return MVMixingDistribution(
        w_values=np.array([0.3, 1.0, 3.0]),
        pi_values=np.array([0.2, 0.7, 0.1]),
    )


def _synth_returns(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1.0, 0.4], [0.4, 1.0]], size=n)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame(0.01 * z, columns=["A", "B"], index=idx)


class TestPairCopulaGARCHNmvm:
    def test_init_nmvm_requires_mixing(self) -> None:
        with pytest.raises(ValueError, match="mixing"):
            PairCopulaGARCHForecaster(copula_kind="nmvm")

    def test_init_mixing_only_valid_for_nmvm(self) -> None:
        with pytest.raises(ValueError, match="mixing"):
            PairCopulaGARCHForecaster(
                copula_kind="gaussian", mixing=_mixing(),
            )

    def test_fit_returns_nmvm_fields(self) -> None:
        returns = _synth_returns(n=300)
        f = PairCopulaGARCHForecaster(copula_kind="nmvm", mixing=_mixing())
        fit = f.fit(returns)
        assert fit.copula_kind == "nmvm"
        assert fit.nmvm_mixing is not None
        assert fit.nmvm_gamma is not None
        assert fit.nmvm_correlation is not None

    def test_forecast_path_emits_static_nmvm_copula(self) -> None:
        returns = _synth_returns(n=300)
        train = returns.iloc[:200]
        test = returns.iloc[200:]
        f = PairCopulaGARCHForecaster(copula_kind="nmvm", mixing=_mixing())
        fit = f.fit(train)
        forecasts = list(f.forecast_path(fit, test))
        assert len(forecasts) == len(test)
        copulas = [fc[1].copula for fc in forecasts]
        assert all(isinstance(c, NMVMCopula) for c in copulas)
        for c in copulas[1:]:
            np.testing.assert_array_equal(c.gamma, copulas[0].gamma)
            np.testing.assert_array_equal(c.correlation, copulas[0].correlation)
        sigmas_a = [fc[1].sigma_a for fc in forecasts]
        assert len(set(sigmas_a)) > 1
