from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date

import numpy as np
import pandas as pd
import pytest

from eos.domain.instruments import AssetClass
from eos.domain.panels import BarField, BarPanel, ReturnKind, ReturnPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities

MARKET = "MKT"
TECH = "TECH"
TARGET = "TGT"

TRUE_BETAS = {MARKET: 1.10, TECH: 0.40}


class FakeMarketData:
    """Implements `MarketDataPort` with a known factor structure.

    TGT is built as 1.10*MKT + 0.40*TECH + noise, so any attribution that works
    must recover those betas. TECH is itself correlated with MKT, which is the
    whole reason `orthogonalise` exists.
    """

    capabilities = Capabilities(
        frequencies=frozenset({Frequency.DAILY}),
        asset_classes=frozenset(AssetClass),
        fields=frozenset({BarField.CLOSE}),
        earliest=date(2000, 1, 1),
        point_in_time=False,
    )

    def __init__(self, n_days: int = 800, seed: int = 7, noise: float = 0.002) -> None:
        rng = np.random.default_rng(seed)
        index = pd.bdate_range("2021-01-04", periods=n_days)

        market = rng.normal(0.0002, 0.011, n_days)
        # TECH loads 0.8 on the market plus its own idiosyncratic component.
        tech = 0.8 * market + rng.normal(0.0, 0.008, n_days)
        target = TRUE_BETAS[MARKET] * market + TRUE_BETAS[TECH] * tech
        target += rng.normal(0.0, noise, n_days)

        self.returns = pd.DataFrame({MARKET: market, TECH: tech, TARGET: target}, index=index)
        self.prices = 100.0 * np.exp(self.returns.cumsum())

    def bars(
        self,
        instruments: Sequence[str],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        self.capabilities.check(frequency, window)
        frame = self.prices.loc[
            (self.prices.index >= pd.Timestamp(window.start))
            & (self.prices.index < pd.Timestamp(window.end)),
            list(instruments),
        ]
        frame = frame.copy()
        frame.columns = pd.MultiIndex.from_tuples([(i, BarField.CLOSE) for i in instruments])
        return BarPanel(frame=frame, frequency=frequency)


@pytest.fixture
def fake_market() -> FakeMarketData:
    return FakeMarketData()


# A known covariance DGP for the covariance/forecasting stack (ported from covmgr).
# Returns are drawn i.i.d. from `COV_TRUE`, so a good estimator recovers it and any
# CovarianceMatrix built from it is PSD with symbol identity intact.
COV_IDS = ("AAA", "BBB", "CCC")
COV_TRUE = np.array(
    [
        [4.0e-4, 1.2e-4, 6.0e-5],
        [1.2e-4, 9.0e-4, 1.5e-4],
        [6.0e-5, 1.5e-4, 1.6e-3],
    ]
)


@pytest.fixture
def known_covariance_panel() -> ReturnPanel:
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2022-01-03", periods=600)
    draws = rng.multivariate_normal(np.zeros(3), COV_TRUE, size=600)
    frame = pd.DataFrame(draws, index=index, columns=list(COV_IDS))
    return ReturnPanel(frame=frame, frequency=Frequency.DAILY, kind=ReturnKind.LOG)


# ---- The nested constant-parameter null, for dynamic-copula recursion tests ----
#
# A dynamic copula recursion (Patton-style) nests a *constant-parameter* copula:
# set alpha = 0 and the dependence parameter stops responding to psi_t. So the
# honest question "did the fitter actually learn the dynamics, or did it just
# find the average level?" is a likelihood-ratio test against that null.
#
# This matters because parameter tolerances alone cannot answer it. omega is only
# weakly identified when beta -> 1 (omega and the long-run level are near-
# collinear), so no defensible single-sample tolerance on omega can exclude
# omega = 0 — which is why the tolerances in these tests drifted so wide that a
# fitter returning alpha = 0 would sail through. The LR statistic separates
# cleanly where the tolerances cannot: measured across seeds it runs 24-166 on
# genuinely time-varying data and 0.0-0.8 on constant-parameter data.


def constant_copula_max_log_likelihood(
    u: np.ndarray,
    v: np.ndarray,
    build: Callable[..., object],
    x0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
) -> float:
    """Maximised log-likelihood of the constant-parameter copula `build(*params)`.

    The null model a dynamic recursion must beat. `build` takes the constant
    dependence parameter(s) and returns a copula exposing `logpdf_uv`.
    """
    from scipy.optimize import minimize

    def negative_log_likelihood(params: np.ndarray) -> float:
        try:
            copula = build(*params)
        except ValueError:
            return 1e12
        total = sum(
            copula.logpdf_uv(float(a), float(b))  # type: ignore[attr-defined]
            for a, b in zip(u, v, strict=True)
        )
        return -total if np.isfinite(total) else 1e12

    result = minimize(
        negative_log_likelihood, x0=np.asarray(x0, dtype=float),
        bounds=list(bounds), method="L-BFGS-B",
    )
    return -float(result.fun)


def likelihood_ratio(dynamic_log_likelihood: float, null_log_likelihood: float) -> float:
    """2*(ll_dynamic - ll_null). Two extra free parameters, so ~chi2_2 under the
    null: 13.8 at p=0.001. The tests below require > 15, which every dynamic fit
    clears by a wide margin while constant-parameter data never approaches it."""
    return 2.0 * (dynamic_log_likelihood - null_log_likelihood)
