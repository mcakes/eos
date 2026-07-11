from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd
import pytest

from eos.domain.instruments import AssetClass, InstrumentId, equity
from eos.domain.panels import BarField, BarPanel, ReturnKind, ReturnPanel
from eos.domain.timeframe import DateRange, Frequency
from eos.ports.market_data import Capabilities

MARKET = InstrumentId(AssetClass.EQUITY, "MKT")
TECH = InstrumentId(AssetClass.EQUITY, "TECH")
TARGET = InstrumentId(AssetClass.INDEX, "TGT")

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
        instruments: Sequence[InstrumentId],
        window: DateRange,
        frequency: Frequency,
        fields: Sequence[BarField] = (BarField.CLOSE,),
    ) -> BarPanel:
        self.capabilities.check(instruments, frequency, window)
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
# CovarianceMatrix built from it is PSD with InstrumentId identity intact.
COV_IDS = (equity("AAA"), equity("BBB"), equity("CCC"))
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
