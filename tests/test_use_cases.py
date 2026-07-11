from __future__ import annotations

import pytest

from eos.application.use_cases.attribute_move import AttributeMove, AttributeMoveRequest
from eos.domain.instruments import equity
from tests.conftest import MARKET, TARGET, TECH, TRUE_BETAS, FakeMarketData


def _request(fake: FakeMarketData, **overrides: object) -> AttributeMoveRequest:
    defaults: dict[str, object] = {
        "target": TARGET,
        "factors": {"market": MARKET, "tech": TECH},
        "as_of": fake.prices.index[-1].date(),
    }
    return AttributeMoveRequest(**{**defaults, **overrides})  # type: ignore[arg-type]


def test_attribute_move_recovers_the_market_beta(fake_market: FakeMarketData) -> None:
    """Market is first in the orthogonalisation order, so it absorbs the tech
    factor's market component: its beta is the *total* market exposure, above
    the 1.10 direct loading."""
    result = AttributeMove(fake_market)(_request(fake_market, half_life=None))
    total_market = TRUE_BETAS[MARKET] + TRUE_BETAS[TECH] * 0.8
    assert result.exposures.betas["market"] == pytest.approx(total_market, abs=0.05)
    assert result.exposures.betas["tech"] == pytest.approx(TRUE_BETAS[TECH], abs=0.05)


def test_attribute_move_explains_almost_all_of_an_ordinary_move(
    fake_market: FakeMarketData,
) -> None:
    result = AttributeMove(fake_market)(_request(fake_market))
    assert result.exposures.r_squared > 0.95
    assert abs(result.residual) < abs(result.total_return)


def test_attribution_identity_survives_the_use_case(fake_market: FakeMarketData) -> None:
    result = AttributeMove(fake_market)(_request(fake_market))
    total = result.exposures.alpha + result.explained + result.residual
    assert total == pytest.approx(result.total_return, abs=1e-12)


def test_reversing_the_orthogonalisation_order_moves_the_attribution(
    fake_market: FakeMarketData,
) -> None:
    """Order is an economic choice, and it must visibly matter."""
    market_first = AttributeMove(fake_market)(_request(fake_market))
    tech_first = AttributeMove(fake_market)(
        _request(fake_market, orthogonalisation_order=["tech", "market"])
    )

    assert market_first.total_return == pytest.approx(tech_first.total_return)
    assert market_first.contributions["tech"] != pytest.approx(tech_first.contributions["tech"])


def test_target_cannot_be_its_own_factor(fake_market: FakeMarketData) -> None:
    with pytest.raises(ValueError, match="own factors"):
        AttributeMove(fake_market)(_request(fake_market, factors={"self": TARGET}))


def test_unknown_instrument_fails_loudly(fake_market: FakeMarketData) -> None:
    with pytest.raises(KeyError):
        AttributeMove(fake_market)(_request(fake_market, factors={"nope": equity("MISSING")}))


def test_non_trading_day_fails_loudly(fake_market: FakeMarketData) -> None:
    import datetime as dt

    saturday = dt.date(2023, 4, 1)
    assert saturday.weekday() == 5
    with pytest.raises(KeyError, match="not a trading day"):
        AttributeMove(fake_market)(_request(fake_market, as_of=saturday))
