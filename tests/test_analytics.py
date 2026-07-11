from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.attribution import (
    InsufficientHistory,
    attribute,
    estimate_exposures,
    training_window,
)
from eos.analytics.factor_models.observed import (
    fit_orthogonaliser,
    observed_factors,
    orthogonalise,
)
from eos.analytics.factor_models.statistical import fit_pca
from eos.analytics.regression import RankDeficient, weighted_ols
from eos.analytics.returns import exponential_weights, log_returns
from eos.domain.factors import FactorReturns
from eos.domain.instruments import equity
from eos.domain.panels import PricePanel, ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency
from tests.conftest import MARKET, TARGET, TECH, TRUE_BETAS, FakeMarketData


def test_log_returns_are_additive_over_time() -> None:
    index = pd.bdate_range("2024-01-01", periods=5)
    prices = PricePanel(
        frame=pd.DataFrame({equity("A"): [100.0, 110.0, 99.0, 120.0, 130.0]}, index=index),
        frequency=Frequency.DAILY,
    )
    returns = log_returns(prices)
    assert returns.kind is ReturnKind.LOG
    total = returns.frame[equity("A")].sum()
    assert total == pytest.approx(np.log(130.0 / 100.0))


def test_exponential_weights_halve_at_the_half_life() -> None:
    w = exponential_weights(100, half_life=10)
    assert w.sum() == pytest.approx(1.0)
    assert w[-11] / w[-1] == pytest.approx(0.5)


def test_equal_weights_when_no_half_life() -> None:
    assert exponential_weights(4, None) == pytest.approx(np.full(4, 0.25))


def test_weighted_ols_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 2))
    y = 3.0 + 1.5 * x[:, 0] - 0.7 * x[:, 1] + rng.normal(scale=0.01, size=500)
    fit = weighted_ols(y, x)
    assert fit.alpha == pytest.approx(3.0, abs=0.01)
    assert fit.beta == pytest.approx([1.5, -0.7], abs=0.01)
    assert fit.r_squared > 0.99


def test_weighted_ols_refuses_collinear_factors() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    x = np.column_stack([a, a * 2.0])  # perfectly collinear
    with pytest.raises(RankDeficient):
        weighted_ols(rng.normal(size=200), x)


def test_weighted_ols_needs_more_observations_than_parameters() -> None:
    with pytest.raises(ValueError, match="need more than"):
        weighted_ols(np.zeros(3), np.zeros((3, 2)))


def _factors(fake: FakeMarketData) -> FactorReturns:
    panel = ReturnPanel(frame=fake.returns, frequency=Frequency.DAILY)
    return observed_factors(panel, {"market": MARKET, "tech": TECH})


def test_orthogonalise_produces_uncorrelated_factors(fake_market: FakeMarketData) -> None:
    raw = _factors(fake_market)
    assert abs(raw.frame.corr().loc["market", "tech"]) > 0.5  # collinear by construction

    ortho = orthogonalise(raw, ["market", "tech"])
    assert ortho.frame.corr().loc["market", "tech"] == pytest.approx(0.0, abs=1e-10)
    # The first factor is untouched; only later ones are residualised.
    pd.testing.assert_series_equal(ortho.frame["market"], raw.frame["market"])


def test_orthogonalise_preserves_factor_means(fake_market: FakeMarketData) -> None:
    raw = _factors(fake_market)
    ortho = orthogonalise(raw, ["market", "tech"])
    assert ortho.frame["tech"].mean() == pytest.approx(raw.frame["tech"].mean())


def test_orthogonalise_requires_a_permutation(fake_market: FakeMarketData) -> None:
    with pytest.raises(ValueError, match="permutation"):
        orthogonalise(_factors(fake_market), ["market"])


def test_fitted_basis_reproduces_in_sample_orthogonalisation(fake_market: FakeMarketData) -> None:
    raw = _factors(fake_market)
    basis = fit_orthogonaliser(raw, ["market", "tech"])
    pd.testing.assert_frame_equal(
        basis.apply(raw).frame, orthogonalise(raw, ["market", "tech"]).frame
    )


def test_fitted_basis_does_not_depend_on_data_it_was_not_fitted_on(
    fake_market: FakeMarketData,
) -> None:
    """The leak that motivated splitting fit from apply.

    A basis fitted on the first 500 days must transform those days identically
    whether or not later days exist in the frame handed to `apply`.
    """
    raw = _factors(fake_market)
    train = raw.frame.index[:500]
    basis = fit_orthogonaliser(
        FactorReturns(frame=raw.frame.loc[train], frequency=Frequency.DAILY), ["market", "tech"]
    )

    on_train_only = basis.apply(
        FactorReturns(frame=raw.frame.loc[train], frequency=Frequency.DAILY)
    )
    on_everything = basis.apply(raw)

    pd.testing.assert_frame_equal(on_train_only.frame, on_everything.frame.loc[train])


def test_in_sample_orthogonalise_does_leak_future_data(fake_market: FakeMarketData) -> None:
    """Documents *why* `orthogonalise` is unsafe for event attribution: adding one
    later observation changes the factor values of every earlier day."""
    raw = _factors(fake_market)
    train = raw.frame.index[:500]

    without_future = orthogonalise(
        FactorReturns(frame=raw.frame.loc[train], frequency=Frequency.DAILY), ["market", "tech"]
    )
    with_future = orthogonalise(raw, ["market", "tech"])

    shifted = (with_future.frame.loc[train, "tech"] - without_future.frame["tech"]).abs().max()
    assert shifted > 0


def test_exposures_recover_true_betas_on_raw_factors(fake_market: FakeMarketData) -> None:
    """Without orthogonalisation the betas are the generating ones."""
    target = fake_market.returns[TARGET]
    exposures = estimate_exposures(target, _factors(fake_market), target_id=TARGET, half_life=None)
    assert exposures.betas["market"] == pytest.approx(TRUE_BETAS[MARKET], abs=0.02)
    assert exposures.betas["tech"] == pytest.approx(TRUE_BETAS[TECH], abs=0.02)
    assert exposures.r_squared > 0.95


def test_estimate_exposures_rejects_short_history(fake_market: FakeMarketData) -> None:
    target = fake_market.returns[TARGET].iloc[:10]
    with pytest.raises(InsufficientHistory):
        estimate_exposures(target, _factors(fake_market), target_id=TARGET)


def test_attribution_identity_holds(fake_market: FakeMarketData) -> None:
    """total == alpha + sum(contributions) + residual, exactly."""
    factors = orthogonalise(_factors(fake_market), ["market", "tech"])
    as_of = fake_market.returns.index[-1]
    result = attribute(fake_market.returns[TARGET], factors, as_of, target_id=TARGET)

    reconstructed = result.exposures.alpha + result.explained + result.residual
    assert reconstructed == pytest.approx(result.total_return, abs=1e-12)


def test_attribution_does_not_peek_at_the_event_day(fake_market: FakeMarketData) -> None:
    """A huge idiosyncratic move on `as_of` must not bend its own betas.

    If the event day leaked into the estimation window, the fitted beta would
    shift to absorb part of the shock and the residual would understate it.
    """
    factors = orthogonalise(_factors(fake_market), ["market", "tech"])
    as_of = fake_market.returns.index[-1]

    clean = fake_market.returns[TARGET]
    shocked = clean.copy()
    shocked.loc[as_of] += 0.25  # a 25% idiosyncratic day

    base = attribute(clean, factors, as_of, target_id=TARGET)
    shock = attribute(shocked, factors, as_of, target_id=TARGET)

    pd.testing.assert_series_equal(base.exposures.betas, shock.exposures.betas)
    assert shock.residual == pytest.approx(base.residual + 0.25, abs=1e-10)
    assert shock.residual_z > 10


def test_attribution_flags_an_ordinary_day_as_unremarkable(fake_market: FakeMarketData) -> None:
    factors = orthogonalise(_factors(fake_market), ["market", "tech"])
    as_of = fake_market.returns.index[-1]
    result = attribute(fake_market.returns[TARGET], factors, as_of, target_id=TARGET)
    assert abs(result.residual_z) < 3.0
    assert set(result.to_frame().index) == {"market", "tech", "residual", "total"}


def test_attribution_rejects_a_date_outside_the_sample(fake_market: FakeMarketData) -> None:
    factors = orthogonalise(_factors(fake_market), ["market", "tech"])
    with pytest.raises(KeyError):
        attribute(
            fake_market.returns[TARGET], factors, pd.Timestamp("2019-01-02"), target_id=TARGET
        )


def test_residual_is_invariant_to_orthogonalisation_order(fake_market: FakeMarketData) -> None:
    """Orthogonalisation is a change of basis. It re-divides the credit among the
    factors; it cannot change how much the model explains in total.

    If this ever fails, `contributions` are not a decomposition of anything, and
    the residual — the number the whole tool exists to produce — is an artefact
    of an arbitrary ordering choice.
    """
    raw = _factors(fake_market)
    target = fake_market.returns[TARGET]
    as_of = fake_market.returns.index[-1]

    forward = attribute(target, orthogonalise(raw, ["market", "tech"]), as_of, target_id=TARGET)
    reverse = attribute(target, orthogonalise(raw, ["tech", "market"]), as_of, target_id=TARGET)

    assert forward.residual == pytest.approx(reverse.residual, abs=1e-12)
    assert forward.exposures.r_squared == pytest.approx(reverse.exposures.r_squared, abs=1e-12)
    # ...but the split of credit does change, which is the entire point of `order`.
    assert forward.contributions["tech"] != pytest.approx(reverse.contributions["tech"])


def test_orthogonal_attribution_matches_a_raw_factor_regression(
    fake_market: FakeMarketData,
) -> None:
    """The same change-of-basis identity, checked against an independent computation."""
    raw = _factors(fake_market)
    target = fake_market.returns[TARGET]
    as_of = fake_market.returns.index[-1]

    result = attribute(target, orthogonalise(raw, ["market", "tech"]), as_of, target_id=TARGET)

    train = training_window(raw.frame.index, as_of, 252)
    fit = weighted_ols(
        target.loc[train].to_numpy(),
        raw.frame.loc[train].to_numpy(),
        exponential_weights(len(train), 63),
    )
    predicted = fit.alpha + float(fit.beta @ raw.frame.loc[as_of].to_numpy())
    assert result.residual == pytest.approx(target.loc[as_of] - predicted, abs=1e-10)


def test_training_window_excludes_the_event_day(fake_market: FakeMarketData) -> None:
    index = fake_market.returns.index
    as_of = index[-1]
    train = training_window(index, as_of, lookback=10)
    assert len(train) == 10
    assert as_of not in train
    assert train[-1] == index[-2]


def _wide_panel(n_obs: int = 500, n_assets: int = 40, seed: int = 3) -> ReturnPanel:
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.01, n_obs)
    betas = rng.uniform(0.5, 1.5, n_assets)
    idio = rng.normal(0, 0.008, (n_obs, n_assets))
    data = market[:, None] * betas[None, :] + idio
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2022-01-03", periods=n_obs),
            columns=[equity(f"S{i:03d}") for i in range(n_assets)],
        ),
        frequency=Frequency.DAILY,
    )


def test_pca_first_component_is_the_market() -> None:
    panel = _wide_panel()
    model = fit_pca(panel, n_factors=3)
    assert model.explained_variance_ratio["PC1"] > 0.4
    # PC1 loads positively on every name — that is what "the market" means.
    assert (model.loadings["PC1"] > 0).all()


def test_pca_factors_are_mutually_orthogonal() -> None:
    model = fit_pca(_wide_panel(), n_factors=4)
    corr = model.factor_returns.frame.corr().to_numpy()
    np.testing.assert_allclose(corr, np.eye(4), atol=1e-8)


def test_pca_sign_convention_is_stable_across_refits() -> None:
    panel = _wide_panel()
    first = fit_pca(panel, n_factors=3).loadings
    second = fit_pca(panel, n_factors=3).loadings
    pd.testing.assert_frame_equal(first, second)


def test_pca_refuses_more_factors_than_the_panel_supports() -> None:
    with pytest.raises(ValueError, match="cannot extract"):
        fit_pca(_wide_panel(n_obs=60, n_assets=5), n_factors=10)
