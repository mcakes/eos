from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.correlation import correlation, nearest_correlation
from eos.analytics.estimators.volatility import devolatise, ewma_volatility
from eos.domain.instruments import equity
from eos.domain.matrices import CorrelationMatrix, CorrelationMethod
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency


def _panel(data: np.ndarray, names: list[str] | None = None) -> ReturnPanel:
    columns = [equity(n) for n in (names or [f"A{i}" for i in range(data.shape[1])])]
    return ReturnPanel(
        frame=pd.DataFrame(
            data, index=pd.bdate_range("2020-01-01", periods=len(data)), columns=columns
        ),
        frequency=Frequency.DAILY,
    )


# --------------------------------------------------------------------------- volatility


def test_ewma_volatility_does_not_see_the_current_return() -> None:
    """The whole reason for the shift. Perturbing r_t must not change sigma_t."""
    rng = np.random.default_rng(0)
    data = rng.normal(0, 0.01, (400, 1))
    baseline = ewma_volatility(_panel(data), half_life=20)

    shocked = data.copy()
    shocked[300, 0] = 0.5  # a 50% day
    perturbed = ewma_volatility(_panel(shocked), half_life=20)

    # Everything up to and including t=300 is untouched; only later vols react.
    pd.testing.assert_frame_equal(baseline.iloc[:301], perturbed.iloc[:301])
    assert perturbed.iloc[301, 0] > baseline.iloc[301, 0] * 2


def test_ewma_volatility_tracks_a_variance_regime_shift() -> None:
    rng = np.random.default_rng(1)
    calm = rng.normal(0, 0.01, 300)
    wild = rng.normal(0, 0.05, 300)
    vol = ewma_volatility(_panel(np.concatenate([calm, wild])[:, None]), half_life=20)

    assert vol.iloc[280, 0] == pytest.approx(0.01, rel=0.4)
    assert vol.iloc[590, 0] == pytest.approx(0.05, rel=0.4)


def test_ewma_volatility_rejects_a_nonpositive_half_life() -> None:
    with pytest.raises(ValueError, match="half_life must be positive"):
        ewma_volatility(_panel(np.zeros((10, 1))), half_life=0)


def test_devolatise_yields_roughly_unit_variance() -> None:
    rng = np.random.default_rng(2)
    # Deliberately heteroskedastic: variance ramps 10x across the sample.
    scale = np.linspace(0.005, 0.05, 1500)
    data = rng.normal(0, 1, (1500, 3)) * scale[:, None]
    standardised, _ = devolatise(_panel(data), half_life=40)

    settled = standardised.frame.iloc[200:]
    assert settled.std().mean() == pytest.approx(1.0, abs=0.15)
    # ...and the raw panel emphatically does not.
    assert _panel(data).frame.iloc[200:].std().std() > 0


def test_devolatise_marks_the_panel_as_standardised() -> None:
    standardised, vol = devolatise(_panel(np.random.default_rng(3).normal(0, 0.01, (300, 2))))
    assert standardised.kind is ReturnKind.STANDARDISED
    assert vol.shape[1] == 2
    assert vol.index.equals(standardised.frame.index)


def test_devolatise_stops_high_vol_periods_dominating_a_pooled_correlation() -> None:
    """The real payoff, stated precisely.

    A pooled Pearson correlation over a heteroskedastic sample is a *volatility-
    weighted* average of the sub-period correlations. Here a 500-day crisis at
    rho=0.9 and 5x volatility swamps 1,500 calm days at rho=0.3, and the pooled
    estimate lands near 0.9 rather than near the observation-weighted 0.45.

    Standardising equalises each observation's influence and recovers 0.45.
    """
    rng = np.random.default_rng(4)

    def draw(rho: float, scale: float, size: int) -> np.ndarray:
        cov = np.array([[1.0, rho], [rho, 1.0]])
        return rng.multivariate_normal([0, 0], cov, size=size) * scale

    data = np.vstack([draw(0.3, 0.01, 1500), draw(0.9, 0.05, 500)])
    panel = _panel(data)

    pooled_raw = panel.frame.iloc[200:].corr().iloc[0, 1]
    standardised, _ = devolatise(panel, half_life=20)
    pooled_standardised = standardised.frame.iloc[200:].corr().iloc[0, 1]

    observation_weighted = (1300 * 0.3 + 500 * 0.9) / 1800  # ~0.467

    assert pooled_raw > 0.75  # crisis dominates
    assert pooled_standardised == pytest.approx(observation_weighted, abs=0.12)
    assert pooled_standardised < pooled_raw - 0.2


def test_devolatise_cannot_change_correlation_within_a_constant_vol_window() -> None:
    """The claim I had to correct. Dividing by a constant leaves correlation alone,
    so devolatising does not undo the Forbes & Rigobon conditioning bias."""
    rng = np.random.default_rng(11)
    cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    panel = _panel(rng.multivariate_normal([0, 0], cov, size=1200) * 0.02)

    standardised, _ = devolatise(panel, half_life=20)
    window = standardised.frame.index[400:]

    before = panel.frame.loc[window].corr().iloc[0, 1]
    after = standardised.frame.loc[window].corr().iloc[0, 1]
    assert after == pytest.approx(before, abs=0.03)


# --------------------------------------------------------------------------- correlation


def test_rank_correlation_is_invariant_to_monotone_transforms() -> None:
    """The point of Kendall/Spearman. Pearson is not."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=500)
    y = 0.7 * x + rng.normal(size=500) * 0.7

    plain = _panel(np.column_stack([x, y]))
    # A monotone distortion of one marginal: same ordering, wildly different moments.
    warped = _panel(np.column_stack([np.sign(x) * np.abs(x) ** 3, y]))

    kendall_plain = correlation(plain, CorrelationMethod.KENDALL).frame.iloc[0, 1]
    kendall_warped = correlation(warped, CorrelationMethod.KENDALL).frame.iloc[0, 1]
    assert kendall_warped == pytest.approx(kendall_plain, abs=1e-9)

    pearson_plain = correlation(plain, CorrelationMethod.PEARSON).frame.iloc[0, 1]
    pearson_warped = correlation(warped, CorrelationMethod.PEARSON).frame.iloc[0, 1]
    assert abs(pearson_warped - pearson_plain) > 0.1


def test_rank_transforms_recover_the_gaussian_correlation() -> None:
    """sin(pi*tau/2) and 2*sin(pi*rho_s/6) should land near the true Pearson rho."""
    rng = np.random.default_rng(6)
    true_rho = 0.6
    cov = np.array([[1.0, true_rho], [true_rho, 1.0]])
    data = rng.multivariate_normal([0, 0], cov, size=4000)
    panel = _panel(data)

    for method in (CorrelationMethod.KENDALL, CorrelationMethod.SPEARMAN):
        estimate = correlation(panel, method).frame.iloc[0, 1]
        assert estimate == pytest.approx(true_rho, abs=0.04), method


def test_kendall_resists_a_contaminating_outlier() -> None:
    rng = np.random.default_rng(7)
    data = rng.multivariate_normal([0, 0], [[1.0, 0.5], [0.5, 1.0]], size=500)
    clean = _panel(data)

    contaminated = data.copy()
    contaminated[100] = [30.0, -30.0]  # one absurd day
    dirty = _panel(contaminated)

    pearson_shift = abs(
        correlation(dirty, CorrelationMethod.PEARSON).frame.iloc[0, 1]
        - correlation(clean, CorrelationMethod.PEARSON).frame.iloc[0, 1]
    )
    kendall_shift = abs(
        correlation(dirty, CorrelationMethod.KENDALL).frame.iloc[0, 1]
        - correlation(clean, CorrelationMethod.KENDALL).frame.iloc[0, 1]
    )
    assert kendall_shift < pearson_shift / 5


def test_correlation_requires_enough_complete_observations() -> None:
    with pytest.raises(ValueError, match="complete observations"):
        correlation(_panel(np.random.default_rng(8).normal(size=(10, 3))), min_obs=30)


def test_correlation_output_is_a_valid_correlation_matrix() -> None:
    rng = np.random.default_rng(9)
    result = correlation(_panel(rng.normal(size=(300, 8))), CorrelationMethod.SPEARMAN)
    assert isinstance(result, CorrelationMatrix)
    assert result.is_positive_semidefinite
    assert result.q == pytest.approx(8 / 300)
    assert result.eigenvalues.sum() == pytest.approx(8.0)


# --------------------------------------------------------------------------- nearest PSD


def test_nearest_correlation_repairs_an_indefinite_matrix() -> None:
    # A classic non-PSD "correlation" matrix.
    broken = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert np.linalg.eigvalsh(broken).min() < 0

    repaired = nearest_correlation(broken)
    assert np.linalg.eigvalsh(repaired).min() >= -1e-10
    np.testing.assert_allclose(np.diag(repaired), 1.0, atol=1e-12)
    np.testing.assert_allclose(repaired, repaired.T, atol=1e-12)


def test_nearest_correlation_leaves_a_valid_matrix_alone() -> None:
    rng = np.random.default_rng(10)
    data = rng.normal(size=(500, 5))
    valid = np.corrcoef(data, rowvar=False)
    np.testing.assert_allclose(nearest_correlation(valid), valid, atol=1e-8)


def test_nearest_correlation_is_closer_than_naive_eigenvalue_clipping() -> None:
    """Dykstra's correction is what makes it *nearest*, not merely feasible."""
    broken = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])

    values, vectors = np.linalg.eigh(broken)
    clipped = (vectors * np.clip(values, 0, None)) @ vectors.T
    scale = np.sqrt(np.diag(clipped))
    naive = clipped / np.outer(scale, scale)

    higham = nearest_correlation(broken)
    assert np.linalg.norm(higham - broken) <= np.linalg.norm(naive - broken) + 1e-9
