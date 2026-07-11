from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.correlation import correlation
from eos.analytics.factor_models.selection import (
    ahn_horenstein,
    count_factors,
    detection_threshold,
    fit_noise_variance,
    marchenko_pastur_edge,
    parallel_analysis,
    spike_diagnostic,
    tracy_widom_edge,
)
from eos.domain.instruments import equity
from eos.domain.matrices import CorrelationMethod
from eos.domain.panels import ReturnPanel
from eos.domain.timeframe import Frequency


def _panel(data: np.ndarray) -> ReturnPanel:
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=len(data)),
            columns=[equity(f"S{i:03d}") for i in range(data.shape[1])],
        ),
        frequency=Frequency.DAILY,
    )


def _factor_data(
    n_obs: int,
    n_assets: int,
    n_factors: int,
    *,
    loading: float = 0.6,
    homoskedastic: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """A panel with exactly `n_factors` distinguishable factors.

    Two properties are deliberate.

    The loadings on factors 2..K are *signed*. Give every asset a positive loading
    on every factor and the factors become collinear in the cross-section — they
    collapse into a single direction, the spectrum shows one huge eigenvalue, and
    any honest estimator correctly reports one factor. Only the first factor, the
    market, loads positively on everything.

    `homoskedastic` normalises every asset's loading vector to a common norm, so
    that after standardising, every asset has the same idiosyncratic variance.
    This is the strict factor model that Marchenko-Pastur assumes. Turn it off
    and MP over-counts badly — see the test that pins that behaviour down.
    """
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n_obs, n_factors))

    betas = rng.normal(scale=loading, size=(n_factors, n_assets))
    betas[0] = np.abs(betas[0]) + 0.6
    if homoskedastic:
        # Rescale each asset's loading column to unit norm times a common size.
        # Positive scaling, so the market's positive loadings stay positive.
        betas = betas / np.linalg.norm(betas, axis=0, keepdims=True) * 1.2

    idio = rng.normal(size=(n_obs, n_assets))
    return factors @ betas + idio


# --------------------------------------------------------------------------- MP law


def test_marchenko_pastur_edge_matches_the_closed_form() -> None:
    assert marchenko_pastur_edge(1.0) == pytest.approx(4.0)
    assert marchenko_pastur_edge(0.25) == pytest.approx(2.25)
    assert marchenko_pastur_edge(0.25, noise_variance=2.0) == pytest.approx(4.5)


def test_pure_noise_eigenvalues_stay_inside_the_predicted_bulk() -> None:
    """The MP law, checked directly: no signal, nothing should escape — by much."""
    rng = np.random.default_rng(1)
    n_obs, n_assets = 1000, 200
    data = rng.normal(size=(n_obs, n_assets))
    matrix = correlation(_panel(data), CorrelationMethod.PEARSON)

    edge = marchenko_pastur_edge(matrix.q)
    assert matrix.eigenvalues[0] < edge * 1.05  # finite-sample slack at the edge


def test_the_asymptotic_edge_is_breached_by_pure_noise() -> None:
    """Why `bulk_edge` corrects. The top noise eigenvalue sits *above* the MP edge
    about half the time; counting against it invents a factor out of nothing."""
    rng = np.random.default_rng(3)
    matrix = correlation(_panel(rng.normal(size=(1000, 100))), CorrelationMethod.PEARSON)

    asymptotic = marchenko_pastur_edge(matrix.q)
    corrected = tracy_widom_edge(matrix.n_assets, matrix.n_obs)

    assert matrix.eigenvalues[0] > asymptotic  # the naive edge is breached...
    assert matrix.eigenvalues[0] < corrected  # ...and the corrected one is not
    assert corrected > asymptotic


def test_tracy_widom_edge_converges_to_the_asymptotic_edge() -> None:
    """The correction is O(N^-2/3): it must vanish as the panel grows."""
    small = tracy_widom_edge(50, 500) - marchenko_pastur_edge(50 / 500)
    large = tracy_widom_edge(500, 5000) - marchenko_pastur_edge(500 / 5000)
    assert 0 < large < small


def test_tracy_widom_edge_rejects_an_untabulated_quantile() -> None:
    with pytest.raises(ValueError, match="tabulated quantiles"):
        tracy_widom_edge(100, 1000, quantile=0.975)


def test_fit_noise_variance_finds_the_spikes_and_the_floor() -> None:
    data = _factor_data(n_obs=1000, n_assets=100, n_factors=3, seed=2)
    matrix = correlation(_panel(data), CorrelationMethod.PEARSON)

    noise, count = fit_noise_variance(matrix.eigenvalues, matrix.n_obs)
    assert count == 3
    assert 0.4 < noise < 1.0  # factors absorb variance, so the floor sits below 1


def test_fit_noise_variance_returns_zero_spikes_on_pure_noise() -> None:
    rng = np.random.default_rng(3)
    matrix = correlation(_panel(rng.normal(size=(1000, 100))), CorrelationMethod.PEARSON)
    _, count = fit_noise_variance(matrix.eigenvalues, matrix.n_obs)
    assert count == 0


def test_fit_noise_variance_without_the_correction_overcounts_pure_noise() -> None:
    rng = np.random.default_rng(3)
    matrix = correlation(_panel(rng.normal(size=(1000, 100))), CorrelationMethod.PEARSON)
    _, naive = fit_noise_variance(matrix.eigenvalues, matrix.n_obs, finite_sample=False)
    assert naive >= 1


# --------------------------------------------------------------------------- BBP transition


def test_detection_threshold_is_sqrt_q() -> None:
    assert detection_threshold(500, 500) == pytest.approx(1.0)
    assert detection_threshold(100, 400) == pytest.approx(0.5)


def test_spike_below_the_transition_is_unrecoverable() -> None:
    q = 1.0
    at_edge = marchenko_pastur_edge(q)  # (1+sqrt(q))^2 == 4.0
    diagnostic = spike_diagnostic(at_edge - 1e-9, q)
    assert not diagnostic.is_recoverable
    assert diagnostic.squared_overlap is None


def test_spike_exactly_at_the_transition_has_zero_overlap() -> None:
    q = 0.25
    diagnostic = spike_diagnostic(marchenko_pastur_edge(q), q)
    assert diagnostic.population_spike == pytest.approx(np.sqrt(q))
    assert diagnostic.squared_overlap == pytest.approx(0.0, abs=1e-9)


def test_a_detected_eigenvalue_can_still_be_half_noise() -> None:
    """q = 1, population spike 2 (double the detection threshold). It surfaces as
    a sample eigenvalue of (1+2)(1+1/2) = 4.5, well clear of the bulk edge at 4 —
    and half of its eigenvector is still noise."""
    diagnostic = spike_diagnostic(4.5, q=1.0)
    assert diagnostic.population_spike == pytest.approx(2.0)
    assert diagnostic.squared_overlap == pytest.approx(0.5)


def test_the_bulk_edge_itself_carries_no_eigenvector_information() -> None:
    """An eigenvalue that merely reaches the edge has zero overlap, not a little.
    Clearing the Marchenko-Pastur edge is necessary and nowhere near sufficient."""
    diagnostic = spike_diagnostic(4.0, q=1.0)
    assert diagnostic.squared_overlap == pytest.approx(0.0, abs=1e-9)


def test_spike_diagnostic_predicts_the_simulated_eigenvector_overlap() -> None:
    """Validate the closed form against a Monte Carlo of the spiked model.

    Sigma = I + lambda * v v'. Draw, take the top sample eigenvector, and compare
    its true overlap against what `spike_diagnostic` infers from the eigenvalue alone.
    """
    rng = np.random.default_rng(4)
    n_assets, n_obs = 300, 300
    q = n_assets / n_obs

    for spike in (2.0, 4.0, 8.0):
        truth = rng.normal(size=n_assets)
        truth /= np.linalg.norm(truth)

        root = np.eye(n_assets) + (np.sqrt(1.0 + spike) - 1.0) * np.outer(truth, truth)
        sample = rng.normal(size=(n_obs, n_assets)) @ root
        covariance = sample.T @ sample / n_obs

        values, vectors = np.linalg.eigh(covariance)
        observed_overlap = float(np.dot(vectors[:, -1], truth) ** 2)

        predicted = spike_diagnostic(float(values[-1]), q)
        assert predicted.squared_overlap is not None
        assert predicted.squared_overlap == pytest.approx(observed_overlap, abs=0.08), spike


# --------------------------------------------------------------------------- Ahn-Horenstein


def test_ahn_horenstein_finds_the_planted_gap() -> None:
    eigenvalues = np.array([50.0, 30.0, 20.0, 1.1, 1.05, 1.0, 0.95])
    assert ahn_horenstein(eigenvalues) == 3


def test_ahn_horenstein_recovers_the_factor_count_from_data() -> None:
    data = _factor_data(n_obs=1000, n_assets=60, n_factors=4, seed=5)
    matrix = correlation(_panel(data), CorrelationMethod.PEARSON)
    assert ahn_horenstein(matrix.eigenvalues) == 4


def test_ahn_horenstein_needs_two_eigenvalues() -> None:
    with pytest.raises(ValueError, match="at least two"):
        ahn_horenstein(np.array([1.0]))


# --------------------------------------------------------------------------- parallel analysis


def test_parallel_analysis_finds_nothing_in_pure_noise() -> None:
    rng = np.random.default_rng(6)
    frame = pd.DataFrame(rng.normal(size=(500, 30)))
    count, _ = parallel_analysis(frame, n_permutations=50, seed=0)
    assert count == 0


def test_parallel_analysis_recovers_a_planted_factor_count() -> None:
    frame = pd.DataFrame(_factor_data(n_obs=600, n_assets=40, n_factors=3, seed=7))
    count, _ = parallel_analysis(frame, n_permutations=50, seed=0)
    assert count == 3


def test_parallel_analysis_is_not_fooled_by_fat_tails() -> None:
    """The reason it beats Marchenko-Pastur. Independent t(3) columns have no
    factor structure, but their heavy tails widen the true eigenvalue bulk.
    Permutation preserves the marginals, so the null widens with them."""
    rng = np.random.default_rng(8)
    heavy = rng.standard_t(df=3, size=(400, 50))
    frame = pd.DataFrame(heavy)

    pa_count, _ = parallel_analysis(frame, n_permutations=60, seed=0)
    matrix = correlation(_panel(heavy), CorrelationMethod.PEARSON)
    _, mp_count = fit_noise_variance(matrix.eigenvalues, matrix.n_obs)

    assert pa_count == 0
    assert mp_count >= pa_count  # MP over-counts on heavy tails, or ties


def test_parallel_analysis_is_reproducible() -> None:
    frame = pd.DataFrame(_factor_data(400, 20, 2, seed=9))
    first, thresholds = parallel_analysis(frame, n_permutations=30, seed=42)
    second, again = parallel_analysis(frame, n_permutations=30, seed=42)
    assert first == second
    np.testing.assert_allclose(thresholds, again)


# --------------------------------------------------------------------------- combined


def test_count_factors_agrees_across_all_three_on_a_clean_panel() -> None:
    """A strict factor model — homoskedastic idiosyncratic variance — is the one
    setting where all three estimators are simultaneously well specified."""
    data = _factor_data(n_obs=1000, n_assets=50, n_factors=3, seed=10)
    panel = _panel(data)
    matrix = correlation(panel, CorrelationMethod.PEARSON)

    result = count_factors(matrix, panel.frame, n_permutations=40)
    assert result.agree
    assert result.consensus == 3
    assert result.detection_threshold == pytest.approx(np.sqrt(50 / 1000))


def test_marchenko_pastur_overcounts_when_idiosyncratic_variance_varies() -> None:
    """The documented failure mode, pinned down.

    Marchenko-Pastur assumes a single noise level across assets. Let idiosyncratic
    variance differ from name to name — which it always does — and the noise bulk
    is a mixture of Marchenko-Pastur laws, is far wider than any of them, and MP
    reads the spread as a dozen extra factors.

    Parallel analysis is untouched: permuting a column preserves its marginal
    exactly, so per-asset variance is *inside* its null rather than assumed away.
    This is the concrete reason to prefer it, and the reason all three are reported.
    """
    data = _factor_data(n_obs=1000, n_assets=50, n_factors=3, homoskedastic=False, seed=10)
    panel = _panel(data)
    result = count_factors(
        correlation(panel, CorrelationMethod.PEARSON), panel.frame, n_permutations=40
    )

    assert result.marchenko_pastur > 10  # nonsense
    assert result.parallel_analysis == 3  # right
    assert result.ahn_horenstein == 3  # right — it only looks for the gap
    assert not result.agree
    assert result.consensus == 3  # the median survives one bad estimator


def test_count_factors_reports_per_component_overlap() -> None:
    data = _factor_data(n_obs=800, n_assets=40, n_factors=2, seed=11)
    panel = _panel(data)
    result = count_factors(
        correlation(panel, CorrelationMethod.PEARSON), panel.frame, n_permutations=20
    )

    table = result.to_frame(top=5)
    assert table.loc["PC1", "above_bulk"]
    assert table.loc["PC1", "squared_overlap"] > 0.9
    assert not table.loc["PC5", "above_bulk"]
