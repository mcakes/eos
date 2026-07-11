from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.factor_models.robust import (
    fit_robust_pca,
    principal_component_pursuit,
    soft_threshold,
    stable_principal_component_pursuit,
    suggested_noise_weight,
)
from eos.analytics.subspace import subspace_overlap
from eos.domain.instruments import equity
from eos.domain.panels import ReturnPanel
from eos.domain.timeframe import Frequency


def _frame(data: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        data,
        index=pd.bdate_range("2020-01-01", periods=len(data)),
        columns=[equity(f"S{i:02d}") for i in range(data.shape[1])],
    )


def _low_rank_plus_sparse(
    n_obs: int = 200, n_assets: int = 60, rank: int = 3, density: float = 0.02, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    low = rng.normal(size=(n_obs, rank)) @ rng.normal(size=(rank, n_assets))

    sparse = np.zeros((n_obs, n_assets))
    mask = rng.random((n_obs, n_assets)) < density
    sparse[mask] = rng.choice([-1.0, 1.0], size=mask.sum()) * rng.uniform(5, 12, size=mask.sum())

    return low + sparse, low, sparse


def test_soft_threshold_shrinks_towards_zero_and_clips() -> None:
    values = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    np.testing.assert_allclose(soft_threshold(values, 1.0), [-2.0, 0.0, 0.0, 0.0, 2.0])


def test_soft_threshold_with_zero_threshold_is_the_identity() -> None:
    values = np.array([-2.0, 0.0, 7.5])
    np.testing.assert_allclose(soft_threshold(values, 0.0), values)


def test_pcp_recovers_a_planted_low_rank_and_sparse_decomposition() -> None:
    """The exact-recovery claim, checked. This is the whole method."""
    observed, low, sparse = _low_rank_plus_sparse()
    result = principal_component_pursuit(_frame(observed))

    assert result.converged
    assert result.rank == 3
    assert np.linalg.norm(result.low_rank.to_numpy() - low) / np.linalg.norm(low) < 1e-3
    assert np.linalg.norm(result.sparse.to_numpy() - sparse) / np.linalg.norm(sparse) < 1e-3


def test_pcp_identifies_the_support_of_the_sparse_component() -> None:
    observed, _, sparse = _low_rank_plus_sparse(density=0.01, seed=1)
    result = principal_component_pursuit(_frame(observed))

    truth = sparse != 0.0
    found = result.sparse.to_numpy() != 0.0
    recall = (truth & found).sum() / truth.sum()
    assert recall > 0.95


def test_pcp_reconstructs_the_input_exactly() -> None:
    observed, _, _ = _low_rank_plus_sparse(seed=2)
    result = principal_component_pursuit(_frame(observed))
    total = result.low_rank.to_numpy() + result.sparse.to_numpy()
    np.testing.assert_allclose(total, observed, atol=1e-4)


def test_pcp_leaves_a_pure_low_rank_matrix_alone() -> None:
    rng = np.random.default_rng(3)
    low = rng.normal(size=(150, 2)) @ rng.normal(size=(2, 40))
    result = principal_component_pursuit(_frame(low))
    assert result.rank == 2
    assert np.abs(result.sparse.to_numpy()).max() < 1e-3


def test_pcp_rejects_missing_values() -> None:
    data = np.zeros((50, 5))
    data[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete matrix"):
        principal_component_pursuit(_frame(data))


def test_raising_the_sparsity_weight_shrinks_the_sparse_component() -> None:
    """The one dial: a larger L1 weight makes escaping into `S` more expensive."""
    observed, _, _ = _low_rank_plus_sparse(seed=4)
    loose = principal_component_pursuit(_frame(observed), sparsity_weight=0.05)
    tight = principal_component_pursuit(_frame(observed), sparsity_weight=0.5)
    assert tight.sparsity > loose.sparsity


def test_events_ranks_the_largest_idiosyncratic_moves() -> None:
    observed, _, sparse = _low_rank_plus_sparse(seed=5)
    result = principal_component_pursuit(_frame(observed))

    events = result.events(top=5)
    assert len(events) == 5
    magnitudes = events["magnitude"].abs().to_numpy()
    assert (np.diff(magnitudes) <= 1e-9).all()  # descending

    # The biggest planted shock should be the biggest reported event.
    row, col = np.unravel_index(np.abs(sparse).argmax(), sparse.shape)
    assert events.index[0] == (_frame(observed).index[row], equity(f"S{col:02d}"))


def test_robust_pca_downweights_a_crisis_that_ordinary_pca_absorbs() -> None:
    """The motivating claim: PCA lets a few extreme days bend its eigenvectors,
    so the crisis stops looking like a crisis. PCP keeps the events in `S`."""
    rng = np.random.default_rng(6)
    n_obs, n_assets = 400, 30
    factor = rng.normal(size=(n_obs, 1))
    clean = factor @ rng.normal(loc=1.0, scale=0.1, size=(1, n_assets))
    clean += rng.normal(scale=0.3, size=(n_obs, n_assets))

    contaminated = clean.copy()
    contaminated[200, :5] += 15.0  # one name-group blowing up on one day

    result = principal_component_pursuit(_frame(contaminated))
    recovered_event = result.sparse.to_numpy()[200, :5]
    assert (recovered_event > 5.0).all()
    # ...and the rest of the sparse matrix stays quiet.
    elsewhere = np.delete(result.sparse.to_numpy(), 200, axis=0)
    assert np.abs(elsewhere).max() < np.abs(recovered_event).min()


def test_exact_pcp_produces_no_dense_noise_component() -> None:
    observed, _, _ = _low_rank_plus_sparse(seed=9)
    result = principal_component_pursuit(_frame(observed))
    assert np.abs(result.noise.to_numpy()).max() == 0.0


# --------------------------------------------------------------------------- stable PCP


def _low_rank_sparse_and_noise(
    n_obs: int = 300, n_assets: int = 40, rank: int = 3, noise: float = 0.5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """What a return panel actually looks like: factors, events, and dense noise."""
    rng = np.random.default_rng(seed)
    low = rng.normal(size=(n_obs, rank)) @ rng.normal(size=(rank, n_assets))

    sparse = np.zeros((n_obs, n_assets))
    mask = rng.random((n_obs, n_assets)) < 0.01
    sparse[mask] = rng.choice([-1.0, 1.0], size=mask.sum()) * rng.uniform(8, 15, size=mask.sum())

    dense = rng.normal(scale=noise, size=(n_obs, n_assets))
    return low + sparse + dense, low


def test_exact_pcp_is_misspecified_when_the_noise_is_dense() -> None:
    """The finding from running on real data, reproduced.

    Exact PCP demands L + S == X. Given dense noise, it has nowhere to put it, so
    the noise floods into S — destroying its sparsity — and inflates rank(L).
    """
    observed, _ = _low_rank_sparse_and_noise(seed=10)
    result = principal_component_pursuit(_frame(observed))

    assert result.rank > 10  # true rank is 3
    assert result.sparsity < 0.5  # 'sparse' component is more than half nonzero


def test_stable_pcp_recovers_the_true_rank_despite_dense_noise() -> None:
    """Dense noise has std 0.5, so a 3-sigma event threshold is 1.5."""
    observed, low = _low_rank_sparse_and_noise(seed=10)
    theta = suggested_noise_weight(300, 40, noise_scale=0.5)
    result = stable_principal_component_pursuit(
        _frame(observed), noise_weight=theta, event_threshold=1.5
    )

    assert result.converged
    assert result.rank == 3
    assert result.sparsity > 0.95  # sparse again, as advertised
    # The low-rank part tracks the true subspace even though it is shrunk.
    assert subspace_overlap(result.low_rank.to_numpy().T, low.T) > 0.95


def test_stable_pcp_recovers_the_dense_noise_scale() -> None:
    observed, _ = _low_rank_sparse_and_noise(noise=0.5, seed=10)
    theta = suggested_noise_weight(300, 40, noise_scale=0.5)
    result = stable_principal_component_pursuit(
        _frame(observed), noise_weight=theta, event_threshold=1.5
    )
    assert result.noise_scale == pytest.approx(0.5, rel=0.25)


def test_stable_pcp_decomposition_sums_to_the_input() -> None:
    observed, _ = _low_rank_sparse_and_noise(seed=11)
    result = stable_principal_component_pursuit(
        _frame(observed), noise_weight=suggested_noise_weight(300, 40, 0.5), event_threshold=1.5
    )
    total = result.low_rank.to_numpy() + result.sparse.to_numpy() + result.noise.to_numpy()
    np.testing.assert_allclose(total, observed, atol=1e-8)


def test_stable_pcp_still_isolates_the_planted_events() -> None:
    observed, _ = _low_rank_sparse_and_noise(seed=12)
    theta = suggested_noise_weight(300, 40, noise_scale=0.5)
    result = stable_principal_component_pursuit(
        _frame(observed), noise_weight=theta, event_threshold=1.5
    )
    assert np.abs(result.sparse.to_numpy()).max() > 5.0


def test_applying_tau_directly_decouples_the_event_criterion_from_the_rank_dial() -> None:
    """The reparametrisation earning its keep, as a head-to-head.

    Sweep theta across a 2x range that holds the rank fixed at 3, and compare two
    ways of thresholding `S`: a fixed tau (this module) versus the textbook
    `lambda * theta` (what `lambda ||S||_1` expands to). Under the fixed tau the
    event criterion barely moves; under the coupled form it swings several times
    as far, purely because the rank dial bleeds into it.
    """
    observed, _ = _low_rank_sparse_and_noise(seed=13)
    base = suggested_noise_weight(300, 40, noise_scale=0.5)
    lam = 1.0 / np.sqrt(300)  # the canonical noiseless weight
    thetas = [base * m for m in (1.0, 1.4, 2.0)]

    fixed, coupled = [], []
    for theta in thetas:
        a = stable_principal_component_pursuit(
            _frame(observed), noise_weight=theta, event_threshold=1.5
        )
        b = stable_principal_component_pursuit(
            _frame(observed), noise_weight=theta, event_threshold=lam * theta
        )
        assert a.rank == b.rank == 3  # the rank is genuinely held fixed
        fixed.append(a.sparsity)
        coupled.append(b.sparsity)

    fixed_drift = max(fixed) - min(fixed)
    coupled_drift = max(coupled) - min(coupled)
    assert fixed_drift < 0.03
    assert coupled_drift > 3 * fixed_drift


def test_raising_theta_lowers_the_rank() -> None:
    """Monotonicity, which is what the bisection in `fit_robust_pca` relies on."""
    observed, _ = _low_rank_sparse_and_noise(seed=13)
    scale = float(np.linalg.norm(observed, 2))
    ranks = [
        stable_principal_component_pursuit(
            _frame(observed), noise_weight=scale * f, event_threshold=1.5
        ).rank
        for f in (0.02, 0.08, 0.3, 0.9)
    ]
    assert ranks == sorted(ranks, reverse=True)


def test_suggested_noise_weight_tracks_the_noise_spectral_norm() -> None:
    """sigma*(sqrt(T)+sqrt(N)) is the Bai-Yin limit, and it is tight."""
    rng = np.random.default_rng(20)
    noise = rng.normal(scale=0.5, size=(300, 40))
    empirical = float(np.linalg.norm(noise, 2))
    predicted = suggested_noise_weight(300, 40, noise_scale=0.5, margin=1.0)
    assert predicted == pytest.approx(empirical, rel=0.05)


def test_suggested_noise_weight_recovers_the_true_rank_without_bisection() -> None:
    observed, _ = _low_rank_sparse_and_noise(seed=10)
    theta = suggested_noise_weight(300, 40, noise_scale=0.5)
    result = stable_principal_component_pursuit(
        _frame(observed), noise_weight=theta, event_threshold=1.5
    )
    assert result.rank == 3


def test_suggested_noise_weight_rejects_a_nonpositive_scale() -> None:
    with pytest.raises(ValueError, match="noise_scale must be positive"):
        suggested_noise_weight(100, 10, noise_scale=0.0)


def test_raising_the_event_threshold_sparsifies_the_event_panel() -> None:
    observed, _ = _low_rank_sparse_and_noise(seed=13)
    theta = suggested_noise_weight(300, 40, noise_scale=0.5)
    loose = stable_principal_component_pursuit(
        _frame(observed), noise_weight=theta, event_threshold=0.5
    )
    tight = stable_principal_component_pursuit(
        _frame(observed), noise_weight=theta, event_threshold=3.0
    )
    assert tight.sparsity > loose.sparsity


def test_stable_pcp_rejects_nonpositive_dials() -> None:
    observed, _ = _low_rank_sparse_and_noise(seed=14)
    with pytest.raises(ValueError, match="noise_weight must be positive"):
        stable_principal_component_pursuit(_frame(observed), noise_weight=0.0, event_threshold=1.0)
    with pytest.raises(ValueError, match="event_threshold must be positive"):
        stable_principal_component_pursuit(_frame(observed), noise_weight=1.0, event_threshold=0.0)


# --------------------------------------------------------------------------- the model


def test_fit_robust_pca_hits_the_requested_rank_by_bisection() -> None:
    observed, _ = _low_rank_sparse_and_noise(n_obs=300, n_assets=40, rank=3, seed=15)
    panel = ReturnPanel(frame=_frame(observed), frequency=Frequency.DAILY)

    model = fit_robust_pca(panel, n_factors=3, event_threshold=1.5)
    assert model.decomposition.rank == 3
    assert model.pca.n_factors == 3
    assert model.noise_weight > 0
    corr = model.pca.factor_returns.frame.corr().to_numpy()
    np.testing.assert_allclose(corr, np.eye(3), atol=1e-8)


def test_fit_robust_pca_yields_a_genuinely_sparse_event_panel() -> None:
    observed, _ = _low_rank_sparse_and_noise(seed=16)
    panel = ReturnPanel(frame=_frame(observed), frequency=Frequency.DAILY)
    model = fit_robust_pca(panel, n_factors=3, event_threshold=1.5)
    assert model.decomposition.sparsity > 0.9


def test_fit_robust_pca_rejects_an_impossible_factor_count() -> None:
    observed, _ = _low_rank_sparse_and_noise(n_obs=300, n_assets=40, seed=17)
    panel = ReturnPanel(frame=_frame(observed), frequency=Frequency.DAILY)
    with pytest.raises(ValueError, match="n_factors must be in"):
        fit_robust_pca(panel, n_factors=40)
