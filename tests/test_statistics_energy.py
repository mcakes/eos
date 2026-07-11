import numpy as np
import pandas as pd
import pytest

from eos.analytics.evaluation.energy import energy_score


def _cov(rho: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        [[1.0, rho], [rho, 1.0]], index=["A", "B"], columns=["A", "B"],
    )


def test_energy_score_is_finite_and_positive_for_typical_input() -> None:
    rng = np.random.default_rng(0)
    score = energy_score(_cov(0.5), np.array([0.1, -0.2]), n_samples=200, rng=rng)
    assert np.isfinite(score)
    assert score > 0.0


def test_energy_score_lower_for_observation_near_distribution_mean() -> None:
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    near = energy_score(
        _cov(0.0), np.array([0.0, 0.0]), n_samples=2000, rng=rng_a,
    )
    far = energy_score(
        _cov(0.0), np.array([5.0, 5.0]), n_samples=2000, rng=rng_b,
    )
    assert near < far


def test_energy_score_is_deterministic_with_seeded_rng() -> None:
    a = energy_score(
        _cov(0.3), np.array([0.1, 0.2]), n_samples=100,
        rng=np.random.default_rng(42),
    )
    b = energy_score(
        _cov(0.3), np.array([0.1, 0.2]), n_samples=100,
        rng=np.random.default_rng(42),
    )
    assert a == pytest.approx(b)


def test_energy_score_rejects_observation_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="length"):
        energy_score(_cov(), np.array([0.0]), n_samples=10)
