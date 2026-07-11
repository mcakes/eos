from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.subspace import (
    align_rotation,
    align_signs,
    grassmann_distance,
    principal_angles,
    rolling_subspace_stability,
    subspace_overlap,
)
from eos.domain.instruments import equity
from eos.domain.panels import ReturnPanel
from eos.domain.timeframe import Frequency


def _panel(data: np.ndarray) -> ReturnPanel:
    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2018-01-01", periods=len(data)),
            columns=[equity(f"S{i:02d}") for i in range(data.shape[1])],
        ),
        frequency=Frequency.DAILY,
    )


def test_identical_subspaces_have_zero_angle() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 3))
    np.testing.assert_allclose(principal_angles(a, a), 0.0, atol=1e-7)
    assert subspace_overlap(a, a) == pytest.approx(1.0)
    assert grassmann_distance(a, a) == pytest.approx(0.0, abs=1e-7)


def test_orthogonal_subspaces_have_right_angles() -> None:
    basis = np.eye(6)
    a, b = basis[:, :2], basis[:, 2:4]
    np.testing.assert_allclose(principal_angles(a, b), np.pi / 2, atol=1e-9)
    assert subspace_overlap(a, b) == pytest.approx(0.0, abs=1e-9)


def test_angles_are_blind_to_sign_flips_and_rotation() -> None:
    """The gauge invariance that motivates the whole module. A rotated, sign-
    flipped, rescaled basis spans the same subspace and must measure as identical."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=(15, 3))

    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    disguised = (a @ rotation) * np.array([1.0, -1.0, 1.0]) * 5.0

    assert subspace_overlap(a, disguised) == pytest.approx(1.0, abs=1e-8)


def test_partially_shared_subspace_lands_between() -> None:
    basis = np.eye(6)
    a = basis[:, :2]
    b = basis[:, 1:3]  # shares exactly one direction
    angles = principal_angles(a, b)
    assert angles[0] == pytest.approx(0.0, abs=1e-9)
    assert angles[1] == pytest.approx(np.pi / 2, abs=1e-9)
    assert subspace_overlap(a, b) == pytest.approx(0.5, abs=1e-9)


def test_principal_angles_reject_mismatched_ambient_dimensions() -> None:
    with pytest.raises(ValueError, match="ambient dimensions"):
        principal_angles(np.eye(4)[:, :2], np.eye(5)[:, :2])


def test_align_signs_flips_columns_to_match() -> None:
    rng = np.random.default_rng(2)
    reference = rng.normal(size=(10, 3))
    flipped = reference * np.array([1.0, -1.0, -1.0])
    np.testing.assert_allclose(align_signs(flipped, reference), reference)


def test_align_signs_leaves_agreeing_columns_untouched() -> None:
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(10, 2))
    np.testing.assert_allclose(align_signs(reference, reference), reference)


def test_align_rotation_undoes_a_rotation_within_the_subspace() -> None:
    rng = np.random.default_rng(4)
    reference = np.linalg.qr(rng.normal(size=(12, 3)))[0]
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]

    aligned = align_rotation(reference @ rotation, reference)
    np.testing.assert_allclose(aligned, reference, atol=1e-8)


def test_align_rotation_cannot_manufacture_agreement() -> None:
    """If the subspaces genuinely differ, no rotation closes the gap — and the
    Grassmann distance says exactly how much remains."""
    basis = np.eye(8)
    a, b = basis[:, :3], basis[:, 3:6]
    residual = np.linalg.norm(align_rotation(a, b) - b)
    assert residual > 1.0
    assert grassmann_distance(a, b) == pytest.approx(np.pi / 2 * np.sqrt(3), abs=1e-8)


# --------------------------------------------------------------------------- rolling


def _stationary(n_obs: int, n_assets: int = 12, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n_obs, 2))
    betas = rng.normal(loc=0.8, scale=0.2, size=(2, n_assets))
    return factors @ betas + rng.normal(scale=0.4, size=(n_obs, n_assets))


def test_rolling_stability_is_high_when_the_structure_does_not_move() -> None:
    stability = rolling_subspace_stability(
        _panel(_stationary(1500)), n_factors=2, window=252, step=63
    )
    assert stability.median_overlap > 0.9
    assert set(stability.frame.columns) == {"overlap", "grassmann", "max_angle_deg"}


def test_rolling_stability_falls_when_the_loadings_change() -> None:
    """A structural break in the loadings must be visible as a subspace rotation,
    not hidden by eigenvector sign flips."""
    rng = np.random.default_rng(6)
    n_assets = 12
    factors = rng.normal(size=(1500, 2))
    idio = rng.normal(scale=0.4, size=(1500, n_assets))

    before = rng.normal(loc=0.8, scale=0.2, size=(2, n_assets))
    after = rng.normal(loc=0.8, scale=0.2, size=(2, n_assets))
    data = np.vstack([factors[:750] @ before, factors[750:] @ after]) + idio

    stable = rolling_subspace_stability(_panel(_stationary(1500)), n_factors=2, window=252, step=63)
    broken = rolling_subspace_stability(_panel(data), n_factors=2, window=252, step=63)

    assert broken.frame["overlap"].min() < stable.frame["overlap"].min()


def test_rolling_stability_needs_two_windows_of_history() -> None:
    with pytest.raises(ValueError, match="at least"):
        rolling_subspace_stability(_panel(_stationary(300)), n_factors=2, window=252)


def test_rolling_stability_rejects_a_universe_narrower_than_k() -> None:
    with pytest.raises(ValueError, match="complete columns"):
        rolling_subspace_stability(_panel(_stationary(1000, n_assets=2)), n_factors=5, window=252)
