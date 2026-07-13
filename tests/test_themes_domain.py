from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.domain.themes import (
    AnchoredTheme,
    DriftFinding,
    EmergingCandidate,
    MarketContext,
    ThemeHealth,
)


def _theme(name: str = "semis", members: tuple[str, ...] = ("A", "B", "C")) -> AnchoredTheme:
    loadings = pd.Series(np.ones(len(members)) / np.sqrt(len(members)), index=list(members))
    return AnchoredTheme(
        name=name,
        members=members,
        loadings=loadings,
        anchored_at=pd.Timestamp("2024-01-02"),
        anchor_n_obs=750,
        anchor_eigenvalue=2.1,
        anchor_squared_overlap=0.85,
    )


def test_anchored_theme_exposes_size_and_recoverability() -> None:
    theme = _theme()
    assert theme.size == 3
    assert theme.is_recoverable


def test_anchored_theme_rejects_loadings_that_do_not_match_members() -> None:
    with pytest.raises(ValueError, match="loadings index must match members"):
        AnchoredTheme(
            name="semis",
            members=("A", "B"),
            loadings=pd.Series([1.0, 0.0], index=["A", "Z"]),
            anchored_at=pd.Timestamp("2024-01-02"),
            anchor_n_obs=750,
            anchor_eigenvalue=2.1,
            anchor_squared_overlap=0.85,
        )


def test_anchored_theme_normalises_loadings_to_unit_norm() -> None:
    """A frozen loading vector is a direction. Its scale is meaningless and, left
    free, would silently rescale every theme return series."""
    theme = AnchoredTheme(
        name="semis",
        members=("A", "B"),
        loadings=pd.Series([3.0, 4.0], index=["A", "B"]),
        anchored_at=pd.Timestamp("2024-01-02"),
        anchor_n_obs=750,
        anchor_eigenvalue=1.5,
        anchor_squared_overlap=0.6,
    )
    assert float(np.linalg.norm(theme.loadings.to_numpy())) == pytest.approx(1.0)
    assert theme.loadings["A"] == pytest.approx(0.6)


def test_anchored_theme_with_no_overlap_is_not_recoverable() -> None:
    theme = AnchoredTheme(
        name="weak",
        members=("A", "B"),
        loadings=pd.Series([0.6, 0.8], index=["A", "B"]),
        anchored_at=pd.Timestamp("2024-01-02"),
        anchor_n_obs=750,
        anchor_eigenvalue=1.0,
        anchor_squared_overlap=None,
    )
    assert not theme.is_recoverable


def _health(**overrides: object) -> ThemeHealth:
    base: dict[str, object] = {
        "name": "semis",
        "as_of": pd.Timestamp("2026-06-30"),
        "n_obs": 126,
        "mean_correlation": 0.55,
        "squared_overlap": 0.8,
        "detection_threshold": 0.35,
        "eigenvalue": 2.2,
        "variance_share": 0.12,
        "angle_degrees": 8.0,
        "angle_ci_low": 3.0,
        "angle_ci_high": 14.0,
    }
    base.update(overrides)
    return ThemeHealth(**base)  # type: ignore[arg-type]


def test_theme_health_recoverable_tracks_squared_overlap() -> None:
    assert _health().is_recoverable
    assert not _health(squared_overlap=None).is_recoverable


def test_theme_health_drift_uses_the_ci_lower_bound_not_the_point_estimate() -> None:
    """Drift is a claim about *significance*. A big angle whose CI reaches the
    floor is a noisy estimate, not a rotating theme."""
    assert not _health(angle_degrees=25.0, angle_ci_low=2.0).is_drifting
    assert _health(angle_degrees=25.0, angle_ci_low=16.0).is_drifting


def test_theme_health_drift_threshold_is_configurable() -> None:
    assert _health(angle_ci_low=12.0).is_drifting_beyond(10.0)
    assert not _health(angle_ci_low=12.0).is_drifting_beyond(20.0)


def test_emerging_candidate_detects_fission() -> None:
    """A residual block sitting inside an existing theme is that theme splitting."""
    inside = EmergingCandidate(
        members=("A", "B"),
        loadings=pd.Series([0.6, 0.8], index=["A", "B"]),
        as_of=pd.Timestamp("2026-06-30"),
        n_obs=120,
        eigenvalue=1.8,
        squared_overlap=0.7,
        detection_threshold=0.3,
        mean_correlation=0.5,
        parent_theme="semis",
    )
    assert inside.is_fission
    assert inside.size == 2

    fresh = EmergingCandidate(
        members=("X", "Y"),
        loadings=pd.Series([0.6, 0.8], index=["X", "Y"]),
        as_of=pd.Timestamp("2026-06-30"),
        n_obs=120,
        eigenvalue=1.8,
        squared_overlap=0.7,
        detection_threshold=0.3,
        mean_correlation=0.5,
        parent_theme=None,
    )
    assert not fresh.is_fission


def test_anchored_theme_rejects_non_positive_anchor_n_obs() -> None:
    with pytest.raises(ValueError, match="n_obs must be positive"):
        AnchoredTheme(
            name="semis",
            members=("A",),
            loadings=pd.Series([1.0], index=["A"]),
            anchored_at=pd.Timestamp("2024-01-02"),
            anchor_n_obs=0,
            anchor_eigenvalue=1.0,
            anchor_squared_overlap=0.5,
        )


def test_theme_health_rejects_non_positive_n_obs() -> None:
    with pytest.raises(ValueError, match="n_obs must be positive"):
        _health(n_obs=0)


def test_emerging_candidate_rejects_non_positive_n_obs() -> None:
    with pytest.raises(ValueError, match="n_obs must be positive"):
        EmergingCandidate(
            members=("A", "B"),
            loadings=pd.Series([0.6, 0.8], index=["A", "B"]),
            as_of=pd.Timestamp("2026-06-30"),
            n_obs=-1,
            eigenvalue=1.8,
            squared_overlap=0.7,
            detection_threshold=0.3,
            mean_correlation=0.5,
            parent_theme=None,
        )


def test_emerging_candidate_rejects_loadings_that_do_not_match_members() -> None:
    """Set-equal but reordered must also fail: a reordered index would silently
    line up the wrong loading with the wrong member in any downstream projection."""
    with pytest.raises(ValueError, match="loadings index must match members"):
        EmergingCandidate(
            members=("A", "B"),
            loadings=pd.Series([0.6, 0.8], index=["B", "A"]),
            as_of=pd.Timestamp("2026-06-30"),
            n_obs=120,
            eigenvalue=1.8,
            squared_overlap=0.7,
            detection_threshold=0.3,
            mean_correlation=0.5,
            parent_theme=None,
        )


def test_market_context_filters_waning_drifting_and_channels() -> None:
    healthy = _health(name="healthy")
    dissolving = _health(name="dissolving", squared_overlap=None)
    rotating = _health(name="rotating", angle_degrees=30.0, angle_ci_low=22.0)

    findings = (
        DriftFinding(
            channel="theme_x_theme",
            subject="semis~energy",
            delta=0.4,
            standard_error=0.1,
            z=4.0,
            p_value=1e-4,
            p_adjusted=1e-3,
            rejected=True,
        ),
        DriftFinding(
            channel="name_to_theme",
            subject="TSLA~semis",
            delta=0.05,
            standard_error=0.2,
            z=0.25,
            p_value=0.8,
            p_adjusted=1.0,
            rejected=False,
        ),
    )

    context = MarketContext(
        as_of=pd.Timestamp("2026-06-30"),
        health=(healthy, dissolving, rotating),
        emerging=(),
        drift=findings,
        vocabulary=(_theme("healthy"), _theme("dissolving"), _theme("rotating")),
    )

    assert [h.name for h in context.waning()] == ["dissolving"]
    assert [h.name for h in context.drifting()] == ["rotating"]
    assert len(context.findings("theme_x_theme")) == 1
    assert len(context.significant()) == 1


def test_significant_sorts_correctly_when_a_rejected_finding_has_nan_z() -> None:
    """`z = nan` arises whenever the standard error underneath a two-sample test
    was degenerate (see `_significance._two_sided`). `sorted(..., key=lambda f:
    abs(f.z))` does not merely misplace such an element -- because `NaN < x` and
    `x < NaN` are both False, a single NaN anywhere in the key sequence breaks
    the comparisons Python's sort relies on and the *entire list* can come back
    in input order, silently. So the input order here is deliberately not
    already sorted by |z|, and the NaN sits in the middle, not at either end --
    the exact shape that defeats a naive sort without raising anything.
    """

    def _finding(z: float) -> DriftFinding:
        return DriftFinding(
            channel="name_to_theme",
            subject=f"z={z}",
            delta=0.1,
            standard_error=0.1,
            z=z,
            p_value=0.01,
            p_adjusted=0.01,
            rejected=True,
        )

    findings = (_finding(1.0), _finding(float("nan")), _finding(5.0), _finding(3.0))

    context = MarketContext(
        as_of=pd.Timestamp("2026-06-30"),
        health=(),
        emerging=(),
        drift=findings,
        vocabulary=(),
    )

    result = context.significant()
    zs = [f.z for f in result]

    assert not any(np.isnan(z) for z in zs), "an unrankable finding must not appear in the set"
    assert zs == [5.0, 3.0, 1.0]
