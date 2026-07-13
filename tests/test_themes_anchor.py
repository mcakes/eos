from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.themes.anchor import (
    anchor_themes,
    market_return,
    require_standardised,
    theme_returns,
)
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.timeframe import Frequency


def block_panel(
    n_obs: int = 750,
    block_sizes: tuple[int, ...] = (6, 6, 6),
    *,
    within: float = 1.2,
    market: float = 0.8,
    seed: int = 0,
) -> ReturnPanel:
    """A panel with a market factor and one planted factor per block."""
    rng = np.random.default_rng(seed)
    n_assets = sum(block_sizes)

    data = market * np.outer(rng.normal(size=n_obs), np.ones(n_assets))
    start = 0
    for size in block_sizes:
        data[:, start : start + size] += within * rng.normal(size=n_obs)[:, None]
        start += size
    data += rng.normal(size=(n_obs, n_assets))

    return ReturnPanel(
        frame=pd.DataFrame(
            data,
            index=pd.bdate_range("2020-01-01", periods=n_obs),
            columns=[f"S{i:02d}" for i in range(n_assets)],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )


def test_require_standardised_rejects_a_log_panel() -> None:
    """The frozen-loadings-are-fixed-weights claim only holds on a devolatised
    panel. Re-standardising per window would drift the effective weights."""
    panel = block_panel()
    log_panel = ReturnPanel(frame=panel.frame, frequency=Frequency.DAILY, kind=ReturnKind.LOG)
    with pytest.raises(ValueError, match="STANDARDISED"):
        require_standardised(log_panel)


def test_anchor_recovers_the_planted_blocks() -> None:
    themes = anchor_themes(block_panel(), n_clusters=3)

    assert len(themes) == 3
    recovered = {frozenset(t.members) for t in themes}
    expected = {
        frozenset(f"S{i:02d}" for i in range(0, 6)),
        frozenset(f"S{i:02d}" for i in range(6, 12)),
        frozenset(f"S{i:02d}" for i in range(12, 18)),
    }
    assert recovered == expected


def test_anchored_loadings_are_unit_norm_and_indexed_by_members() -> None:
    for theme in anchor_themes(block_panel(), n_clusters=3):
        assert tuple(theme.loadings.index) == theme.members
        assert float(np.linalg.norm(theme.loadings.to_numpy())) == pytest.approx(1.0)


def test_anchor_accepts_human_names() -> None:
    themes = anchor_themes(block_panel(), n_clusters=3, names={1: "alpha", 2: "beta", 3: "gamma"})
    assert sorted(t.name for t in themes) == ["alpha", "beta", "gamma"]


def test_unnamed_themes_get_stable_generated_names() -> None:
    themes = anchor_themes(block_panel(), n_clusters=3)
    assert all(t.name.startswith("theme_") for t in themes)
    assert len({t.name for t in themes}) == 3


def test_theme_returns_is_a_pure_projection_not_a_refit() -> None:
    """THE defining property. Scoring must be exactly `frame[members] @ loadings`.

    Computed here from the frozen vector alone, with no reference to the scoring
    implementation — if `theme_returns` refitted anything, this would fail.
    """
    panel = block_panel()
    themes = anchor_themes(panel, n_clusters=3)
    scored = theme_returns(panel, themes)

    for theme in themes:
        expected = panel.frame[list(theme.members)].to_numpy() @ theme.loadings.to_numpy()
        np.testing.assert_allclose(scored.frame[theme.name].to_numpy(), expected, rtol=1e-10)


def test_theme_returns_on_a_later_window_uses_the_same_frozen_weights() -> None:
    """Score the SAME theme on a disjoint window: the weights must not change."""
    panel = block_panel(n_obs=750)
    themes = anchor_themes(panel, n_clusters=3)

    later = ReturnPanel(
        frame=panel.frame.iloc[-126:],
        frequency=panel.frequency,
        kind=ReturnKind.STANDARDISED,
    )
    scored = theme_returns(later, themes)

    theme = themes[0]
    expected = later.frame[list(theme.members)].to_numpy() @ theme.loadings.to_numpy()
    np.testing.assert_allclose(scored.frame[theme.name].to_numpy(), expected, rtol=1e-10)
    assert len(scored.frame) == 126


def test_theme_returns_raises_when_a_member_is_missing_from_the_panel() -> None:
    panel = block_panel()
    themes = anchor_themes(panel, n_clusters=3)
    thinner = ReturnPanel(
        frame=panel.frame.drop(columns=[themes[0].members[0]]),
        frequency=panel.frequency,
        kind=ReturnKind.STANDARDISED,
    )
    with pytest.raises(KeyError, match="not in panel"):
        theme_returns(thinner, themes)


def test_market_return_is_the_first_principal_component_score() -> None:
    panel = block_panel()
    series = market_return(panel)
    assert len(series) == len(panel.frame)
    # The market loads on everything, so it must correlate strongly with the
    # cross-sectional mean — a definition independent of the PCA implementation.
    cross_sectional_mean = panel.frame.mean(axis=1)
    assert abs(float(np.corrcoef(series, cross_sectional_mean)[0, 1])) > 0.95


def test_recoverable_only_drops_blocks_that_never_cleared_their_own_noise() -> None:
    """A panel of pure noise has no factors. Anchoring it must yield nothing."""
    rng = np.random.default_rng(7)
    noise = ReturnPanel(
        frame=pd.DataFrame(
            rng.normal(size=(750, 18)),
            index=pd.bdate_range("2020-01-01", periods=750),
            columns=[f"S{i:02d}" for i in range(18)],
        ),
        frequency=Frequency.DAILY,
        kind=ReturnKind.STANDARDISED,
    )
    assert anchor_themes(noise, n_clusters=3) == ()
