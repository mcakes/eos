import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eos.analytics.density.empirical.kde2d import KDE2DResult
from eos.viz.density import plot_density_heatmap
from eos.viz.residual import plot_residual_heatmap
from eos.viz.scatter import plot_return_scatter


def _make_kde_result(gridsize: int = 32, signed: bool = False) -> KDE2DResult:
    rng = np.random.default_rng(0)
    grid = rng.uniform(0.0, 1.0, size=(gridsize, gridsize))
    if signed:
        grid = grid - 0.5
    return KDE2DResult(
        grid=grid,
        x_edges=np.linspace(0.0, 1.0, gridsize),
        y_edges=np.linspace(0.0, 1.0, gridsize),
        bandwidth=(0.1, 0.1),
        n_obs=1000,
    )


def test_plot_density_heatmap_creates_image_on_provided_axes() -> None:
    fig, ax = plt.subplots()
    result = _make_kde_result()
    out = plot_density_heatmap(ax, result)
    assert out is ax
    assert len(ax.images) > 0
    plt.close(fig)


def test_plot_density_heatmap_creates_axes_when_none() -> None:
    result = _make_kde_result()
    out = plot_density_heatmap(None, result)
    assert isinstance(out, plt.Axes)
    plt.close(out.figure)


def test_plot_density_heatmap_accepts_all_color_schemes() -> None:
    result = _make_kde_result()
    for scheme in ("thermal", "ocean", "diverge"):
        fig, ax = plt.subplots()
        plot_density_heatmap(ax, result, colorscheme=scheme)
        assert len(ax.images) > 0
        plt.close(fig)


def test_plot_density_heatmap_draws_contours_when_requested() -> None:
    result = _make_kde_result()
    fig, ax = plt.subplots()
    plot_density_heatmap(ax, result, contour_levels=(0.25, 0.5, 0.75))
    assert len(ax.collections) > 0
    plt.close(fig)


def test_plot_residual_heatmap_uses_diverging_palette() -> None:
    fig, ax = plt.subplots()
    result = _make_kde_result(signed=True)
    out = plot_residual_heatmap(ax, result)
    assert out is ax
    assert len(ax.images) > 0
    plt.close(fig)


def test_plot_return_scatter_creates_collection() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    y = rng.standard_normal(500)
    fig, ax = plt.subplots()
    out = plot_return_scatter(ax, x, y)
    assert out is ax
    assert len(ax.collections) > 0
    plt.close(fig)


def test_plot_return_scatter_colors_by_regime() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(300)
    y = rng.standard_normal(300)
    regimes = rng.integers(0, 3, size=300)
    fig, ax = plt.subplots()
    plot_return_scatter(
        ax, x, y, regimes=regimes,
        regime_palette={0: "#22d3ee", 1: "#34d399", 2: "#f87171"},
    )
    assert len(ax.collections) == 3
    plt.close(fig)


def test_plot_return_scatter_creates_axes_when_none() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal(100)
    y = rng.standard_normal(100)
    out = plot_return_scatter(None, x, y)
    assert isinstance(out, plt.Axes)
    plt.close(out.figure)


import pandas as pd

from eos.viz.tail import plot_tail_dependence


def _make_td_df(*, lam_lower: float = 0.1, lam_upper: float = 0.05) -> pd.DataFrame:
    qs = np.array([0.01, 0.05, 0.10, 0.20, 0.50])
    return pd.DataFrame({
        "q": qs,
        "lambda_lower": np.full_like(qs, lam_lower),
        "lambda_upper": np.full_like(qs, lam_upper),
    })


def test_plot_tail_dependence_empirical_only_draws_two_lines() -> None:
    fig, ax = plt.subplots()
    out = plot_tail_dependence(ax, _make_td_df())
    assert out is ax
    # Two empirical lines (lower + upper) and one independence reference line
    assert len(ax.lines) == 3
    plt.close(fig)


def test_plot_tail_dependence_with_model_overlay_draws_four_lines() -> None:
    fig, ax = plt.subplots()
    plot_tail_dependence(
        ax, _make_td_df(lam_lower=0.2),
        model=_make_td_df(lam_lower=0.0, lam_upper=0.0),
    )
    # 2 empirical + 2 model + 1 independence reference = 5 lines
    assert len(ax.lines) == 5
    plt.close(fig)


def test_plot_tail_dependence_hides_independence_when_disabled() -> None:
    fig, ax = plt.subplots()
    plot_tail_dependence(ax, _make_td_df(), show_independence=False)
    assert len(ax.lines) == 2
    plt.close(fig)


def test_plot_tail_dependence_creates_axes_when_none() -> None:
    out = plot_tail_dependence(None, _make_td_df())
    assert isinstance(out, plt.Axes)
    plt.close(out.figure)
