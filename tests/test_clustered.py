from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eos.analytics.estimators.correlation import correlation
from eos.analytics.factor_models.clustered import (
    ClusteredFactorModel,
    correlation_distance,
    fit_clustered_factors,
    hierarchical_clustering,
)
from eos.analytics.factor_models.statistical import fit_pca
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


def _block_returns(
    n_obs: int,
    block_sizes: list[int],
    *,
    within: float,
    market: float,
    idio: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[list[int]], np.ndarray, np.ndarray]:
    """Market factor on every name, plus one factor per block on its members."""
    rng = np.random.default_rng(seed)
    n_assets = sum(block_sizes)

    market_factor = rng.normal(size=n_obs)
    data = market * np.outer(market_factor, np.ones(n_assets))

    blocks: list[list[int]] = []
    sector_factors: list[np.ndarray] = []
    start = 0
    for size in block_sizes:
        factor = rng.normal(size=n_obs)
        data[:, start : start + size] += within * factor[:, None]
        blocks.append(list(range(start, start + size)))
        sector_factors.append(factor)
        start += size

    data += idio * rng.normal(size=(n_obs, n_assets))
    return data, blocks, np.array(sector_factors).T, market_factor


def _recovers_blocks(labels: pd.Series, blocks: list[list[int]]) -> bool:
    """Each true block sits entirely in one cluster, and blocks map to distinct ones."""
    assigned = {}
    for i, block in enumerate(blocks):
        clusters = {labels.iloc[member] for member in block}
        if len(clusters) != 1:
            return False
        assigned[i] = clusters.pop()
    return len(set(assigned.values())) == len(blocks)


# --------------------------------------------------------------------------- distance


def test_correlation_distance_endpoints() -> None:
    frame = pd.DataFrame(
        np.eye(3),
        index=[equity("A"), equity("B"), equity("C")],
        columns=[equity("A"), equity("B"), equity("C")],
    )
    from eos.domain.matrices import CorrelationMatrix

    identity = CorrelationMatrix(frame=frame, n_obs=100, method=CorrelationMethod.PEARSON)
    d = correlation_distance(identity)
    # Orthogonal series: rho=0 -> distance sqrt(2).
    np.testing.assert_allclose(d, np.sqrt(2.0))


def test_correlation_distance_is_zero_for_identical_and_two_for_opposite() -> None:
    from eos.domain.matrices import CorrelationMatrix

    labels = [equity("A"), equity("B")]
    perfect = CorrelationMatrix(
        frame=pd.DataFrame([[1.0, 1.0], [1.0, 1.0]], index=labels, columns=labels),
        n_obs=100,
        method=CorrelationMethod.PEARSON,
    )
    opposite = CorrelationMatrix(
        frame=pd.DataFrame([[1.0, -1.0], [-1.0, 1.0]], index=labels, columns=labels),
        n_obs=100,
        method=CorrelationMethod.PEARSON,
    )
    assert correlation_distance(perfect)[0] == pytest.approx(0.0)
    assert correlation_distance(opposite)[0] == pytest.approx(2.0)


# --------------------------------------------------------------------------- clustering


def test_clustering_recovers_well_separated_blocks() -> None:
    data, blocks, _, _ = _block_returns(800, [15, 15, 15], within=1.2, market=0.0, seed=1)
    matrix = correlation(_panel(data), CorrelationMethod.SPEARMAN)
    clustering = hierarchical_clustering(matrix)

    assert clustering.n_clusters == 3
    assert _recovers_blocks(clustering.labels, blocks)
    assert clustering.silhouette > 0.3


def test_clustering_respects_an_explicit_k() -> None:
    data, _, _, _ = _block_returns(600, [10, 10, 10, 10], within=1.0, market=0.0, seed=2)
    matrix = correlation(_panel(data), CorrelationMethod.SPEARMAN)
    clustering = hierarchical_clustering(matrix, n_clusters=4)
    assert clustering.n_clusters == 4


def test_leaf_order_is_a_permutation_of_the_universe() -> None:
    data, _, _, _ = _block_returns(500, [8, 8], within=1.0, market=0.2, seed=3)
    matrix = correlation(_panel(data), CorrelationMethod.SPEARMAN)
    clustering = hierarchical_clustering(matrix)
    assert set(clustering.order) == set(matrix.instruments)
    assert len(clustering.order) == matrix.n_assets


def test_leaf_order_groups_blocks_contiguously() -> None:
    """Quasi-diagonalisation: the dendrogram order should not interleave blocks."""
    data, blocks, _, _ = _block_returns(800, [12, 12, 12], within=1.2, market=0.0, seed=4)
    matrix = correlation(_panel(data), CorrelationMethod.SPEARMAN)
    order = hierarchical_clustering(matrix).order

    positions = {inst: p for p, inst in enumerate(order)}
    instruments = matrix.instruments
    for block in blocks:
        spread = [positions[instruments[i]] for i in block]
        assert max(spread) - min(spread) == len(block) - 1  # contiguous


# --------------------------------------------------------------------------- factors


def test_fit_clustered_factors_recovers_sectors_and_certifies_them() -> None:
    data, blocks, _, _ = _block_returns(800, [15, 15, 15], within=0.9, market=1.0, seed=5)
    model = fit_clustered_factors(_panel(data))

    assert isinstance(model, ClusteredFactorModel)
    assert _recovers_blocks(model.clustering.labels, blocks)
    assert len(model.recoverable_factors) == 3
    for factor in model.factors:
        assert factor.squared_overlap is not None
        assert factor.squared_overlap > 0.8


def test_clustering_resolves_sectors_that_global_pca_cannot_separate() -> None:
    """The theoretical centrepiece.

    Eight equal-strength sectors leave global PCA with eight near-degenerate
    eigenvalues, so it may detect the eight-dimensional subspace but is free to
    rotate arbitrarily inside it — no global PC lines up with any one sector.
    Clustering gives each sector its own local PC1, which does.
    """
    sizes = [12] * 8
    data, _, sector_factors, _ = _block_returns(1000, sizes, within=0.7, market=1.0, seed=6)
    panel = _panel(data)

    model = fit_clustered_factors(panel, remove_market=True)
    cluster_returns = model.factor_returns.frame.drop(columns="market")

    # Each true sector factor is matched cleanly by exactly one cluster factor.
    best_cluster_match = []
    for k in range(8):
        corrs = cluster_returns.apply(
            lambda col, s=sector_factors[:, k]: abs(np.corrcoef(col.to_numpy(), s)[0, 1])
        )
        best_cluster_match.append(corrs.max())

    # Global PCA on the same market-removed data: match each sector to its best PC.
    from eos.analytics.factor_models.clustered import _standardise

    standardised = _standardise(panel.frame)
    full = correlation(panel, CorrelationMethod.PEARSON)
    market = full.eigenvectors["PC1"].to_numpy()
    residual = standardised.to_numpy() - np.outer(standardised.to_numpy() @ market, market)
    global_pcs = fit_pca(
        ReturnPanel(
            frame=pd.DataFrame(residual, index=panel.frame.index, columns=panel.frame.columns),
            frequency=Frequency.DAILY,
        ),
        n_factors=8,
    ).factor_returns.frame

    best_global_match = []
    for k in range(8):
        corrs = global_pcs.apply(
            lambda col, s=sector_factors[:, k]: abs(np.corrcoef(col.to_numpy(), s)[0, 1])
        )
        best_global_match.append(corrs.max())

    assert min(best_cluster_match) > 0.75  # every sector cleanly recovered locally
    assert np.mean(best_cluster_match) > np.mean(best_global_match) + 0.1


def test_removing_the_market_decorrelates_cluster_factors_from_the_market() -> None:
    """Without removal every cluster PC1 is the market again — the cluster factors
    are near-duplicates, all strongly correlated with the market. Removing it makes
    each cluster factor market-neutral and aligned with its own sector.

    Note what this does NOT claim: the cluster factors are not mutually orthogonal.
    Removing one common mode from K balanced groups forces the residuals to sum to
    ~zero, inducing a -1/(K-1) correlation among them; see the module docstring.
    """
    data, _, sectors, market_factor = _block_returns(
        800, [12, 12, 12], within=0.7, market=1.2, seed=7
    )
    panel = _panel(data)

    def market_alignment(model: ClusteredFactorModel) -> float:
        cols = [c for c in model.factor_returns.frame.columns if c != "market"]
        return float(
            np.mean(
                [
                    abs(np.corrcoef(model.factor_returns.frame[c].to_numpy(), market_factor)[0, 1])
                    for c in cols
                ]
            )
        )

    with_market = market_alignment(fit_clustered_factors(panel, remove_market=False))
    removed = fit_clustered_factors(panel, remove_market=True)

    assert with_market > 0.8  # cluster factors are dominated by the market when left in
    assert market_alignment(removed) < 0.1  # ...and market-neutral once removed

    # Each market-neutral cluster factor lines up with a distinct true sector.
    cols = [c for c in removed.factor_returns.frame.columns if c != "market"]
    for c in cols:
        best = max(
            abs(np.corrcoef(removed.factor_returns.frame[c].to_numpy(), sectors[:, k])[0, 1])
            for k in range(3)
        )
        assert best > 0.6


def test_market_removal_induces_the_expected_simplex_correlation() -> None:
    """The artifact, pinned down so it is documented behaviour, not a surprise.

    K balanced sectors minus their shared mode leaves factors constrained to sum
    to ~zero, so their pairwise correlation concentrates near -1/(K-1).
    """
    data, _, _, _ = _block_returns(1500, [15] * 4, within=0.7, market=1.0, seed=17)
    model = fit_clustered_factors(_panel(data), remove_market=True)
    cols = [c for c in model.factor_returns.frame.columns if c != "market"]
    corr = model.factor_returns.frame[cols].corr().to_numpy()
    off = corr[~np.eye(len(cols), dtype=bool)]
    assert off.mean() == pytest.approx(-1.0 / 3.0, abs=0.15)  # -1/(K-1), K=4


def test_market_factor_is_exposed_when_removed() -> None:
    data, _, _, market_factor = _block_returns(600, [10, 10], within=0.6, market=1.5, seed=8)
    model = fit_clustered_factors(_panel(data), remove_market=True)

    assert "market" in model.factor_returns.frame.columns
    recovered = model.factor_returns.frame["market"].to_numpy()
    assert abs(np.corrcoef(recovered, market_factor)[0, 1]) > 0.9


def test_no_market_column_when_not_removed() -> None:
    data, _, _, _ = _block_returns(600, [10, 10], within=0.8, market=0.3, seed=9)
    model = fit_clustered_factors(_panel(data), remove_market=False)
    assert "market" not in model.factor_returns.frame.columns


def test_local_threshold_is_far_below_the_global_one() -> None:
    """Why clustering works at all, made quantitative."""
    data, _, _, _ = _block_returns(1000, [12] * 8, within=0.7, market=1.0, seed=10)
    model = fit_clustered_factors(_panel(data))

    global_threshold = np.sqrt(96 / 1000)
    for factor in model.factors:
        assert factor.detection_threshold < global_threshold
        assert factor.detection_threshold == pytest.approx(np.sqrt(factor.size / 1000))


def test_silhouette_selection_is_not_gamed_into_singletons() -> None:
    """Three clean blocks plus a few idiosyncratic loners. The k-selector must not
    shave the loners into singleton clusters to inflate silhouette; it should keep
    something close to the three real blocks, not the maximum k."""
    rng = np.random.default_rng(21)
    block, blocks, _, _ = _block_returns(1000, [15, 15, 15], within=1.2, market=0.0, seed=21)
    loners = rng.normal(size=(1000, 5)) * 2.0
    matrix = correlation(_panel(np.column_stack([block, loners])), CorrelationMethod.SPEARMAN)

    clustering = hierarchical_clustering(matrix)
    # Was 24+ (the ceiling) before the singleton guard; should now be modest.
    assert clustering.n_clusters <= 8
    assert _recovers_blocks(clustering.labels, blocks)


def test_clusters_below_the_minimum_size_produce_no_factor() -> None:
    """The `min_cluster_size` gate: a cluster too small to carry a common factor
    is not dressed up as one."""
    data, _, _, _ = _block_returns(800, [15, 15, 15], within=1.0, market=0.5, seed=11)
    # Three blocks of 15, but demand 20 members — no cluster qualifies.
    model = fit_clustered_factors(_panel(data), n_clusters=3, min_cluster_size=20)
    assert model.factors == ()
    # ...and a reasonable floor keeps all three.
    ok = fit_clustered_factors(_panel(data), n_clusters=3, min_cluster_size=5)
    assert len(ok.factors) == 3


def test_to_frame_summarises_every_cluster() -> None:
    data, _, _, _ = _block_returns(800, [15, 15, 15], within=0.9, market=1.0, seed=12)
    model = fit_clustered_factors(_panel(data))
    table = model.to_frame()

    assert len(table) == len(model.factors)
    assert set(table.columns) >= {
        "size",
        "eigenvalue",
        "local_threshold",
        "squared_overlap",
        "recoverable",
    }
    assert (table["size"] >= 2).all()


def test_fit_clustered_factors_is_reproducible() -> None:
    data, _, _, _ = _block_returns(600, [12, 12], within=0.8, market=0.8, seed=13)
    a = fit_clustered_factors(_panel(data))
    b = fit_clustered_factors(_panel(data))
    pd.testing.assert_frame_equal(a.factor_returns.frame, b.factor_returns.frame)


def test_fit_clustered_factors_rejects_too_few_observations() -> None:
    with pytest.raises(ValueError, match="too few"):
        fit_clustered_factors(_panel(np.random.default_rng(14).normal(size=(3, 6))))
