"""Cluster-then-PCA: resolve narrow factors a global fit cannot.

The BBP transition (`selection.detection_threshold`) says a factor is recoverable
only if `sum(beta^2) > sqrt(N/T)`. Widen the universe and the right-hand side
grows while a sector's signal does not, so global PCA loses exactly the narrow
structure you most want. Worse, when several sectors have comparable strength
their global eigenvalues are near-degenerate, and PCA is then free to rotate
arbitrarily within that subspace — the individual sector loadings come out mixed
even when the subspace itself is detected.

Clustering sidesteps both. Group the names by correlation first, then run PCA
*within* each group, where the effective dimension is N_c not N. A sector of 15
names has a local threshold of `sqrt(15/T)`, a fraction of the global one, and
its factor is PC1 locally instead of PC-k buried in the bulk. This is the
Lopez de Prado NCO line, with the eos addition that every cluster factor is
certified against its own local BBP diagnostic — a cluster is only reported as a
*factor* if its top eigenvector actually carries information.

Removing the market first is on by default. Without it, every name is correlated
through the market, PC1 of every cluster is just the market again, and the
"sector factors" are near-duplicates. Projecting out the global top component
leaves the residual sector structure that clustering is meant to find.

One caveat about that removal, because it surprises people. Subtracting a single
common mode from K roughly balanced sectors leaves their residual factors
constrained to sum to about zero, which forces a pairwise correlation near
-1/(K-1) among them — with four sectors, about -0.33. The cluster factors are
therefore market-neutral and each aligned with its own sector, but they are NOT
mutually orthogonal; they live on a simplex. If you need an orthogonal basis,
orthogonalise them explicitly (`factor_models.observed.orthogonalise`) rather
than assuming the removal delivered one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from eos.analytics.estimators.correlation import correlation as estimate_correlation
from eos.analytics.factor_models.selection import detection_threshold, spike_diagnostic
from eos.domain.factors import FactorReturns
from eos.domain.instruments import InstrumentId
from eos.domain.matrices import CorrelationMatrix, CorrelationMethod
from eos.domain.panels import ReturnKind, ReturnPanel


def correlation_distance(matrix: CorrelationMatrix) -> np.ndarray:
    """Condensed distance `sqrt(2(1 - rho))` over the correlation matrix.

    This is a proper metric, and — the fact that justifies Ward linkage below —
    it is the *Euclidean* distance between the unit-scaled return series: for
    standardised x, y with correlation rho, ||x - y||^2 = 2T(1 - rho). So Ward's
    variance criterion, which is only defined for Euclidean distances, is
    legitimate here rather than an abuse of the API.
    """
    rho = matrix.frame.to_numpy()
    squared = np.clip(2.0 * (1.0 - rho), 0.0, None)
    np.fill_diagonal(squared, 0.0)
    return squareform(np.sqrt(squared), checks=False)


@dataclass(frozen=True)
class Clustering:
    """A hierarchical partition of a universe."""

    labels: pd.Series
    """InstrumentId -> integer cluster id."""
    linkage: np.ndarray
    order: tuple[InstrumentId, ...]
    """Dendrogram leaf order — reorder a correlation matrix by this to see blocks."""
    silhouette: float
    method: str

    @property
    def n_clusters(self) -> int:
        return int(self.labels.nunique())

    def members(self, cluster: int) -> tuple[InstrumentId, ...]:
        return tuple(self.labels.index[self.labels == cluster])

    def sizes(self) -> dict[int, int]:
        unique, counts = np.unique(self.labels.to_numpy(), return_counts=True)
        return {int(cluster): int(count) for cluster, count in zip(unique, counts, strict=True)}


def _silhouette(distance: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette over a precomputed square distance matrix.

    s_i = (b_i - a_i) / max(a_i, b_i), where a_i is the mean distance to i's own
    cluster and b_i the smallest mean distance to any other cluster. Implemented
    here rather than pulled from sklearn to avoid the dependency for thirty lines.
    """
    clusters = np.unique(labels)
    n = len(labels)
    if len(clusters) < 2 or len(clusters) >= n:
        return -1.0

    scores = np.zeros(n)
    for i in range(n):
        own = labels == labels[i]
        own[i] = False
        if not own.any():
            # Singleton. By convention s=0, not 1 — otherwise the k-selector is
            # rewarded for shaving off lone points (their a=0 gives s=1), and
            # silhouette rises monotonically until every hard-to-place name is
            # its own cluster. That produced a 24-cluster, 13-singleton fit on the
            # live universe before this guard existed.
            continue
        a = distance[i, own].mean()
        b = min(distance[i, labels == other].mean() for other in clusters if other != labels[i])
        denominator = max(a, b)
        scores[i] = 0.0 if denominator == 0 else (b - a) / denominator
    return float(scores.mean())


def _select_n_clusters(distance: np.ndarray, tree: np.ndarray, k_min: int, k_max: int) -> int:
    """The k in [k_min, k_max] with the best mean silhouette."""
    best_k, best_score = k_min, -np.inf
    for k in range(k_min, k_max + 1):
        labels = fcluster(tree, k, criterion="maxclust")
        if len(np.unique(labels)) < 2:
            continue
        score = _silhouette(distance, labels)
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def hierarchical_clustering(
    matrix: CorrelationMatrix,
    *,
    method: str = "ward",
    n_clusters: int | None = None,
    min_clusters: int = 2,
    max_clusters: int | None = None,
) -> Clustering:
    """Cluster a correlation matrix; pick the cut by silhouette unless told k.

    `method` defaults to Ward, which the Euclidean nature of `correlation_distance`
    justifies and which yields compact, balanced clusters. `average` is the safe
    choice for any metric; `single` chains and is for seriation, not partitioning.

    A caution on the automatic `n_clusters`. Market sector structure is genuinely
    *hierarchical* — two macro groups resolve into eight sectors into finer
    sub-sectors, and every level is real — so there is no single correct k for
    silhouette to find. On real equity universes silhouette lands coarse (it peaks
    where a handful of macro groups separate) while a permutation gap statistic
    runs to the ceiling; neither identifies "the sectors". Treat the auto value as
    a starting point, read the dendrogram (`Clustering.order`, `.linkage`), and
    pass an explicit `n_clusters` for the granularity you actually want.
    """
    condensed = correlation_distance(matrix)
    tree = linkage(condensed, method=method)
    square = squareform(condensed)
    instruments = matrix.instruments

    if max_clusters is None:
        max_clusters = min(matrix.n_assets - 1, max(min_clusters, matrix.n_assets // 2))
    if n_clusters is None:
        n_clusters = _select_n_clusters(square, tree, min_clusters, max_clusters)

    labels = fcluster(tree, n_clusters, criterion="maxclust")
    order = tuple(instruments[i] for i in leaves_list(tree))
    return Clustering(
        labels=pd.Series(labels, index=matrix.frame.index),
        linkage=tree,
        order=order,
        silhouette=_silhouette(square, labels),
        method=method,
    )


@dataclass(frozen=True)
class ClusterFactor:
    """A within-cluster PC1, with its local recoverability certificate."""

    cluster_id: int
    members: tuple[InstrumentId, ...]
    loadings: pd.Series
    eigenvalue: float
    variance_explained: float
    """eigenvalue / cluster size — PC1's share of within-cluster variance."""
    detection_threshold: float
    """sqrt(N_c / T). Compare to the global sqrt(N / T) to see what clustering buys."""
    squared_overlap: float | None
    """BBP eigenvector overlap, computed with the *local* q = N_c/T. `None` if PC1
    does not even clear the local noise bulk — then this cluster is a grouping,
    not a factor."""

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def is_recoverable(self) -> bool:
        return self.squared_overlap is not None


@dataclass(frozen=True)
class ClusteredFactorModel:
    clustering: Clustering
    factors: tuple[ClusterFactor, ...]
    factor_returns: FactorReturns
    """Market factor (if removed) first, then one column per cluster factor."""
    market_removed: bool
    n_obs: int

    @property
    def recoverable_factors(self) -> tuple[ClusterFactor, ...]:
        return tuple(f for f in self.factors if f.is_recoverable)

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {
                "cluster": f"cluster_{f.cluster_id:02d}",
                "size": f.size,
                "eigenvalue": f.eigenvalue,
                "variance_explained": f.variance_explained,
                "local_threshold": f.detection_threshold,
                "squared_overlap": f.squared_overlap,
                "recoverable": f.is_recoverable,
                "members": ", ".join(m.symbol for m in f.members),
            }
            for f in self.factors
        ]
        return pd.DataFrame(rows).set_index("cluster")


def _standardise(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame - frame.mean()) / frame.std(ddof=1)


def fit_clustered_factors(
    returns: ReturnPanel,
    *,
    method: CorrelationMethod = CorrelationMethod.SPEARMAN,
    linkage_method: str = "ward",
    n_clusters: int | None = None,
    remove_market: bool = True,
    min_cluster_size: int = 2,
) -> ClusteredFactorModel:
    """Cluster the universe, then take within-cluster PC1 as each cluster's factor.

    With `remove_market`, the global top principal component is projected out
    first, so clustering sees the residual sector structure and each cluster
    factor is market-neutral by construction. The removed component is returned
    as the `market` column of `factor_returns`.

    Each cluster large enough to carry a factor (`min_cluster_size`) is certified:
    `ClusterFactor.squared_overlap` is the BBP eigenvector overlap at the local
    `q = N_c/T`, and a cluster whose PC1 does not clear its own noise bulk is
    reported but flagged `is_recoverable=False`.
    """
    frame = returns.frame.dropna(axis=0, how="any")
    n_obs = len(frame)
    if n_obs < min_cluster_size * 2:
        raise ValueError(f"{n_obs} complete observations is too few to cluster")

    standardised = _standardise(frame)
    columns: dict[str, np.ndarray] = {}

    # Cluster on the market-in correlation. Leaving the market in *helps* the
    # grouping: it lifts within-sector correlation above cross-sector, so the
    # blocks separate more cleanly than on market-removed residuals (on the live
    # 48-name universe, ~96% sector purity vs ~92%). The market is removed only
    # for what the factors *mean*, below — not for finding the groups.
    full = estimate_correlation(
        ReturnPanel(frame=frame, frequency=returns.frequency, kind=returns.kind), method
    )
    clustering = hierarchical_clustering(full, method=linkage_method, n_clusters=n_clusters)

    if remove_market:
        market = full.eigenvectors["PC1"].to_numpy()
        market_scores = standardised.to_numpy() @ market
        working = pd.DataFrame(
            standardised.to_numpy() - np.outer(market_scores, market),
            index=frame.index,
            columns=frame.columns,
        )
        columns["market"] = market_scores
    else:
        working = standardised

    factors: list[ClusterFactor] = []
    for cluster_id in sorted(clustering.sizes()):
        members = clustering.members(cluster_id)
        if len(members) < min_cluster_size:
            continue

        sub = working[list(members)]
        sub_matrix = estimate_correlation(
            ReturnPanel(frame=sub, frequency=returns.frequency, kind=ReturnKind.STANDARDISED),
            method,
        )
        loadings = sub_matrix.eigenvectors["PC1"]
        eigenvalue = float(sub_matrix.eigenvalues[0])
        scores = _standardise(sub).to_numpy() @ loadings.to_numpy()

        diagnostic = spike_diagnostic(eigenvalue, q=len(members) / n_obs)
        columns[f"cluster_{cluster_id:02d}"] = scores
        factors.append(
            ClusterFactor(
                cluster_id=cluster_id,
                members=members,
                loadings=loadings,
                eigenvalue=eigenvalue,
                variance_explained=eigenvalue / len(members),
                detection_threshold=detection_threshold(len(members), n_obs),
                squared_overlap=diagnostic.squared_overlap,
            )
        )

    return ClusteredFactorModel(
        clustering=clustering,
        factors=tuple(factors),
        factor_returns=FactorReturns(
            frame=pd.DataFrame(columns, index=frame.index), frequency=returns.frequency
        ),
        market_removed=remove_market,
        n_obs=n_obs,
    )
