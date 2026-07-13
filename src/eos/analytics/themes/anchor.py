"""Build the theme vocabulary once, then score it forever by projection.

`fit_clustered_factors` recomputes loadings on every call, so cluster identity
churns between windows: cluster 3 this month is not cluster 3 last month. That is
fatal for comprehension — a vocabulary that changes every week cannot be learned.

So the vocabulary is fitted once, on a long reference window, and *frozen*. Every
later window scores the frozen loading vector by projection. There is therefore no
cluster-matching problem to solve, because clusters are never re-derived.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from eos.analytics.estimators.correlation import correlation as estimate_correlation
from eos.analytics.factor_models.clustered import fit_clustered_factors
from eos.domain.factors import FactorReturns
from eos.domain.matrices import CorrelationMethod
from eos.domain.panels import ReturnKind, ReturnPanel
from eos.domain.themes import AnchoredTheme


def require_standardised(returns: ReturnPanel) -> None:
    """Refuse anything but a devolatised panel.

    Frozen loadings are only *fixed portfolio weights* if the panel they act on is
    already standardised by a causal volatility estimate (see
    `estimators.volatility.devolatise`, whose `.shift(1)` keeps it honest). Were we
    to re-standardise inside each window, the effective weight on name i would be
    `loading_i / sigma_i,window` and would drift with volatility — the theme
    return series would no longer be a comparable object across time, and the
    entire premise of this layer would be quietly false.
    """
    if returns.kind is not ReturnKind.STANDARDISED:
        raise ValueError(
            f"themes require a devolatised panel (ReturnKind.STANDARDISED), got {returns.kind}. "
            "Use estimators.volatility.devolatise first."
        )


def market_return(returns: ReturnPanel) -> pd.Series:
    """The global PC1 score — the mode every name loads on."""
    require_standardised(returns)
    frame = returns.frame.dropna(axis=0, how="any")
    matrix = estimate_correlation(
        ReturnPanel(frame=frame, frequency=returns.frequency, kind=returns.kind),
        CorrelationMethod.SPEARMAN,
    )
    loadings = matrix.eigenvectors["PC1"].to_numpy()
    return pd.Series(frame.to_numpy() @ loadings, index=frame.index, name="market")


def anchor_themes(
    returns: ReturnPanel,
    *,
    n_clusters: int,
    names: dict[int, str] | None = None,
    min_cluster_size: int = 3,
    recoverable_only: bool = True,
) -> tuple[AnchoredTheme, ...]:
    """Fit the vocabulary on a reference window and freeze it.

    `n_clusters` is required, and deliberately so. Auto-selection is unreliable on
    real universes: sector structure is genuinely hierarchical — macro groups
    resolve into sectors into sub-sectors, and every level is real — so there is no
    single true k for silhouette to find. It lands coarse; the gap statistic runs
    to the ceiling. Read the dendrogram and choose.

    With `recoverable_only` (the default), a block whose PC1 does not clear its own
    local BBP threshold is *not* admitted to the vocabulary. It is a grouping, not
    a factor: below the transition the estimated eigenvector is asymptotically
    orthogonal to the truth, so freezing it would anchor the vocabulary to noise.
    """
    require_standardised(returns)

    model = fit_clustered_factors(
        returns,
        n_clusters=n_clusters,
        remove_market=True,
        min_cluster_size=min_cluster_size,
    )

    anchored_at = pd.Timestamp(returns.frame.index[-1])
    chosen = model.recoverable_factors if recoverable_only else model.factors

    themes = [
        AnchoredTheme(
            name=(names or {}).get(factor.cluster_id, f"theme_{factor.cluster_id:02d}"),
            members=factor.members,
            loadings=factor.loadings,
            anchored_at=anchored_at,
            anchor_n_obs=model.n_obs,
            anchor_eigenvalue=factor.eigenvalue,
            anchor_squared_overlap=factor.squared_overlap,
        )
        for factor in chosen
    ]
    return tuple(themes)


def theme_returns(returns: ReturnPanel, themes: Sequence[AnchoredTheme]) -> FactorReturns:
    """Score frozen themes on any window: `frame[members] @ frozen_loadings`.

    A projection, never a refit. This is the whole point — the linear combination
    is identical in every window, so the series is comparable across time and
    across regimes. It is a fixed portfolio, not a moving target.
    """
    require_standardised(returns)
    frame = returns.frame

    columns: dict[str, np.ndarray] = {}
    for theme in themes:
        missing = [m for m in theme.members if m not in frame.columns]
        if missing:
            raise KeyError(f"theme {theme.name!r} members not in panel: {missing}")
        columns[theme.name] = frame[list(theme.members)].to_numpy() @ theme.loadings.to_numpy()

    return FactorReturns(
        frame=pd.DataFrame(columns, index=frame.index), frequency=returns.frequency
    )
