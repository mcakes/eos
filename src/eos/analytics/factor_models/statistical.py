"""Statistical (PCA) factors over a wide cross-section.

This is the "large universe, small inference target" path: estimate the factor
structure from hundreds of single names, then attribute the index or the handful
of instruments you actually care about onto it. The components are unnamed by
construction — PC1 is almost always the market, and the rest need looking at
before you trust a label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.domain.factors import FactorReturns
from eos.domain.panels import ReturnPanel


@dataclass(frozen=True)
class PCAFactorModel:
    factor_returns: FactorReturns
    loadings: pd.DataFrame
    """instrument x factor — how each name in the estimation universe loads."""
    explained_variance_ratio: pd.Series
    standardised: bool

    @property
    def n_factors(self) -> int:
        return self.loadings.shape[1]


def fit_pca(
    returns: ReturnPanel,
    n_factors: int = 5,
    *,
    standardise: bool = True,
    min_coverage: float = 0.95,
) -> PCAFactorModel:
    """Extract `n_factors` principal components from a cross-section of returns.

    `standardise=True` decomposes the correlation matrix rather than the
    covariance matrix. Prefer it: on raw covariance, a handful of high-vol names
    dominate every component, and PC1 stops being "the market" and starts being
    "whatever was most volatile this window".
    """
    panel = returns.dropna_instruments(min_coverage)
    frame = panel.frame.dropna(axis=0, how="any")
    n_obs, n_assets = frame.shape
    if n_factors > min(n_obs, n_assets):
        raise ValueError(f"cannot extract {n_factors} factors from a {n_obs}x{n_assets} panel")

    x = frame.to_numpy()
    centred = x - x.mean(axis=0)
    scale = centred.std(axis=0, ddof=1) if standardise else np.ones(n_assets)
    if np.any(scale == 0):
        raise ValueError("constant return series in panel; drop it before fitting")
    z = centred / scale

    # SVD on the data matrix, not eigh on the covariance: numerically better
    # conditioned, and it is the same decomposition.
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    components = vt[:n_factors]  # (k, n_assets)
    variances = singular**2 / (n_obs - 1)
    evr = variances[:n_factors] / variances.sum()

    # Sign is arbitrary out of SVD; pin it so PC1 is "up when the market is up"
    # and successive refits do not flip sign on you.
    signs = np.where(components.sum(axis=1) < 0, -1.0, 1.0)
    components = components * signs[:, None]

    scores = z @ components.T  # (n_obs, k)
    names = [f"PC{i + 1}" for i in range(n_factors)]

    return PCAFactorModel(
        factor_returns=FactorReturns(
            frame=pd.DataFrame(scores, index=frame.index, columns=names),
            frequency=returns.frequency,
        ),
        loadings=pd.DataFrame(components.T, index=frame.columns, columns=names),
        explained_variance_ratio=pd.Series(evr, index=names),
        standardised=standardise,
    )
