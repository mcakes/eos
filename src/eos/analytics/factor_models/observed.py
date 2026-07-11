"""Observed (traded-proxy) factors.

Factors are the returns of things you can point at: SPY for market, XLK for tech,
SMH for semis. Interpretable, and the contributions land in units a trader
recognises.

The catch is collinearity. XLK is ~90% market. Regress NVDA on {SPY, XLK, SMH}
raw and you get a *negative* market beta — not because NVDA hedges the market,
but because the design matrix is nearly singular and the betas are trading
variance among themselves.

`Orthogonaliser` fixes the interpretation by imposing a strict order of
precedence: the market takes what it can explain, each later factor keeps only
the part of itself that the earlier ones did not span.

This is a change of basis, so it cannot change what the model explains in total —
only how the credit is divided. `total_return`, `residual` and `r_squared` are
invariant to `order`; `contributions` are not. That invariance is tested, and it
is the reason the decomposition is a decomposition of anything at all.

Fitting is separated from applying because the coefficients are *estimated
parameters*. Fit them on data that includes the day you are trying to explain and
you have leaked the future into the basis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.regression import weighted_ols
from eos.analytics.returns import exponential_weights
from eos.domain.factors import FactorReturns
from eos.domain.instruments import InstrumentId
from eos.domain.panels import ReturnPanel


def observed_factors(returns: ReturnPanel, factor_map: Mapping[str, InstrumentId]) -> FactorReturns:
    """Lift named columns out of a return panel into a factor set."""
    missing = {name: iid for name, iid in factor_map.items() if iid not in returns.frame.columns}
    if missing:
        raise KeyError(
            f"factor instruments absent from panel: {sorted(map(str, missing.values()))}"
        )
    frame = pd.DataFrame(
        {name: returns.frame[iid] for name, iid in factor_map.items()},
        index=returns.frame.index,
    )
    return FactorReturns(frame=frame, frequency=returns.frequency)


@dataclass(frozen=True)
class Orthogonaliser:
    """A fitted Gram-Schmidt basis, reusable on data it was not fitted on."""

    order: tuple[str, ...]
    intercepts: dict[str, float]
    loadings: dict[str, np.ndarray]
    """Factor name -> its regression coefficients on the *already-orthogonal* priors."""
    shifts: dict[str, float]
    """Restores each factor's original mean, which residualisation would otherwise
    strip and silently reallocate to the earlier factors' intercepts."""

    def apply(self, factors: FactorReturns) -> FactorReturns:
        missing = set(self.order) - set(factors.names)
        if missing:
            raise KeyError(f"factors {sorted(missing)} absent; orthogonaliser expects {self.order}")

        frame = factors.frame.loc[:, list(self.order)]
        out = pd.DataFrame(index=frame.index, columns=list(self.order), dtype="float64")
        out[self.order[0]] = frame[self.order[0]]

        for i, name in enumerate(self.order[1:], start=1):
            prior = out.iloc[:, :i].to_numpy()
            projected = self.intercepts[name] + prior @ self.loadings[name]
            out[name] = frame[name].to_numpy() - projected + self.shifts[name]

        return FactorReturns(frame=out, frequency=factors.frequency)


def fit_orthogonaliser(
    factors: FactorReturns, order: Sequence[str], *, half_life: int | None = None
) -> Orthogonaliser:
    """Estimate the basis on `factors`, which must contain no data after the event.

    `order` is an economic claim, not a detail: putting "market" first says that
    when tech and the market move together, the market gets the credit. Reverse
    the order and you reverse the attribution.

    `half_life=None` (equal weights) by default. The basis answers "what does
    'tech' mean, net of the market", and that definition should be stable rather
    than lurching with the last few weeks of data.
    """
    if set(order) != set(factors.names):
        raise ValueError(f"order must be a permutation of {factors.names}, got {tuple(order)}")

    frame = factors.frame.loc[:, list(order)].dropna()
    out = pd.DataFrame(index=frame.index, columns=list(order), dtype="float64")
    out[order[0]] = frame[order[0]]

    intercepts: dict[str, float] = {}
    loadings: dict[str, np.ndarray] = {}
    shifts: dict[str, float] = {}

    for i, name in enumerate(order[1:], start=1):
        prior = out.iloc[:, :i].to_numpy()
        target = frame[name].to_numpy()
        weights = exponential_weights(len(target), half_life)
        fit = weighted_ols(target, prior, weights)

        intercepts[name] = fit.alpha
        loadings[name] = fit.beta
        shifts[name] = float(np.mean(target) - np.mean(fit.residuals))
        out[name] = fit.residuals + shifts[name]

    return Orthogonaliser(
        order=tuple(order), intercepts=intercepts, loadings=loadings, shifts=shifts
    )


def orthogonalise(factors: FactorReturns, order: Sequence[str]) -> FactorReturns:
    """Fit and apply on the same sample.

    Correct for exploratory work on a closed sample. For attribution of a specific
    day, fit on the estimation window and `apply` to the event — otherwise the
    event day helps define the basis it is measured against.
    """
    return fit_orthogonaliser(factors, order).apply(factors)
