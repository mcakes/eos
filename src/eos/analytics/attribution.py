"""Decompose a single period's move into factor contributions and a residual."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from eos.analytics.regression import weighted_ols
from eos.analytics.returns import exponential_weights
from eos.domain.factors import Attribution, Exposures, FactorReturns
from eos.domain.instruments import InstrumentId


class InsufficientHistory(ValueError):
    pass


def training_window(
    index: pd.DatetimeIndex, as_of: pd.Timestamp, lookback: int
) -> pd.DatetimeIndex:
    """The `lookback` observations strictly before `as_of`.

    Every parameter applied at `as_of` — betas, and the orthogonalisation basis —
    must be estimated on exactly this window. Anything fitted on a window that
    includes `as_of` has seen the answer, and its residual is no longer a
    measure of surprise. One definition, used everywhere, so that cannot drift.
    """
    return index[index < as_of][-lookback:]


def estimate_exposures(
    target: pd.Series,
    factors: FactorReturns,
    *,
    target_id: InstrumentId,
    half_life: int | None = 63,
    min_obs: int = 60,
) -> Exposures:
    """Fit betas of `target` on `factors` over their full common history.

    The caller is responsible for having already trimmed the window — this
    function fits everything it is given. `attribute` does that trimming.
    """
    aligned = pd.concat([target.rename("__y"), factors.frame], axis=1).dropna()
    if len(aligned) < min_obs:
        raise InsufficientHistory(f"{len(aligned)} usable observations, need {min_obs}")

    y = aligned["__y"].to_numpy()
    x = aligned.drop(columns="__y").to_numpy()
    weights = exponential_weights(len(aligned), half_life)
    fit = weighted_ols(y, x, weights)

    return Exposures(
        target=target_id,
        betas=pd.Series(fit.beta, index=factors.names),
        alpha=fit.alpha,
        r_squared=fit.r_squared,
        residual_vol=fit.residual_vol,
        n_obs=fit.n_obs,
        half_life=half_life,
    )


def attribute(
    target: pd.Series,
    factors: FactorReturns,
    as_of: pd.Timestamp,
    *,
    target_id: InstrumentId,
    lookback: int = 252,
    half_life: int | None = 63,
    min_obs: int = 60,
) -> Attribution:
    """Explain the `as_of` move in `target` using betas fit on prior data only.

    Betas come from the `lookback` periods *strictly before* `as_of`. Including
    the event day would let the move being explained pull its own beta towards
    itself: a large idiosyncratic jump would be partly absorbed into the factor
    loading and the residual would understate how unusual the day was. The whole
    point of the residual is to be surprised, so it must be an out-of-sample one.
    """
    if as_of not in target.index:
        raise KeyError(f"{as_of.date()} not in target series")
    if as_of not in factors.frame.index:
        raise KeyError(f"{as_of.date()} not in factor returns")

    common = cast("pd.DatetimeIndex", target.index.intersection(factors.frame.index))
    train = training_window(common, as_of, lookback)

    train_target = target.loc[train]
    train_factors = FactorReturns(frame=factors.frame.loc[train], frequency=factors.frequency)

    exposures = estimate_exposures(
        train_target, train_factors, target_id=target_id, half_life=half_life, min_obs=min_obs
    )

    today_factors = cast("pd.Series", factors.frame.loc[as_of])
    if today_factors.isna().any():
        missing = today_factors[today_factors.isna()].index.tolist()
        raise ValueError(f"factor returns missing on {as_of.date()}: {missing}")

    contributions = exposures.betas * today_factors
    total = float(cast("float", target.loc[as_of]))
    residual = total - float(contributions.sum()) - exposures.alpha

    factor_vol = train_factors.frame.std(ddof=1)
    factor_z = (today_factors / factor_vol).replace([np.inf, -np.inf], np.nan)

    return Attribution(
        target=target_id,
        as_of=as_of,
        total_return=total,
        contributions=contributions,
        residual=residual,
        residual_z=residual / exposures.residual_vol,
        factor_z=factor_z,
        exposures=exposures,
    )
