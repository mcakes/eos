"""Robust PCA: separate the systematic from the idiosyncratic, jointly.

Principal Component Pursuit (Candes, Li, Ma & Wright, 2011) decomposes a matrix
into a low-rank part and a sparse part:

    minimise  ||L||_* + lambda ||S||_1     subject to  L + S = X

where ||.||_* is the nuclear norm (a convex surrogate for rank) and ||.||_1 is
the entrywise L1 norm (a convex surrogate for sparsity). Remarkably, under mild
incoherence conditions this convex program recovers L and S *exactly*.

This is the eos thesis written as an optimisation problem. `L` is the part of the
panel explained by common factors; `S` is the isolated, name-specific event —
an earnings miss, a guidance cut, an FDA decision. The residual we compute in
`attribution` is one entry of `S`, obtained by regression. Here it falls out of
the decomposition.

The reason to prefer this over PCA-then-look-at-residuals is subtle and important.
Ordinary PCA fits its eigenvectors by minimising squared error, so a handful of
extreme days *dominate* the factor estimate. The factors bend towards the crisis,
and the crisis then looks unremarkable in the residual. PCP down-weights those
same days while estimating the factor space, so the events stay events.

What it does not do: it is a batch method with no notion of time ordering, so it
cannot see vol clustering or lead-lag, and it assumes shocks are sparse rather
than persistent. A regime change is not sparse and will end up in `L`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eos.analytics.factor_models.statistical import PCAFactorModel, fit_pca
from eos.domain.panels import ReturnPanel


@dataclass(frozen=True)
class RobustPCAResult:
    low_rank: pd.DataFrame
    """The systematic component. Its rank is the number of factors."""
    sparse: pd.DataFrame
    """The idiosyncratic events. Mostly exact zeros; the nonzeros are the days
    worth reading."""
    noise: pd.DataFrame
    """The dense residual. Zero for exact PCP; for stable PCP this is where
    ordinary idiosyncratic return variance lives."""
    rank: int
    n_iterations: int
    converged: bool

    @property
    def sparsity(self) -> float:
        """Fraction of entries that are exactly zero in the sparse component.

        On real returns, exact PCP drives this *down*, not up: with no dense term
        in the model, ordinary idiosyncratic noise has nowhere to go but `S`.
        A sparsity below ~0.9 means the decomposition is not doing what its name
        claims, and you want `stable_principal_component_pursuit`.
        """
        return float(np.mean(self.sparse.to_numpy() == 0.0))

    @property
    def noise_scale(self) -> float:
        """Robust (MAD) scale of the dense residual.

        The yardstick for the sparse component: an event of magnitude `m` is
        `m / noise_scale` idiosyncratic sigmas. Uses the median absolute deviation
        rather than the standard deviation, because the whole point of `E` is that
        it should contain no outliers — and checking that with a statistic
        outliers destroy would be circular.
        """
        residual = np.abs(self.noise.to_numpy())
        return float(1.4826 * np.median(residual))

    def events(self, *, top: int = 20) -> pd.DataFrame:
        """The largest idiosyncratic moves, ranked. The output of the whole exercise."""
        values = self.sparse.to_numpy()
        rows, columns = np.nonzero(values)
        magnitudes = values[rows, columns]

        order = np.argsort(-np.abs(magnitudes))[:top]
        index = pd.MultiIndex.from_arrays(
            [self.sparse.index[rows[order]], self.sparse.columns[columns[order]]],
            names=["as_of", "instrument"],
        )
        return pd.DataFrame({"magnitude": magnitudes[order]}, index=index)


def soft_threshold(values: np.ndarray, threshold: float) -> np.ndarray:
    """Proximal operator of the L1 norm: shrink towards zero, clip at it."""
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def _singular_value_threshold(matrix: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
    """Proximal operator of the nuclear norm: soft-threshold the singular values."""
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    shrunk = soft_threshold(singular, threshold)
    rank = int((shrunk > 0).sum())
    return (u[:, :rank] * shrunk[:rank]) @ vt[:rank], rank


def principal_component_pursuit(
    observations: pd.DataFrame,
    *,
    sparsity_weight: float | None = None,
    tol: float = 1e-7,
    max_iter: int = 1000,
    rho: float = 1.5,
) -> RobustPCAResult:
    """Solve the PCP program by inexact augmented Lagrangian (Lin, Chen & Ma).

    `sparsity_weight` defaults to 1/sqrt(max(T, N)), the value for which the
    exact-recovery theorem is stated. Raising it forces more of the panel into
    the low-rank part; lowering it lets more escape into the sparse part. It is
    the one dial, and it trades rank against event count.
    """
    if observations.isna().to_numpy().any():
        raise ValueError("PCP requires a complete matrix; drop or impute missing values first")

    x = observations.to_numpy(dtype=float)
    n_obs, n_assets = x.shape
    weight = sparsity_weight or 1.0 / np.sqrt(max(n_obs, n_assets))

    spectral_norm = float(np.linalg.norm(x, 2))
    scale = max(spectral_norm, float(np.abs(x).max()) / weight)
    dual = x / scale if scale > 0 else np.zeros_like(x)

    mu = 1.25 / spectral_norm if spectral_norm > 0 else 1.0
    mu_bar = mu * 1e7
    frobenius = float(np.linalg.norm(x, "fro"))

    low_rank = np.zeros_like(x)
    sparse = np.zeros_like(x)
    rank = 0
    converged = False
    iteration = 0

    while iteration < max_iter:
        iteration += 1
        low_rank, rank = _singular_value_threshold(x - sparse + dual / mu, 1.0 / mu)
        sparse = soft_threshold(x - low_rank + dual / mu, weight / mu)

        residual = x - low_rank - sparse
        dual = dual + mu * residual
        mu = min(mu * rho, mu_bar)

        if frobenius == 0 or np.linalg.norm(residual, "fro") / frobenius < tol:
            converged = True
            break

    return RobustPCAResult(
        low_rank=pd.DataFrame(low_rank, index=observations.index, columns=observations.columns),
        sparse=pd.DataFrame(sparse, index=observations.index, columns=observations.columns),
        noise=pd.DataFrame(0.0, index=observations.index, columns=observations.columns),
        rank=rank,
        n_iterations=iteration,
        converged=converged,
    )


def stable_principal_component_pursuit(
    observations: pd.DataFrame,
    *,
    noise_weight: float,
    event_threshold: float,
    tol: float = 1e-6,
    max_iter: int = 500,
) -> RobustPCAResult:
    """PCP with a dense noise term: X = L + S + E.

        minimise  ||L||_* + tau/theta ||S||_1 + (1 / 2*theta) ||X - L - S||_F^2

    Exact PCP insists that L + S reproduce X exactly. Financial returns do not
    oblige: after the common factors and the news events, what remains is dense,
    unstructured, per-name noise present on every single day. With no term to
    absorb it, exact PCP shoves it into `S` — which stops being sparse — and
    inflates the rank of `L` chasing structure that is not there. On a 48-name,
    1000-day standardised panel it returns rank 30 and a sparse component that is
    only 13% zeros. Adding `E` fixes it (Zhou, Li, Wright, Candes & Ma, 2010).

    Parametrised by two quantities with direct meaning:

    * `noise_weight` (theta) is the singular-value threshold. It sets the rank of
      `L`, monotonically: larger theta, fewer factors. See `suggested_noise_weight`
      for the value that annihilates exactly the pure-noise directions.
    * `event_threshold` (tau) is the soft threshold applied to `S` directly. A
      move must exceed it to be called an event.

    The literature writes the L1 penalty as `lambda ||S||_1` and then applies a
    threshold of `lambda * theta`, which entangles the two: change the rank and
    you silently redefine what counts as an event. Worse, the canonical
    `lambda = 1/sqrt(max(T, N))` is derived for the *noiseless* program, and against
    dense noise of scale sigma it puts the threshold below sigma, so a third of the
    noise is classified as events. Applying tau directly severs that link — the
    event criterion is invariant to theta.

    The reverse coupling survives, weakly: a very large tau leaves event mass in
    the panel that `L` must then absorb, which can inflate the rank. Keep tau near
    3x the dense noise scale (`RobustPCAResult.noise_scale` reports it) and this
    does not arise.

    On standardised returns tau is in units of conditional volatility, so 3.0
    means "a move of three sigma or more is an event". Block coordinate descent:
    each subproblem is a proximal operator in closed form.
    """
    if observations.isna().to_numpy().any():
        raise ValueError("PCP requires a complete matrix; drop or impute missing values first")
    if noise_weight <= 0:
        raise ValueError("noise_weight must be positive")
    if event_threshold <= 0:
        raise ValueError("event_threshold must be positive")

    x = observations.to_numpy(dtype=float)
    frobenius = max(float(np.linalg.norm(x, "fro")), 1e-12)

    low_rank = np.zeros_like(x)
    sparse = np.zeros_like(x)
    rank = 0
    converged = False
    iteration = 0

    while iteration < max_iter:
        iteration += 1
        updated_low, rank = _singular_value_threshold(x - sparse, noise_weight)
        updated_sparse = soft_threshold(x - updated_low, event_threshold)

        movement = np.linalg.norm(updated_low - low_rank, "fro") + np.linalg.norm(
            updated_sparse - sparse, "fro"
        )
        low_rank, sparse = updated_low, updated_sparse

        if movement / frobenius < tol:
            converged = True
            break

    index, columns = observations.index, observations.columns
    return RobustPCAResult(
        low_rank=pd.DataFrame(low_rank, index=index, columns=columns),
        sparse=pd.DataFrame(sparse, index=index, columns=columns),
        noise=pd.DataFrame(x - low_rank - sparse, index=index, columns=columns),
        rank=rank,
        n_iterations=iteration,
        converged=converged,
    )


def suggested_noise_weight(
    n_obs: int, n_assets: int, noise_scale: float, *, margin: float = 1.1
) -> float:
    """The theta that annihilates pure-noise directions and keeps everything else.

    A T x N matrix of i.i.d. noise with scale sigma has a largest singular value
    that concentrates at `sigma * (sqrt(T) + sqrt(N))` — the Bai-Yin limit, the
    same square-root law behind the Marchenko-Pastur edge in `selection`. Set the
    singular-value threshold just above it and every direction that is pure noise
    is shrunk to exactly zero, while any direction carrying signal survives.

    So the rank of `L` is not a free parameter to be tuned; it is determined by
    how many singular values of the panel escape the noise matrix's own spectral
    norm. `margin` is the only judgement call: 1.1 sits above the Tracy-Widom
    fluctuation at the edge without cutting into weak factors.

    Useful as a sanity check on the rank that `fit_robust_pca` bisects its way to.
    """
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    return float(margin * noise_scale * (np.sqrt(n_obs) + np.sqrt(n_assets)))


def _noise_weight_for_rank(
    observations: pd.DataFrame,
    target_rank: int,
    *,
    event_threshold: float,
    max_bisections: int = 24,
) -> float:
    """Bisect theta to hit `target_rank`. Rank falls monotonically as theta rises.

    Geometric bisection, because theta spans orders of magnitude. Above the top
    singular value, thresholding annihilates everything and the rank is zero;
    that bounds the search from the right.
    """
    upper = float(np.linalg.norm(observations.to_numpy(dtype=float), 2))
    lower = upper * 1e-6

    for _ in range(max_bisections):
        middle = float(np.sqrt(lower * upper))
        result = stable_principal_component_pursuit(
            observations, noise_weight=middle, event_threshold=event_threshold, max_iter=80
        )
        if result.rank > target_rank:
            lower = middle
        elif result.rank < target_rank:
            upper = middle
        else:
            return middle

    return float(np.sqrt(lower * upper))


@dataclass(frozen=True)
class RobustFactorModel:
    pca: PCAFactorModel
    events: ReturnPanel
    """The sparse component, as a panel. Nonzero entries are idiosyncratic shocks."""
    decomposition: RobustPCAResult
    noise_weight: float


def fit_robust_pca(
    returns: ReturnPanel, n_factors: int = 5, *, event_threshold: float = 3.0
) -> RobustFactorModel:
    """Strip the events with stable PCP, then run PCA on the systematic part.

    `theta` is solved for, not guessed: bisected until the low-rank component has
    exactly `n_factors` singular values. So the caller asks for the number of
    factors they want and the noise tolerance follows, rather than the reverse.

    Feed this standardised returns (see `estimators.volatility.devolatise`). Two
    reasons. `event_threshold` is then in units of conditional volatility, so its
    default of 3.0 means what it sounds like. And on raw returns a single
    threshold means something different for a stock at 15% vol than for one at
    80%, so the events all come from the volatile names. Not enforced — on a
    homogeneous universe raw returns are defensible — but it should be a
    decision, not an accident.
    """
    complete = returns.frame.dropna(axis=0, how="any")
    if n_factors < 1 or n_factors >= min(complete.shape):
        raise ValueError(f"n_factors must be in [1, {min(complete.shape)}), got {n_factors}")

    theta = _noise_weight_for_rank(complete, n_factors, event_threshold=event_threshold)
    decomposition = stable_principal_component_pursuit(
        complete, noise_weight=theta, event_threshold=event_threshold
    )

    if decomposition.rank < n_factors:
        raise ValueError(
            f"could not reach rank {n_factors}; the bisection settled at rank "
            f"{decomposition.rank}. The panel may not support that many factors."
        )

    systematic = ReturnPanel(
        frame=decomposition.low_rank, frequency=returns.frequency, kind=returns.kind
    )
    return RobustFactorModel(
        pca=fit_pca(systematic, n_factors=n_factors),
        events=ReturnPanel(
            frame=decomposition.sparse, frequency=returns.frequency, kind=returns.kind
        ),
        decomposition=decomposition,
        noise_weight=theta,
    )
