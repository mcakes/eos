"""Weighted least squares, kept small and explicit.

statsmodels would do this, but a 30-line solver we own is easier to reason about
at the boundaries that actually bite: rank deficiency from collinear factors, and
weighted R^2 conventions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RankDeficient(ValueError):
    """The factor matrix is (near-)collinear — betas would be arbitrary.

    In practice this means two factors carry the same information. Orthogonalise
    them, or drop one; do not silently pseudo-invert, because the resulting betas
    look meaningful and are not.
    """


@dataclass(frozen=True)
class OLSResult:
    beta: np.ndarray
    beta_se: np.ndarray
    """Standard errors of `beta`, excluding the intercept.

    Under the exponential decay weights this library uses, the errors are
    homoskedastic and the *weights are not precisions* — so the variance is the
    sandwich `sigma^2 (D'WD)^-1 (D'W^2 D) (D'WD)^-1`, not the textbook WLS
    `sigma^2 (D'WD)^-1`. The latter would understate these, and understating
    them is how a change-detection system starts inventing findings.
    """
    alpha: float
    residuals: np.ndarray
    r_squared: float
    residual_vol: float
    n_obs: int


def weighted_ols(
    y: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    condition_limit: float = 1e8,
) -> OLSResult:
    """Regress `y` (n,) on `x` (n, k) with an intercept, under `weights` (n,)."""
    if y.ndim != 1 or x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"shape mismatch: y{y.shape}, x{x.shape}")
    n, k = x.shape
    if n <= k + 1:
        raise ValueError(f"need more than {k + 1} observations for {k} factors, got {n}")

    w = np.full(n, 1.0 / n) if weights is None else weights / weights.sum()

    design = np.column_stack([np.ones(n), x])
    cond = np.linalg.cond(design * np.sqrt(w)[:, None])
    if not np.isfinite(cond) or cond > condition_limit:
        raise RankDeficient(
            f"design matrix condition number {cond:.3g} exceeds {condition_limit:g}"
        )

    root_w = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(design * root_w, y * root_w[:, 0], rcond=None)

    fitted = design @ coef
    residuals = y - fitted

    y_mean = float(w @ y)
    ss_res = float(w @ residuals**2)
    ss_tot = float(w @ (y - y_mean) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Sandwich ingredients. See the note on OLSResult.beta_se for why the
    # textbook WLS form is wrong for decay weights.
    weighted_gram = design.T @ (w[:, None] * design)
    gram_inv = np.linalg.inv(weighted_gram)
    meat = design.T @ (w[:, None] ** 2 * design)

    # Weighted residual variance, corrected for the k+1 estimated parameters.
    #
    # `n / (n - k - 1)` is only the right correction under uniform weights.
    # With normalised weights w (summing to 1) and W = diag(w), the hat matrix
    # is H = D (D'WD)^-1 D'W. WH is symmetric and H is idempotent, so
    # E[e'We] = sigma^2 * trace((I-H)'W(I-H)) = sigma^2 * (trace(W) - trace(WH))
    #         = sigma^2 * (1 - trace(gram_inv @ meat))
    # (using trace(W) = sum(w) = 1 and trace(WH) = trace(gram_inv @ meat), the
    # latter via the cyclic property of trace on D'W^2D (D'WD)^-1). So the
    # unbiased estimate is ss_res / (1 - trace(gram_inv @ meat)), reusing the
    # gram_inv and meat already computed for the sandwich below — no need to
    # recompute them. Under exponential decay this shrinks the effective
    # degrees of freedom well below k+1's worth of the *nominal* n, so this
    # dof correction ends up materially larger than the naive n/(n-k-1) one;
    # skipping it understates residual_vol, and thus every beta_se and every
    # attribution residual_z built on it.
    #
    # This reduces exactly to the textbook n/(n-k-1) form when weights are
    # flat: with w_i = 1/n, gram_inv = n (D'D)^-1 and meat = (D'D)/n^2, so
    # trace(gram_inv @ meat) = (k+1)/n, giving 1 - (k+1)/n = (n-k-1)/n, and
    # since ss_res is the weighted mean RSS/n, sigma^2 = RSS/(n-k-1) exactly.
    dof_factor = 1.0 - float(np.trace(gram_inv @ meat))
    residual_vol = float(np.sqrt(ss_res / dof_factor))

    covariance = residual_vol**2 * (gram_inv @ meat @ gram_inv)
    beta_se = np.sqrt(np.maximum(np.diag(covariance)[1:], 0.0))

    return OLSResult(
        beta=coef[1:],
        beta_se=beta_se,
        alpha=float(coef[0]),
        residuals=residuals,
        r_squared=r_squared,
        residual_vol=residual_vol,
        n_obs=n,
    )
