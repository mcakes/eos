"""Normal Mean-Variance Mixture (NMVM) copula.

A d-dimensional copula whose dependence comes from a shared scalar mixing
variable — heavier joint tails than Gaussian, asymmetric via the skewness vector
`gamma`. Fitting is IFM stage 3: recover (correlation, gamma) from PIT residuals.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from eos.analytics.copulas.base import Leg

_PI_SUM_TOL = 1e-10


@dataclass(frozen=True)
class MVMixingDistribution:
    """The pinned `(w, π)` regime structure shared by every NMVMCopula.

    Discrete mixing variable W taking values `w_values` with probabilities
    `pi_values`. Exactly one entry of `w_values` must equal 1.0 (pins the
    identification — see spec §4.1).
    """

    w_values: np.ndarray
    pi_values: np.ndarray

    def __post_init__(self) -> None:
        w = np.asarray(self.w_values, dtype=float)
        pi = np.asarray(self.pi_values, dtype=float)
        object.__setattr__(self, "w_values", w)
        object.__setattr__(self, "pi_values", pi)

        if w.ndim != 1 or pi.ndim != 1:
            raise ValueError(
                f"w_values and pi_values must be 1-D; "
                f"got w.ndim={w.ndim}, pi.ndim={pi.ndim}"
            )
        if w.shape != pi.shape:
            raise ValueError(
                f"w_values and pi_values must have the same shape; "
                f"got {w.shape} vs {pi.shape}"
            )
        m = int(w.shape[0])
        if m not in (2, 3, 4):
            raise ValueError(
                f"m must be in {{2, 3, 4}}; got m={m}. "
                f"m=1 is GaussianCopula; m>4 is flagged as ill-identified."
            )
        if (w <= 0).any():
            raise ValueError(f"w_values must all be > 0; got {w.tolist()}")
        if (pi <= 0).any():
            raise ValueError(f"pi_values must all be > 0; got {pi.tolist()}")
        pi_sum = float(pi.sum())
        if abs(pi_sum - 1.0) > _PI_SUM_TOL:
            raise ValueError(
                f"pi_values must sum to 1 within {_PI_SUM_TOL}; "
                f"got sum={pi_sum}"
            )
        # Pin check runs last: only meaningful once shape, positivity, and
        # sum-to-one have been validated.
        n_pinned = int((w == 1.0).sum())
        if n_pinned != 1:
            raise ValueError(
                f"exactly one entry of w_values must equal 1.0 "
                f"(the pinned reference regime); got {n_pinned} entries == 1.0"
            )

    @property
    def m(self) -> int:
        return int(self.w_values.shape[0])

    def expected_w(self) -> float:
        return float(np.sum(self.pi_values * self.w_values))

    def variance_w(self) -> float:
        mu = self.expected_w()
        return float(np.sum(self.pi_values * (self.w_values - mu) ** 2))

    def signature(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return (
            tuple(float(x) for x in self.w_values.tolist()),
            tuple(float(x) for x in self.pi_values.tolist()),
        )


_DIAG_TOL = 1e-10
_SYMMETRY_TOL = 1e-10


@dataclass(frozen=True)
class NMVMCopula:
    """d-generic Normal Mean-Variance Mixture copula.

    See spec §4 for math; §5.2 for the public surface.
    `BivariateCopula` Protocol methods are valid only at d=2.
    """

    correlation: np.ndarray
    gamma: np.ndarray
    mixing: MVMixingDistribution
    gamma_mode: Literal["vector", "scalar"] = "vector"

    def __post_init__(self) -> None:
        rho = np.asarray(self.correlation, dtype=float)
        gamma = np.asarray(self.gamma, dtype=float)
        object.__setattr__(self, "correlation", rho)
        object.__setattr__(self, "gamma", gamma)

        if gamma.ndim != 1:
            raise ValueError(
                f"gamma must be 1-D shape (d,); got ndim={gamma.ndim}"
            )
        d = int(gamma.shape[0])
        if rho.shape != (d, d):
            raise ValueError(
                f"correlation must have shape (d, d) where d=gamma.shape[0]={d}; "
                f"got {rho.shape}"
            )
        if not np.allclose(rho, rho.T, atol=_SYMMETRY_TOL):
            raise ValueError(
                f"correlation must be symmetric; "
                f"max asymmetry={float(np.max(np.abs(rho - rho.T)))}"
            )
        diag = np.diag(rho)
        if not np.allclose(diag, 1.0, atol=_DIAG_TOL):
            raise ValueError(
                f"correlation must have unit diagonal; got diag={diag.tolist()}"
            )
        try:
            np.linalg.cholesky(rho)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                f"correlation must be positive-definite; cholesky failed: {exc}"
            ) from exc
        if self.gamma_mode == "scalar" and d > 1 and not np.allclose(gamma, gamma[0]):
            warnings.warn(
                f"gamma_mode='scalar' but gamma entries are not equal; "
                f"got {gamma.tolist()}",
                UserWarning, stacklevel=2,
            )

    @property
    def d(self) -> int:
        return int(self.gamma.shape[0])

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Log copula density at u ∈ (0,1)^d. Accepts (d,) or (n, d)."""
        from scipy.special import logsumexp

        from eos.analytics.copulas._pit import clamp_pit, nmvm_ppf

        u = np.asarray(x, dtype=float)
        is_scalar = u.ndim == 1
        if is_scalar:
            u = u[None, :]
        if u.shape[-1] != self.d:
            raise ValueError(
                f"last dim of x must equal d={self.d}; got {u.shape[-1]}"
            )
        u_clamped = clamp_pit(u)
        n_obs = u_clamped.shape[0]

        # PIT inversion per leg: u_j -> x_j.
        x_inv = np.empty_like(u_clamped)
        for j in range(self.d):
            x_inv[:, j] = nmvm_ppf(
                u_clamped[:, j], gamma_j=float(self.gamma[j]),
                mixing=self.mixing,
            )

        w = self.mixing.w_values
        pi = self.mixing.pi_values
        log_pi = np.log(pi)
        m = self.mixing.m

        # Joint log f_X(x_inv): logsumexp over m states.
        # For each state k: log φ_d(x; γ w_k, w_k Σ).
        joint_log_terms = np.empty((n_obs, m))
        L = np.linalg.cholesky(self.correlation)        # Σ = L L^T
        log_det_sigma = 2.0 * float(np.log(np.diag(L)).sum())
        L_inv = np.linalg.inv(L)
        for k in range(m):
            w_k = float(w[k])
            mu_k = self.gamma * w_k                      # shape (d,)
            # Σ_k = w_k · Σ, so log|Σ_k| = d log w_k + log|Σ|.
            log_det_k = self.d * np.log(w_k) + log_det_sigma
            # Mahalanobis^2 = (x - μ)^T Σ_k^{-1} (x - μ)
            #               = (1/w_k) · ||L^{-1} (x - μ)||^2
            diff = x_inv - mu_k                          # (n_obs, d)
            y = diff @ L_inv.T                           # (n_obs, d)
            mahal2 = (y * y).sum(axis=1) / w_k
            joint_log_terms[:, k] = (
                log_pi[k]
                - 0.5 * (self.d * np.log(2 * np.pi) + log_det_k + mahal2)
            )
        log_joint = logsumexp(joint_log_terms, axis=1)   # (n_obs,)

        # Marginal log f_{X_j}(x_j) per leg: logsumexp over states.
        log_marg_sum = np.zeros(n_obs)
        for j in range(self.d):
            xj = x_inv[:, j]
            terms_j = np.empty((n_obs, m))
            for k in range(m):
                w_k = float(w[k])
                mu_jk = float(self.gamma[j]) * w_k
                terms_j[:, k] = (
                    log_pi[k]
                    - 0.5 * np.log(2 * np.pi * w_k)
                    - 0.5 * (xj - mu_jk) ** 2 / w_k
                )
            log_marg_sum += logsumexp(terms_j, axis=1)

        log_c = log_joint - log_marg_sum
        if is_scalar:
            return log_c[0]
        return log_c

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        from eos.analytics.copulas._pit import psi_nmvm
        m = self.mixing.m
        state_idx = rng.choice(m, size=n, p=self.mixing.pi_values)
        w = self.mixing.w_values[state_idx]               # shape (n,)
        z = rng.standard_normal((n, self.d))
        A = np.linalg.cholesky(self.correlation)
        sqrt_w = np.sqrt(w)[:, None]                       # (n, 1)
        x = self.gamma[None, :] * w[:, None] + sqrt_w * (z @ A.T)
        u = np.empty_like(x)
        for j in range(self.d):
            u[:, j] = psi_nmvm(
                x[:, j], gamma_j=float(self.gamma[j]), mixing=self.mixing,
            )
        return u

    def logpdf_uv(self, u: float, v: float) -> float:
        if self.d != 2:
            raise ValueError(f"logpdf_uv requires d=2, got d={self.d}")
        return float(self.logpdf(np.array([float(u), float(v)])))

    def lower_tail_dependence(self) -> float:
        """Zero, always. See `upper_tail_dependence` for why.

        This is derivable, not estimable — do not try to measure it.
        """
        if self.d != 2:
            raise ValueError(
                f"lower_tail_dependence requires d=2, got d={self.d}"
            )
        return 0.0

    def upper_tail_dependence(self) -> float:
        """Zero, always — a discrete-mixing NMVM has no tail dependence.

        Conditional on W = w the vector is Gaussian, so X is a *finite* mixture
        of Gaussians. Its tail is dominated by the largest-w component, which is
        Gaussian, and the Gaussian copula has λ = 0. Wringing λ > 0 out of a
        mean-variance mixture needs a mixing variable with a regularly-varying
        tail — inverse-gamma, which is exactly what yields the Student-t. A
        2-4 point W cannot supply one.

        What this model *does* give you is a fat joint corner at the finite
        thresholds anyone actually trades: the high-w regime roughly doubles the
        Gaussian's joint-crash probability at q=1%. That is the correlation skew,
        and it is real — but it is a statement about `joint_exceedance(q)`, not
        about λ. Use `eos.analytics.evaluation.diagnostics_density.
        model_joint_exceedance` for it.

        (Before 2026-07, these methods ran Monte Carlo at a hardcoded q=0.01 and
        returned the result as if it were the limit — reporting λ_L ≈ 0.33 and
        ranking NMVM as the second most tail-dependent family in eos. It is the
        least. `tests/test_copulas_tail_dependence.py` now pins this.)
        """
        if self.d != 2:
            raise ValueError(
                f"upper_tail_dependence requires d=2, got d={self.d}"
            )
        return 0.0

    def _h_func_arrays(
        self, target: np.ndarray, cond: np.ndarray, *,
        target_idx: int, cond_idx: int,
    ) -> np.ndarray:
        """Conditional CDF of leg `target_idx` given leg `cond_idx`.

        Luján (2022) Prop 3.9 at k=2. With W discrete the paper's integrals
        over dF(w) collapse to m-term sums, and the result reads as exactly
        what it is — a posterior-weighted mixture of Gaussian conditionals:

            h = Σ_k P(W=w_k | X_c=ξ_c) · Φ( (x_t(k) − ρ·x_c(k)) / √(1−ρ²) )

        where the posterior weight π_k·φ(x_c(k))/√w_k is the paper's
        φ_{1:k−1}·dF(w)/√w factor. Conditioning on the observed leg re-weights
        the mixing states — a low-w (calm) state becomes unlikely once the
        conditioning leg prints a large move — and that re-weighting is what
        produces the correlation skew.

        Note we divide by √(1−ρ²), the conditional *standard deviation*. The
        paper's σ̄ is defined as the Schur complement Σ_kk − Σ_k,1:k−1 Σ⁻¹
        Σ_1:k−1,k, which is a variance; taking it literally into Φ(·/σ̄) is a
        notational slip. The Gaussian-collapse test pins the correct one.
        """
        from scipy.stats import norm

        from eos.analytics.copulas._pit import clamp_pit, nmvm_ppf

        t_arr = clamp_pit(np.asarray(target, dtype=float))
        c_arr = clamp_pit(np.asarray(cond, dtype=float))
        t_arr, c_arr = np.broadcast_arrays(t_arr, c_arr)

        # Marginal quantiles ξ — these do not depend on w.
        xi_t = nmvm_ppf(
            t_arr.ravel(), gamma_j=float(self.gamma[target_idx]),
            mixing=self.mixing,
        ).reshape(t_arr.shape)
        xi_c = nmvm_ppf(
            c_arr.ravel(), gamma_j=float(self.gamma[cond_idx]),
            mixing=self.mixing,
        ).reshape(c_arr.shape)

        w = self.mixing.w_values                    # (m,)
        pi = self.mixing.pi_values
        sqrt_w = np.sqrt(w)
        rho = float(self.correlation[target_idx, cond_idx])
        sd = np.sqrt(1.0 - rho ** 2)

        # Broadcast to (..., m): one column per mixing state.
        x_t = (xi_t[..., None] - self.gamma[target_idx] * w) / sqrt_w
        x_c = (xi_c[..., None] - self.gamma[cond_idx] * w) / sqrt_w

        # P(W = w_k | X_c = ξ_c) ∝ π_k · N(ξ_c; γ_c w_k, w_k).
        weights = pi * norm.pdf(x_c) / sqrt_w
        denom = weights.sum(axis=-1)

        conditional = norm.cdf((x_t - rho * x_c) / sd)
        numer = (weights * conditional).sum(axis=-1)
        return np.clip(numer / denom, 0.0, 1.0)

    def h_func(
        self, u: np.ndarray, v: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """Conditional CDF of the leg not named by `given`.

        Not exchangeable when γ_a ≠ γ_b — the skewness vector breaks the
        symmetry, which is the whole point of the γ parameter — so the two
        directions are genuinely different functions.
        """
        from eos.analytics.copulas._h_numeric import orient

        if self.d != 2:
            raise ValueError(f"h_func requires d=2, got d={self.d}")
        target, cond = orient(u, v, given)
        target_idx, cond_idx = (1, 0) if given == "a" else (0, 1)
        return self._h_func_arrays(
            target, cond, target_idx=target_idx, cond_idx=cond_idx,
        )

    def h_inv(
        self, p: np.ndarray, conditioning: np.ndarray, *, given: Leg,
    ) -> np.ndarray:
        """Inverted by bisection: Prop 3.9 gives h in closed form but not its
        inverse, and h is a CDF in its target argument, so it is monotone."""
        from eos.analytics.copulas._h_numeric import check_leg, h_inv_bisect

        if self.d != 2:
            raise ValueError(f"h_inv requires d=2, got d={self.d}")
        check_leg(given)
        target_idx, cond_idx = (1, 0) if given == "a" else (0, 1)

        def _h(
            target: np.ndarray, cond: np.ndarray,
        ) -> np.ndarray:
            return self._h_func_arrays(
                target, cond, target_idx=target_idx, cond_idx=cond_idx,
            )

        return h_inv_bisect(_h, p, conditioning)

    def subset(self, indices: Sequence[int]) -> NMVMCopula:
        """Project onto a sub-basket. The copula of a subvector of
        X = γW + √W·LZ is again NMVM with the *same* mixing W, the
        subvector of γ, and the principal submatrix of Σ.

        Exact, not an approximation: conditioning on W = w leaves each
        margin Gaussian with mean γ_j·w and covariance w·Σ, and dropping
        coordinates from a Gaussian just drops the matching rows/columns.
        A principal submatrix of a PD matrix is PD, so the result is
        always a valid copula — there is no repair step to apply.

        `indices` may reorder as well as drop; the returned copula's leg
        order follows `indices`. The mixing object is shared, not copied.
        """
        idx = [int(i) for i in indices]
        if not idx:
            raise ValueError("indices must select at least 1 leg")
        if len(set(idx)) != len(idx):
            raise ValueError(f"indices contain duplicates; got {idx}")
        out_of_range = [i for i in idx if not (0 <= i < self.d)]
        if out_of_range:
            raise ValueError(
                f"indices out of range for d={self.d}; got {out_of_range}"
            )
        return NMVMCopula(
            correlation=self.correlation[np.ix_(idx, idx)],
            gamma=self.gamma[idx],
            mixing=self.mixing,
            gamma_mode=self.gamma_mode,
        )

    @classmethod
    def from_bivariate(
        cls, rho: float, gamma: np.ndarray, mixing: MVMixingDistribution, *,
        gamma_mode: Literal["vector", "scalar"] = "vector",
    ) -> NMVMCopula:
        correlation = np.array([[1.0, float(rho)], [float(rho), 1.0]])
        return cls(
            correlation=correlation, gamma=np.asarray(gamma, dtype=float),
            mixing=mixing, gamma_mode=gamma_mode,
        )


def _angles_to_correlation(angles: np.ndarray, d: int) -> np.ndarray:
    """Hyperspherical → Cholesky factor L → correlation matrix Σ = L Lᵀ.

    Row i of L carries i free angles (θ_{i,0}, …, θ_{i,i-1}):
        L[i, 0] = sin(θ_{i,0})
        L[i, k] = cos(θ_{i,0})·…·cos(θ_{i,k-1})·sin(θ_{i,k})  for 1 ≤ k < i
        L[i, i] = cos(θ_{i,0})·…·cos(θ_{i,i-1})               (empty product = 1)
    Each row is a unit vector by the Pythagorean identity, so Σ = L Lᵀ has
    unit diagonal and is PD for any angles in (−π/2, π/2).
    Total free angles: 0 + 1 + … + (d-1) = d(d-1)/2.
    """
    expected = d * (d - 1) // 2
    if angles.shape != (expected,):
        raise ValueError(
            f"angles shape mismatch for d={d}: expected ({expected},), "
            f"got {angles.shape}"
        )
    L = np.zeros((d, d), dtype=float)
    L[0, 0] = 1.0
    idx = 0
    for i in range(1, d):
        row_angles = angles[idx:idx + i]
        idx += i
        cos_cum = 1.0
        for k in range(i):
            L[i, k] = cos_cum * np.sin(row_angles[k])
            cos_cum *= np.cos(row_angles[k])
        L[i, i] = cos_cum
    rho = L @ L.T
    # Force exact unit diagonal to be defensive against float rounding.
    np.fill_diagonal(rho, 1.0)
    return rho


def _correlation_to_angles(rho: np.ndarray) -> np.ndarray:
    """Inverse of `_angles_to_correlation` via Cholesky.

    Given a PD correlation matrix, compute its Cholesky factor L (lower-
    triangular, with rows being unit vectors), then unwind each row into
    its hyperspherical angles using arcsin.

    arcsin maps [-1, 1] → [-π/2, π/2], so negative angles round-trip
    correctly without any branch adjustment.
    """
    d = rho.shape[0]
    L = np.linalg.cholesky(rho)
    n_angles = d * (d - 1) // 2
    angles = np.empty(n_angles, dtype=float)
    idx = 0
    for i in range(1, d):
        cos_cum = 1.0
        for k in range(i):
            # L[i, k] = cos_cum · sin(θ_{i,k})  =>  sin(θ) = L[i,k] / cos_cum
            sin_val = L[i, k] / cos_cum if abs(cos_cum) > 1e-15 else 0.0
            sin_val = float(np.clip(sin_val, -1.0, 1.0))
            theta = float(np.arcsin(sin_val))
            angles[idx] = theta
            idx += 1
            cos_cum *= np.cos(theta)
    return angles


@dataclass(frozen=True)
class NMVMStaticFit:
    """Result of `fit_nmvm_static`: fitted copula plus diagnostics."""

    copula: NMVMCopula
    log_likelihood: float
    n_obs: int
    n_params: int          # free optimisation params (γ + angles); see spec §5.4
    converged: bool


def _pack_params(
    gamma_free: np.ndarray, angles: np.ndarray,
) -> np.ndarray:
    return np.concatenate([gamma_free, angles])


def _unpack_params(
    params: np.ndarray, d: int, gamma_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (gamma_full_d, correlation)."""
    n_gamma = d if gamma_mode == "vector" else 1
    gamma_free = params[:n_gamma]
    angles = params[n_gamma:]
    gamma = np.full(d, gamma_free[0]) if gamma_mode == "scalar" else gamma_free
    correlation = _angles_to_correlation(angles, d)
    return gamma, correlation


def _shrink_to_pd(
    sigma: np.ndarray, *, max_iter: int = 20,
) -> np.ndarray:
    rho = sigma.copy()
    lam = 0.99
    for _ in range(max_iter):
        try:
            np.linalg.cholesky(rho)
            return rho
        except np.linalg.LinAlgError:
            rho = lam * sigma + (1 - lam) * np.eye(sigma.shape[0])
            lam *= 0.95
    raise RuntimeError(
        "empirical correlation init could not be shrunk to PD; "
        "likely collinear PIT data"
    )


def fit_nmvm_static(
    pit: np.ndarray,
    mixing: MVMixingDistribution,
    *,
    gamma_mode: Literal["vector", "scalar"] = "vector",
    correlation_init: np.ndarray | None = None,
    gamma_init: np.ndarray | None = None,
    maxiter: int = 300,
) -> NMVMStaticFit:
    """IFM stage-3 fit of (γ, Σ) for an NMVM copula with mixing pinned."""
    from scipy.stats import norm

    from eos.analytics.copulas._pit import clamp_pit

    pit = np.asarray(pit, dtype=float)
    if pit.ndim != 2:
        raise ValueError(f"pit must be 2-D (n_obs, d); got ndim={pit.ndim}")
    n_obs, d = pit.shape
    n_angles = d * (d - 1) // 2
    n_gamma = d if gamma_mode == "vector" else 1
    n_params = n_gamma + n_angles
    n_min = max(50, 10 * n_params)
    if n_obs < n_min:
        raise ValueError(
            f"n_obs={n_obs} too small; need n_obs >= max(50, 10·n_params) "
            f"= max(50, 10·{n_params}) = {n_min}"
        )

    pit_clamped = clamp_pit(pit)

    # Initial values — compute from the unclamped PIT before any modification.
    if gamma_init is None:
        gamma_free0 = np.zeros(n_gamma)
    else:
        gamma_init = np.asarray(gamma_init, dtype=float)
        if gamma_mode == "scalar":
            gamma_free0 = np.array([float(gamma_init.mean())])
        else:
            gamma_free0 = gamma_init.copy()
    if correlation_init is None:
        z = norm.ppf(pit_clamped)
        sigma_init = np.corrcoef(z, rowvar=False)
        if d == 1:
            sigma_init = np.array([[1.0]])
        sigma_init = _shrink_to_pd(sigma_init)
        angles0 = _correlation_to_angles(sigma_init)
    else:
        angles0 = _correlation_to_angles(np.asarray(correlation_init, dtype=float))

    x0 = _pack_params(gamma_free0, angles0)
    bounds = (
        [(-5.0, 5.0)] * n_gamma
        + [(-np.pi / 2 + 1e-6, np.pi / 2 - 1e-6)] * n_angles
    )

    def _nll(params: np.ndarray) -> float:
        gamma, correlation = _unpack_params(params, d, gamma_mode)
        try:
            copula = NMVMCopula(
                correlation=correlation, gamma=gamma,
                mixing=mixing, gamma_mode=gamma_mode,
            )
        except ValueError:
            return 1e12
        try:
            ll = float(copula.logpdf(pit_clamped).sum())
        except (ValueError, np.linalg.LinAlgError):
            return 1e12
        if not np.isfinite(ll):
            return 1e12
        # Normalise by n_obs so that ftol acts on a scale-invariant quantity.
        # Raw LL ~ O(n_obs); per-obs LL ~ O(1). Without normalisation, the
        # L-BFGS-B relative-reduction criterion terminates prematurely because
        # |Δf/f| is tiny when f ~ n_obs × (per-obs improvement).
        return -ll / n_obs

    result = minimize(
        _nll, x0=x0, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(
            f"NMVM static fit did not converge: {result.message}"
        )
    gamma, correlation = _unpack_params(result.x, d, gamma_mode)
    copula = NMVMCopula(
        correlation=correlation, gamma=gamma,
        mixing=mixing, gamma_mode=gamma_mode,
    )
    return NMVMStaticFit(
        copula=copula,
        # result.fun is -ll/n_obs; recover total log-likelihood.
        log_likelihood=-float(result.fun) * n_obs,
        n_obs=n_obs,
        n_params=n_params,
        converged=bool(result.success),
    )
