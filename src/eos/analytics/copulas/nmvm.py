"""Normal Mean-Variance Mixture (NMVM) copula.

A d-dimensional copula whose dependence comes from a shared scalar mixing
variable — heavier joint tails than Gaussian, asymmetric via the skewness vector
`gamma`. Fitting is IFM stage 3: recover (correlation, gamma) from PIT residuals.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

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
        if self.d != 2:
            raise ValueError(
                f"lower_tail_dependence requires d=2, got d={self.d}"
            )
        return self._mc_tail_dependence(lower=True)

    def upper_tail_dependence(self) -> float:
        if self.d != 2:
            raise ValueError(
                f"upper_tail_dependence requires d=2, got d={self.d}"
            )
        return self._mc_tail_dependence(lower=False)

    def _mc_tail_dependence(self, *, lower: bool, q: float = 0.01) -> float:
        rng = np.random.default_rng(0)
        u = self.sample(500_000, rng)
        if lower:
            cond = u[:, 0] < q
            both = cond & (u[:, 1] < q)
        else:
            cond = u[:, 0] > 1.0 - q
            both = cond & (u[:, 1] > 1.0 - q)
        denom = int(cond.sum())
        if denom == 0:
            return 0.0
        return float(both.sum()) / float(denom)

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
