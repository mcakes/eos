"""MultivariateDensityForecast — d-generic joint-density object that
wraps Gaussian marginals + a MultivariateCopula. Sibling of
BivariateDensityForecast; see Spec C §5.2.
"""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from eos.analytics.copulas.base import MultivariateCopula

_PIT_CLAMP_EPS = 1e-10


@dataclass(frozen=True)
class MultivariateDensityForecast:
    symbols: tuple[Hashable, ...]
    mu: np.ndarray
    sigma: np.ndarray
    copula: MultivariateCopula

    def __post_init__(self) -> None:
        mu = np.asarray(self.mu, dtype=float)
        sigma = np.asarray(self.sigma, dtype=float)
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "sigma", sigma)

        d = self.copula.d
        if len(self.symbols) != d:
            raise ValueError(
                f"len(symbols)={len(self.symbols)} must equal copula.d={d}"
            )
        if mu.shape != (d,):
            raise ValueError(
                f"mu must have shape (d,) = ({d},); got {mu.shape}"
            )
        if sigma.shape != (d,):
            raise ValueError(
                f"sigma must have shape (d,) = ({d},); got {sigma.shape}"
            )
        if not (sigma > 0).all():
            bad = [(i, float(s)) for i, s in enumerate(sigma) if s <= 0]
            raise ValueError(
                f"all sigma must be > 0; non-positive at {bad}"
            )
        for i, s in enumerate(self.symbols):
            if not s:
                raise ValueError(f"symbol at index {i} is empty")
        if len(set(self.symbols)) != len(self.symbols):
            seen: dict[Hashable, int] = {}
            for s in self.symbols:
                seen[s] = seen.get(s, 0) + 1
            dups = sorted((s for s, n in seen.items() if n > 1), key=str)
            raise ValueError(
                f"duplicate symbols not allowed; got: {dups}"
            )

    @property
    def d(self) -> int:
        return self.copula.d

    def logpdf(self, x: np.ndarray) -> np.ndarray | float:
        """Joint log-density. Accepts shape (d,) → scalar or (n, d) → (n,)."""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim not in (1, 2):
            raise ValueError(
                f"x must be 1-D (d,) or 2-D (n, d); got ndim={x_arr.ndim}"
            )
        is_scalar = x_arr.ndim == 1
        if is_scalar:
            x_arr = x_arr[None, :]
        if x_arr.shape[-1] != self.d:
            raise ValueError(
                f"last dim of x must equal d={self.d}; "
                f"got {x_arr.shape[-1]}"
            )
        if not np.isfinite(x_arr).all():
            raise ValueError("logpdf input must be finite")

        z = (x_arr - self.mu) / self.sigma            # (n, d)
        u = norm.cdf(z)
        # Clamp to keep the copula spline within its support.
        u = np.clip(u, _PIT_CLAMP_EPS, 1.0 - _PIT_CLAMP_EPS)

        log_marg = (
            norm.logpdf(z).sum(axis=1)
            - np.log(self.sigma).sum()
        )
        log_c = self.copula.logpdf(u)
        log_f = log_marg + log_c

        if is_scalar:
            return float(log_f[0])
        return log_f

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        u = self.copula.sample(n, rng)            # (n, d) in (0, 1)
        z = norm.ppf(np.clip(u, _PIT_CLAMP_EPS, 1.0 - _PIT_CLAMP_EPS))
        return self.mu + self.sigma * z

    def marginal_quantile(self, symbol: Hashable, q: float) -> float:
        if not (0.0 < q < 1.0):
            raise ValueError(f"q must be in (0, 1); got {q}")
        try:
            i = self.symbols.index(symbol)
        except ValueError as exc:
            raise ValueError(
                f"unknown symbol {symbol!r}; valid: {list(self.symbols)}"
            ) from exc
        return float(self.mu[i] + self.sigma[i] * norm.ppf(q))
