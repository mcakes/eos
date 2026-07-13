"""BivariateDensityForecast — frozen joint density object emitted by
DensityPathForecaster implementations and consumed by density scorers and
Monte Carlo pricing code."""
from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from eos.analytics.copulas.base import BivariateCopula


@dataclass(frozen=True)
class BivariateDensityForecast:
    symbol_a: Hashable
    symbol_b: Hashable
    mu_a: float
    mu_b: float
    sigma_a: float
    sigma_b: float
    copula: BivariateCopula

    def __post_init__(self) -> None:
        if self.sigma_a <= 0 or self.sigma_b <= 0:
            raise ValueError(
                f"sigma_a and sigma_b must be positive; got "
                f"{self.sigma_a}, {self.sigma_b}"
            )

    def logpdf(self, x: float, y: float) -> float:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(
                f"logpdf arguments must be finite; got x={x}, y={y}"
            )
        za = (x - self.mu_a) / self.sigma_a
        zb = (y - self.mu_b) / self.sigma_b
        u = float(norm.cdf(za))
        v = float(norm.cdf(zb))
        log_marg = (
            float(norm.logpdf(za)) - math.log(self.sigma_a)
            + float(norm.logpdf(zb)) - math.log(self.sigma_b)
        )
        return log_marg + self.copula.logpdf_uv(u, v)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if n <= 0:
            raise ValueError(f"n must be positive; got {n}")
        uv = self.copula.sample(n, rng)
        za = norm.ppf(uv[:, 0])
        zb = norm.ppf(uv[:, 1])
        out = np.empty((n, 2), dtype=float)
        out[:, 0] = self.mu_a + self.sigma_a * za
        out[:, 1] = self.mu_b + self.sigma_b * zb
        return out

    def marginal_quantile(self, leg: Literal["a", "b"], q: float) -> float:
        if leg == "a":
            return float(self.mu_a + self.sigma_a * norm.ppf(q))
        if leg == "b":
            return float(self.mu_b + self.sigma_b * norm.ppf(q))
        raise ValueError(f"leg must be 'a' or 'b'; got {leg!r}")

    def implied_covariance(
        self, *, rng: np.random.Generator | None = None,
        n_samples: int = 10_000,
    ) -> np.ndarray:
        """Monte Carlo covariance of the forecast. For Gaussian copula this
        equals the analytic cov; for t-copula the linear correlation depends
        on (rho, df) so sampling is the simplest correct choice."""
        if rng is None:
            rng = np.random.default_rng(0)
        samples = self.sample(n_samples, rng)
        return np.cov(samples, rowvar=False)
