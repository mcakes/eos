"""Bivariate Clayton copula rotated by 180°.

c_180(u, v) = c_clayton(1 - u, 1 - v). Has upper tail dependence
lambda_U = 2^(-1/theta) and zero lower TD. Useful for pairs whose
asymmetry is in the upper tail (rallies cluster more than crashes,
which is rare for equity but common for short-vol strategies).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eos.analytics.copulas._theta_recursion import THETA_MIN
from eos.analytics.copulas.clayton import (
    ClaytonCopula,
    ClaytonCopulaRecursionFit,
    _clayton_logpdf,
    fit_clayton_copula_recursion,
)


@dataclass(frozen=True)
class Clayton180Copula:
    theta: float

    def __post_init__(self) -> None:
        if self.theta < THETA_MIN:
            raise ValueError(
                f"theta must be >= {THETA_MIN}; got {self.theta}"
            )

    def logpdf_uv(self, u: float, v: float) -> float:
        return _clayton_logpdf(1.0 - u, 1.0 - v, self.theta)

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray:
        return 1.0 - ClaytonCopula(theta=self.theta).sample(n, rng)

    def lower_tail_dependence(self) -> float:
        return 0.0

    def upper_tail_dependence(self) -> float:
        return float(2.0 ** (-1.0 / self.theta))


def fit_clayton_180_copula_recursion(
    u: np.ndarray, v: np.ndarray,
) -> ClaytonCopulaRecursionFit:
    """Fit by rotating data and reusing the 0° fit machinery."""
    return fit_clayton_copula_recursion(1.0 - u, 1.0 - v)
