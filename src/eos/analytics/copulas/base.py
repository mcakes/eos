"""BivariateCopula Protocol — minimal surface for bivariate copula models."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class BivariateCopula(Protocol):
    def logpdf_uv(self, u: float, v: float) -> float: ...
    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray: ...
    def lower_tail_dependence(self) -> float: ...
    def upper_tail_dependence(self) -> float: ...


@runtime_checkable
class MultivariateCopula(Protocol):
    """d-generic copula Protocol surface. Satisfied by any object with
    a `d` property, a vectorised `logpdf(u)`, and a `sample(n, rng)`.

    Deliberately minimal — no tail dependence (multivariate notion
    doesn't generalise cleanly from the bivariate case) and no marginal
    CDFs (not needed by current consumers). Additive extensions are
    non-breaking; subtractive changes are not."""

    @property
    def d(self) -> int: ...

    def logpdf(self, u: np.ndarray) -> np.ndarray: ...

    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray: ...
