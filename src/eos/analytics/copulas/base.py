"""BivariateCopula Protocol — minimal surface for bivariate copula models."""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import numpy as np

# Which leg is being conditioned *on*. "a" is the first copula argument, "b"
# the second — matching (symbol_a, symbol_b) on BivariateDensityForecast.
Leg = Literal["a", "b"]


@runtime_checkable
class BivariateCopula(Protocol):
    """Bivariate copula surface.

    h-function convention. `h_func(u, v, given=...)` is the conditional CDF of
    the leg that is *not* named by `given`:

        given="a":  ∂C(u, v)/∂u = P(V ≤ v | U = u)
        given="b":  ∂C(u, v)/∂v = P(U ≤ u | V = v)

    Both directions exist because a copula need not be exchangeable — for the
    skew-t and for NMVM with γ_a ≠ γ_b the two genuinely differ, and silently
    conflating them is the classic way to get a vine subtly wrong. For the
    exchangeable families (Gaussian, Student-t, Clayton) they coincide.

    `h_inv(p, conditioning, given=...)` inverts h in its target argument:
    it returns the `target` for which `h_func` yields `p`, with the leg named
    by `given` held at `conditioning`. So for given="b",
    `h_func(h_inv(p, v, given="b"), v, given="b") == p`.

    Both take and return arrays, and broadcast. Together they give the
    Rosenblatt transform (see `rosenblatt.py`) and the conditional-inverse
    sampling that a vine needs.
    """

    def logpdf_uv(self, u: float, v: float) -> float: ...
    def sample(
        self, n: int, rng: np.random.Generator,
    ) -> np.ndarray: ...
    def lower_tail_dependence(self) -> float: ...
    def upper_tail_dependence(self) -> float: ...
    def h_func(
        self, u: np.ndarray, v: np.ndarray, *, given: Leg,
    ) -> np.ndarray: ...
    def h_inv(
        self, p: np.ndarray, conditioning: np.ndarray, *, given: Leg,
    ) -> np.ndarray: ...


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
