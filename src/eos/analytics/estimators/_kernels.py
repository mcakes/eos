"""Kernel weight functions for realized kernel covariance estimators."""
from __future__ import annotations

from collections.abc import Callable


def parzen_weight(x: float) -> float:
    """Parzen kernel k(x) for x >= 0. Zero outside [0, 1].

    BNHLS 2008's recommended kernel: PSD-by-construction (non-negative
    weights), smooth at endpoints, flat-top behavior so finite-sample
    bias is small.
    """
    if x <= 0.5:
        return 1.0 - 6.0 * x**2 + 6.0 * x**3
    if x <= 1.0:
        return 2.0 * (1.0 - x) ** 3
    return 0.0


KERNEL_REGISTRY: dict[str, Callable[[float], float]] = {
    "parzen": parzen_weight,
}
