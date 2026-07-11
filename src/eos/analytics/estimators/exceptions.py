"""Exceptions raised by the DCC- and HEAVY-family estimators and forecasters."""

from __future__ import annotations


class DCCError(Exception):
    """Base class for DCC estimator errors."""


class MarginalGARCHFitFailed(DCCError):
    """A per-instrument GARCH(1,1) fit failed to converge."""

    def __init__(self, *, symbol: str, message: str) -> None:
        self.symbol = symbol
        self.message = message
        super().__init__(f"GARCH fit for {symbol!r} failed: {message}")


class DCCOptimizationFailed(DCCError):
    """Step-2 cDCC parameter optimisation failed."""


class HEAVYError(Exception):
    """Base class for HEAVY-RR estimator/forecaster errors."""


class HEAVYOptimizationFailed(HEAVYError):
    """Step-1 or step-2 HEAVY-RR parameter optimisation failed."""
