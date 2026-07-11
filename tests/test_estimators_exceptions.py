import pytest

from eos.analytics.estimators.exceptions import (
    DCCError,
    DCCOptimizationFailed,
    MarginalGARCHFitFailed,
)


def test_dcc_error_is_base_exception() -> None:
    assert issubclass(DCCError, Exception)


def test_marginal_failure_is_dcc_error() -> None:
    assert issubclass(MarginalGARCHFitFailed, DCCError)


def test_optimizer_failure_is_dcc_error() -> None:
    assert issubclass(DCCOptimizationFailed, DCCError)


def test_marginal_failure_carries_symbol() -> None:
    err = MarginalGARCHFitFailed(symbol="AAPL", message="convergence failed")
    assert err.symbol == "AAPL"
    assert "AAPL" in str(err)
    assert "convergence failed" in str(err)


def test_marginal_failure_can_be_caught_as_dcc_error() -> None:
    with pytest.raises(DCCError):
        raise MarginalGARCHFitFailed(symbol="X", message="m")
