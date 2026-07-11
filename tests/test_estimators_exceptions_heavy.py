import pytest

from eos.analytics.estimators.exceptions import (
    DCCError,
    HEAVYError,
    HEAVYOptimizationFailed,
)


def test_heavy_error_is_base_exception() -> None:
    assert issubclass(HEAVYError, Exception)


def test_heavy_optimization_failed_is_heavy_error() -> None:
    assert issubclass(HEAVYOptimizationFailed, HEAVYError)


def test_heavy_error_is_distinct_from_dcc_error() -> None:
    """HEAVY and DCC errors live in parallel hierarchies — neither extends
    the other."""
    assert not issubclass(HEAVYError, DCCError)
    assert not issubclass(DCCError, HEAVYError)


def test_heavy_optimization_failed_can_be_caught_as_heavy_error() -> None:
    with pytest.raises(HEAVYError):
        raise HEAVYOptimizationFailed("boom")
