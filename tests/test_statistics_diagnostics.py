import numpy as np
import pandas as pd
import pytest

from eos.analytics.evaluation.diagnostics import condition_number, largest_eigenvalue


def _diag(values: list[float]) -> pd.DataFrame:
    n = len(values)
    cols = [f"S{i}" for i in range(n)]
    return pd.DataFrame(np.diag(values), index=cols, columns=cols)


def test_largest_eigenvalue_diagonal() -> None:
    cov = _diag([0.5, 1.0, 2.5, 1.5])
    assert largest_eigenvalue(cov) == pytest.approx(2.5)


def test_condition_number_diagonal() -> None:
    cov = _diag([0.5, 1.0, 2.5])
    assert condition_number(cov) == pytest.approx(2.5 / 0.5)


def test_largest_eigenvalue_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 5))
    cov_arr = a @ a.T
    cov = pd.DataFrame(cov_arr, index=list("ABCDE"), columns=list("ABCDE"))
    assert largest_eigenvalue(cov) == pytest.approx(
        float(np.linalg.eigvalsh(cov_arr).max())
    )


def test_condition_number_matches_numpy() -> None:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 4))
    cov_arr = a @ a.T + np.eye(4)
    cov = pd.DataFrame(cov_arr, index=list("ABCD"), columns=list("ABCD"))
    assert condition_number(cov) == pytest.approx(float(np.linalg.cond(cov_arr)))
