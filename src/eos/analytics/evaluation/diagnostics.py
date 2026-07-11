"""Single-matrix diagnostics for predicted covariance."""
from __future__ import annotations

import numpy as np
import pandas as pd


def largest_eigenvalue(cov: pd.DataFrame) -> float:
    return float(np.linalg.eigvalsh(cov.to_numpy()).max())


def condition_number(cov: pd.DataFrame) -> float:
    return float(np.linalg.cond(cov.to_numpy()))
