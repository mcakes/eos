"""plot_tail_dependence: empirical + optional model tail-dependence curves."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

_LOWER_COLOR = "#f87171"
_UPPER_COLOR = "#34d399"
_MODEL_LOWER_COLOR = "#fbbf24"
_MODEL_UPPER_COLOR = "#22d3ee"
_INDEP_COLOR = "#888888"


def plot_tail_dependence(
    ax: Axes | None,
    empirical: pd.DataFrame,
    *,
    model: pd.DataFrame | None = None,
    show_independence: bool = True,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots()
    q = empirical["q"].to_numpy()
    ax.plot(
        q, empirical["lambda_lower"].to_numpy(),
        color=_LOWER_COLOR, marker="o", label="empirical λ_L",
    )
    ax.plot(
        q, empirical["lambda_upper"].to_numpy(),
        color=_UPPER_COLOR, marker="o", label="empirical λ_U",
    )
    if model is not None:
        mq = model["q"].to_numpy()
        ax.plot(
            mq, model["lambda_lower"].to_numpy(),
            color=_MODEL_LOWER_COLOR, linestyle="--", label="model λ_L",
        )
        ax.plot(
            mq, model["lambda_upper"].to_numpy(),
            color=_MODEL_UPPER_COLOR, linestyle="--", label="model λ_U",
        )
    if show_independence:
        ax.plot(
            q, q, color=_INDEP_COLOR, linestyle=":", linewidth=0.8,
            label="independence (λ = q)",
        )
    ax.set_xlabel("quantile q")
    ax.set_ylabel("λ(q)")
    return ax
