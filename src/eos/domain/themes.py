"""The theme vocabulary, and what has changed about it.

A *theme* is a cluster of names (its human-readable identity) together with the
within-cluster PC1 it carries (its direction, which any name — member or not —
can be regressed onto). Both halves matter: the membership list is what a human
reads, the loading vector is what lets you decompose an arbitrary underlying's
return onto themes.

Once anchored, a theme's membership and loadings are *frozen*. Later windows
score that frozen vector by projection instead of refitting it. This is the
design decision the whole layer turns on:

- Refitting each window would keep the theme optimal and destroy its identity —
  cluster 3 in June is not cluster 3 in March, and a vocabulary that changes
  every week cannot be learned. Comprehension is the entire point.
- Freezing keeps the identity and makes the *drift* observable. A theme whose
  members still co-move tightly but whose PC1 has rotated away from the anchor is
  quietly becoming a different theme under a stable name — semis moving from
  "cyclical memory" to "AI compute". Refit-every-window cannot see that event at
  all; it just tracks the rotation and reports nothing.

So waning is two events, never one: *dissolution* (the block stops co-moving) and
*drift* (the block co-moves around a different axis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

DRIFT_DEGREES = 15.0
"""Default angle beyond which a theme is called drifted, applied to the *lower*
bound of the bootstrap CI. Roughly: PC1 has moved far enough that its squared
overlap with the anchor has fallen below ~0.93."""


@dataclass(frozen=True)
class AnchoredTheme:
    """A frozen theme: a fixed membership list and a fixed direction."""

    name: str
    members: tuple[str, ...]
    loadings: pd.Series
    """Indexed by `members`, normalised to unit norm."""
    anchored_at: pd.Timestamp
    anchor_n_obs: int
    anchor_eigenvalue: float
    anchor_squared_overlap: float | None
    """BBP eigenvector overlap at the anchor window's local q. `None` means the
    block never cleared its own noise bulk — a grouping, not a factor."""

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("an anchored theme needs at least one member")
        if tuple(self.loadings.index) != self.members:
            raise ValueError(
                f"loadings index must match members: "
                f"{tuple(self.loadings.index)!r} vs {self.members!r}"
            )
        if self.anchor_n_obs <= 0:
            raise ValueError("anchor_n_obs must be positive")

        norm = float(np.linalg.norm(self.loadings.to_numpy()))
        if norm == 0:
            raise ValueError("loadings cannot be the zero vector")
        if not np.isclose(norm, 1.0):
            object.__setattr__(self, "loadings", self.loadings / norm)

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def is_recoverable(self) -> bool:
        return self.anchor_squared_overlap is not None


@dataclass(frozen=True)
class ThemeHealth:
    """What an anchored theme looks like on one window."""

    name: str
    as_of: pd.Timestamp
    n_obs: int
    mean_correlation: float
    """Mean off-diagonal correlation among members. Is the block still a block?"""
    squared_overlap: float | None
    """Local BBP overlap. Is it still a *factor*, or now just a grouping?"""
    detection_threshold: float
    eigenvalue: float
    variance_share: float
    """Share of total universe variance the frozen factor explains. Does it matter?"""
    angle_degrees: float
    """Angle between the frozen loadings and this window's within-block PC1."""
    angle_ci_low: float
    angle_ci_high: float

    def __post_init__(self) -> None:
        if self.n_obs <= 0:
            raise ValueError("n_obs must be positive")

    @property
    def is_recoverable(self) -> bool:
        return self.squared_overlap is not None

    def is_drifting_beyond(self, degrees: float) -> bool:
        """Has the theme rotated by more than `degrees`, beyond bootstrap noise?

        Tested on the CI *lower* bound, not the point estimate. A large angle
        whose CI reaches the floor is a noisy estimate on a short window, not a
        theme that has moved.
        """
        return bool(self.angle_ci_low > degrees)

    @property
    def is_drifting(self) -> bool:
        return self.is_drifting_beyond(DRIFT_DEGREES)


@dataclass(frozen=True)
class EmergingCandidate:
    """A coherent block in the residual — something the vocabulary has no word for."""

    members: tuple[str, ...]
    loadings: pd.Series
    as_of: pd.Timestamp
    n_obs: int
    """*Effective* observations — the window length minus the removed regressors.
    Carried so that a candidate promoted into the vocabulary can record honestly
    what it was anchored on, rather than inheriting a placeholder."""
    eigenvalue: float
    squared_overlap: float | None
    detection_threshold: float
    mean_correlation: float
    parent_theme: str | None
    """Set when every member already belongs to one anchored theme — then this is
    not a new theme but that theme *splitting* (semis separating into AI-compute
    and analog). Same detector, different meaning."""

    def __post_init__(self) -> None:
        if tuple(self.loadings.index) != self.members:
            raise ValueError(
                f"loadings index must match members: "
                f"{tuple(self.loadings.index)!r} vs {self.members!r}"
            )
        if self.n_obs <= 0:
            raise ValueError("n_obs must be positive")

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def is_recoverable(self) -> bool:
        return self.squared_overlap is not None

    @property
    def is_fission(self) -> bool:
        return self.parent_theme is not None


@dataclass(frozen=True)
class DriftFinding:
    """One two-window change statement, with its noise level and FDR verdict."""

    channel: str
    """`theme_cohesion`, `theme_x_theme`, or `name_to_theme`."""
    subject: str
    """`semis`, `semis~energy`, `TSLA~semis`."""
    delta: float
    standard_error: float
    z: float
    p_value: float
    p_adjusted: float
    """Benjamini-Hochberg adjusted, within this finding's channel."""
    rejected: bool
    """Survived BH-FDR. This — not `p_value` — is the reportable verdict."""


@dataclass(frozen=True)
class MarketContext:
    """The single object a human (or a later narrator) reads."""

    as_of: pd.Timestamp
    health: tuple[ThemeHealth, ...]
    emerging: tuple[EmergingCandidate, ...]
    drift: tuple[DriftFinding, ...]
    vocabulary: tuple[AnchoredTheme, ...]

    def waning(self) -> tuple[ThemeHealth, ...]:
        """Themes that have *dissolved* — the block stopped co-moving."""
        return tuple(h for h in self.health if not h.is_recoverable)

    def drifting(self) -> tuple[ThemeHealth, ...]:
        """Themes that still cohere but around a different axis."""
        return tuple(h for h in self.health if h.is_drifting)

    def findings(self, channel: str) -> tuple[DriftFinding, ...]:
        return tuple(f for f in self.drift if f.channel == channel)

    def significant(self) -> tuple[DriftFinding, ...]:
        """Only what survived FDR, strongest first — the reportable set.

        A finding's `z` is NaN exactly when the standard error underneath it was
        degenerate (see `_significance._two_sided`) — there is no measurable
        effect size to rank it against, so it is excluded rather than sorted to
        either end. This should be belt-and-braces: a NaN `z` only ever comes
        with a NaN `p_value`, and `benjamini_hochberg` never rejects a NaN
        p-value, so a NaN-`z` finding should never reach here with
        `rejected=True` in the first place. But `sorted` does not merely
        misplace a NaN key — `NaN < x` and `x < NaN` are both False, so a single
        NaN anywhere in the key sequence breaks the comparisons Python's sort
        relies on and the *whole list* can silently come back unsorted. Filtering
        NaN out before sorting removes that failure mode entirely, regardless of
        whether the upstream invariant ever slips.
        """
        return tuple(
            sorted(
                (f for f in self.drift if f.rejected and not math.isnan(f.z)),
                key=lambda f: abs(f.z),
                reverse=True,
            )
        )
