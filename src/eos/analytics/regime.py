"""NMVM regime calibration: infer an MVMixingDistribution from historical OHLC.

Fits the shared scalar mixing variable of the NMVM copula from a daily out-of-
sample statistic (Mahalanobis norm of standardised returns under an EWMA
correlation), so calm and stressed regimes fall out as mixture components. Keyed
by string symbol — a basket-level statistic where the labels are incidental.

Four composable pipeline stages:
  rogers_satchell_vol   — per-name daily variance (RS, EWMA-smoothed)
  standardise_returns   — close-to-close log returns / sqrt(vol)
  regime_statistic      — Ĉ_t^{-1/2} whitening → ŵ_t = ‖z_t‖²/N
  fit_regime_mixture    — 1-D Gaussian mixture → MVMixingDistribution

calibrate_regime(ohlc, **knobs) is the end-to-end wrapper.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from eos.analytics.copulas.nmvm import MVMixingDistribution

log = logging.getLogger(__name__)


_OHLC_COLS = ("open", "high", "low", "close")
_RS_VAR_FLOOR = 1e-12  # avoid divide-by-zero in Stage 2


def rogers_satchell_vol(
    ohlc: dict[str, pd.DataFrame], *, half_life: int = 5,
) -> pd.DataFrame:
    """Per-symbol daily Rogers-Satchell variance, EWMA-smoothed.

    σ²_RS,t = log(H/C)·log(H/O) + log(L/C)·log(L/O)

    The raw per-day series is smoothed with a forward-only EWMA
    (adjust=False) at the requested half-life. Returns wide variance
    frame (date × symbol).
    """
    if not ohlc:
        raise ValueError("ohlc dict must contain at least 1 symbol")
    if half_life <= 0:
        raise ValueError(f"half_life must be > 0; got {half_life}")

    cols = {}
    for sym, df in ohlc.items():
        missing = [c for c in _OHLC_COLS if c not in df.columns]
        if missing:
            raise ValueError(
                f"symbol {sym!r}: missing OHLC columns {missing}"
            )
        # Reject non-positive prices (logs would be undefined or negative).
        for col in _OHLC_COLS:
            bad = df.index[(df[col] <= 0).fillna(False)]
            if len(bad) > 0:
                raise ValueError(
                    f"symbol {sym!r}: column {col!r} must be positive; "
                    f"non-positive on {len(bad)} day(s), first={bad[0]}"
                )
        if df[list(_OHLC_COLS)].isna().all().any():
            log.warning("regime_calibration.rs_all_nan", extra={"symbol": sym})

        h_over_c = np.log(df["high"] / df["close"])
        h_over_o = np.log(df["high"] / df["open"])
        l_over_c = np.log(df["low"] / df["close"])
        l_over_o = np.log(df["low"] / df["open"])
        raw = h_over_c * h_over_o + l_over_c * l_over_o
        smoothed = raw.ewm(halflife=half_life, adjust=False).mean()
        # Re-apply NaN mask: pandas ewm skips NaN by default, but a missing
        # price on day t should propagate as NaN through the smoother output
        # so callers don't silently work with stale values.
        smoothed = smoothed.where(raw.notna(), np.nan)
        cols[sym] = smoothed
    return pd.DataFrame(cols)


def standardise_returns(
    ohlc: dict[str, pd.DataFrame], vol: pd.DataFrame,
) -> pd.DataFrame:
    """Standardise close-to-close log returns by sqrt(vol) per name.

    r̃_it = log(C_it / C_i,t-1) / sqrt(σ̂²_it)

    Drops days where any symbol has NaN (full-cross-section requirement
    for Stage 3). Returns wide standardised-returns frame (date × symbol).
    """
    ohlc_syms = set(ohlc.keys())
    vol_syms = set(vol.columns)
    if ohlc_syms != vol_syms:
        diff = (ohlc_syms ^ vol_syms)
        raise ValueError(
            f"symbol mismatch between ohlc and vol; symmetric difference: "
            f"{sorted(diff)}"
        )

    cols = {}
    for sym in vol.columns:
        close = ohlc[sym]["close"]
        log_ret = np.log(close / close.shift(1))
        sigma = np.sqrt(vol[sym].clip(lower=_RS_VAR_FLOOR))
        cols[sym] = log_ret / sigma
    out = pd.DataFrame(cols)
    out = out.dropna(how="any")
    if len(out) == 0:
        raise ValueError(
            "no fully-populated rows survived; check OHLC alignment "
            "and vol coverage"
        )
    return out


_PSD_FLOOR_EPS = 1e-8


def regime_statistic(
    standardised_returns: pd.DataFrame,
    *,
    ewma_corr_half_life: int = 252,
) -> pd.Series:
    """Daily regime statistic ŵ_t = ‖Ĉ_t^{-1/2} · r̃_t‖² / N.

    Ĉ_t is the EWMA correlation through day t-1 (strictly out-of-sample
    for day t). Eigen-decomposed with a PSD floor (Λ + ε·I, ε=1e-8) to
    handle near-singular cross-sections during regime breaks. Per the
    NMVM null, E[ŵ_t | W_t=w] = w with sampling variance 2w²/N.
    """
    if ewma_corr_half_life <= 0:
        raise ValueError(
            f"ewma_corr_half_life must be > 0; got {ewma_corr_half_life}"
        )
    arr = standardised_returns.to_numpy(dtype=float)
    n_days, N = arr.shape
    if N < 2:
        raise ValueError(
            f"regime statistic requires N >= 2 symbols; got N={N}"
        )
    if n_days < ewma_corr_half_life:
        raise ValueError(
            f"insufficient history: need n_days >= ewma_corr_half_life "
            f"= {ewma_corr_half_life}; got n_days={n_days}"
        )

    decay = float(np.exp(-np.log(2) / ewma_corr_half_life))
    seed_end = ewma_corr_half_life
    # Seed Ĉ via the unconditional sample correlation over the burn-in.
    C = np.corrcoef(arr[:seed_end].T)
    out = np.full(n_days, np.nan)

    for t in range(seed_end, n_days):
        # Ĉ_t (built from data through t-1) → whiten the time-t observation.
        evals, evecs = np.linalg.eigh(C + _PSD_FLOOR_EPS * np.eye(N))
        try:
            inv_sqrt_diag = 1.0 / np.sqrt(evals)
        except FloatingPointError as exc:
            raise RuntimeError(
                f"eigendecomp failed at {standardised_returns.index[t]}: "
                f"{exc}"
            ) from exc
        inv_sqrt = (evecs * inv_sqrt_diag) @ evecs.T
        z = inv_sqrt @ arr[t]
        out[t] = float((z * z).sum()) / N

        # Now update Ĉ to include today's observation, for use at t+1.
        x = arr[t]
        cov_next = decay * C + (1 - decay) * np.outer(x, x)
        d = np.sqrt(np.diag(cov_next))
        # Renormalise to correlation; guard near-zero diagonals.
        d = np.where(d < _PSD_FLOOR_EPS, _PSD_FLOOR_EPS, d)
        C = cov_next / np.outer(d, d)

    series = pd.Series(out, index=standardised_returns.index)
    return series.dropna()


_POSTERIOR_ROW_SUM_TOL = 1e-6


@dataclass(frozen=True)
class RegimeCalibration:
    """Output artifact of calibrate_regime. Carries the fitted regime
    structure plus everything a notebook needs to validate it without
    re-running the pipeline."""

    mixing: MVMixingDistribution
    w_hat: pd.Series
    posterior_probs: pd.DataFrame
    log_likelihood: float
    bic: float
    converged: bool
    n_iter: int
    symbols: tuple[str, ...]
    date_range: tuple[pd.Timestamp, pd.Timestamp]
    m: int
    rs_half_life: int
    ewma_corr_half_life: int

    def __post_init__(self) -> None:
        if not isinstance(self.w_hat.index, pd.DatetimeIndex):
            raise ValueError(
                f"w_hat.index must be a DatetimeIndex; "
                f"got {type(self.w_hat.index).__name__}"
            )
        if not self.w_hat.index.is_monotonic_increasing:
            for i in range(1, len(self.w_hat.index)):
                if self.w_hat.index[i] <= self.w_hat.index[i - 1]:
                    raise ValueError(
                        f"w_hat.index not monotonically increasing; "
                        f"first violation at position {i}: "
                        f"{self.w_hat.index[i - 1]} >= {self.w_hat.index[i]}"
                    )
        if self.posterior_probs.shape[1] != self.mixing.m:
            raise ValueError(
                f"posterior_probs has {self.posterior_probs.shape[1]} "
                f"columns; expected mixing.m = {self.mixing.m}"
            )
        if self.posterior_probs.shape[0] != len(self.w_hat):
            raise ValueError(
                f"posterior_probs has {self.posterior_probs.shape[0]} rows; "
                f"expected len(w_hat) = {len(self.w_hat)}"
            )
        row_sums = self.posterior_probs.sum(axis=1)
        max_dev = float((row_sums - 1.0).abs().max())
        if max_dev > _POSTERIOR_ROW_SUM_TOL:
            offender = row_sums.sub(1.0).abs().idxmax()
            raise ValueError(
                f"posterior_probs rows must sum to 1 within "
                f"{_POSTERIOR_ROW_SUM_TOL}; max deviation {max_dev} at "
                f"{offender}"
            )
        if self.m not in (2, 3, 4):
            raise ValueError(f"m must be in {{2, 3, 4}}; got m={self.m}")
        if self.rs_half_life <= 0:
            raise ValueError(
                f"rs_half_life must be > 0; got {self.rs_half_life}"
            )
        if self.ewma_corr_half_life <= 0:
            raise ValueError(
                f"ewma_corr_half_life must be > 0; "
                f"got {self.ewma_corr_half_life}"
            )
        if self.date_range[0] > self.date_range[1]:
            raise ValueError(
                f"date_range[0] must be <= date_range[1]; "
                f"got {self.date_range}"
            )
        if len(self.symbols) == 0:
            raise ValueError("symbols must contain at least 1 symbol")

    @property
    def regime_assignments(self) -> pd.Series:
        """Argmax-MAP regime index per day. Convenience for stress-period
        checks."""
        return self.posterior_probs.idxmax(axis=1)


def fit_regime_mixture(
    w_hat: pd.Series, *, m: int = 3, random_state: int = 0,
) -> tuple[MVMixingDistribution, dict[str, Any]]:
    """Fit a 1-D Gaussian mixture with m components to the regime
    statistic, sort ascending by mean, pin the largest-π component to
    w=1.0, return (MVMixingDistribution, diagnostics).

    diagnostics keys:
      log_likelihood, bic, converged, n_iter, posterior_probs (DataFrame).
    """
    if m not in (2, 3, 4):
        raise ValueError(f"m must be in {{2, 3, 4}}; got m={m}")
    n_min = max(50, 50 * m)
    if len(w_hat) < n_min:
        raise ValueError(
            f"insufficient samples: need len(w_hat) >= max(50, 50·m) "
            f"= {n_min}; got {len(w_hat)}"
        )
    if not np.isfinite(w_hat.values).all():
        n_nan = int((~np.isfinite(w_hat.values)).sum())
        raise ValueError(
            f"w_hat must be finite; got {n_nan} non-finite value(s)"
        )

    arr = w_hat.to_numpy().reshape(-1, 1)
    gmm = GaussianMixture(
        n_components=m, covariance_type="full", random_state=random_state,
    )
    gmm.fit(arr)

    means_raw = gmm.means_.ravel()
    weights_raw = gmm.weights_
    # Sort ascending by mean.
    order = np.argsort(means_raw)
    w_sorted = means_raw[order]
    pi_sorted = weights_raw[order]
    posterior_raw = gmm.predict_proba(arr)
    posterior_sorted = posterior_raw[:, order]

    # Pin the largest-π component to w=1.0.
    k_pin = int(np.argmax(pi_sorted))
    pin_value = w_sorted[k_pin]
    if pin_value <= 0:
        raise RuntimeError(
            f"largest-π component has non-positive mean {pin_value}; "
            "cannot pin"
        )
    w_pinned = w_sorted / pin_value
    # Force exact 1.0 at k_pin (defensive against float drift).
    w_pinned[k_pin] = 1.0

    mixing = MVMixingDistribution(
        w_values=w_pinned, pi_values=pi_sorted,
    )

    n_params = m * 3 - 1  # m means + m vars + (m-1) weights
    log_lik_total = float(gmm.score(arr) * len(arr))
    bic = float(n_params * np.log(len(arr)) - 2 * log_lik_total)
    diagnostics = {
        "log_likelihood": log_lik_total,
        "bic": bic,
        "converged": bool(gmm.converged_),
        "n_iter": int(gmm.n_iter_),
        "posterior_probs": pd.DataFrame(
            posterior_sorted, index=w_hat.index,
            columns=list(range(m)),
        ),
    }
    return mixing, diagnostics


DEFAULT_STRESS_PERIODS: list[tuple[str, str]] = [
    ("2008-09-01", "2008-12-31"),   # GFC peak
    ("2011-08-01", "2011-08-31"),   # Euro / S&P downgrade
    ("2015-08-01", "2015-09-30"),   # China devaluation
    ("2018-10-01", "2018-12-31"),   # Q4 vol spike
    ("2020-02-15", "2020-04-30"),   # COVID
    ("2022-01-01", "2022-03-31"),   # Rate-hike onset
]


def stress_period_coverage(
    calibration: RegimeCalibration,
    *,
    stress_periods: list[tuple[str, str]] | None = None,
    stress_regime: int | None = None,
) -> pd.DataFrame:
    """For each (start, end) window, report n_days in the window,
    fraction of days where the MAP regime equals stress_regime, and
    mean posterior probability of stress_regime across the window.

    Defaults:
      stress_periods = DEFAULT_STRESS_PERIODS
      stress_regime = argmax(calibration.mixing.w_values) (largest-w regime)
    """
    if stress_periods is None:
        stress_periods = DEFAULT_STRESS_PERIODS
    if stress_regime is None:
        stress_regime = int(np.argmax(calibration.mixing.w_values))

    assignments = calibration.regime_assignments
    posterior_col = calibration.posterior_probs[stress_regime]
    rows = []
    for start_str, end_str in stress_periods:
        start = pd.Timestamp(start_str)
        end = pd.Timestamp(end_str)
        mask = (assignments.index >= start) & (assignments.index <= end)
        n_days = int(mask.sum())
        if n_days == 0:
            stress_cov = 0.0
            mean_post = 0.0
        else:
            window_assign = assignments[mask]
            window_post = posterior_col[mask]
            stress_cov = float((window_assign == stress_regime).mean())
            mean_post = float(window_post.mean())
        rows.append({
            "start": start_str,
            "end": end_str,
            "n_days": n_days,
            "stress_coverage": stress_cov,
            "mean_posterior": mean_post,
        })
    return pd.DataFrame(rows)


def calibrate_regime(
    ohlc: dict[str, pd.DataFrame],
    *,
    m: int = 3,
    rs_half_life: int = 5,
    ewma_corr_half_life: int = 252,
    random_state: int = 0,
) -> RegimeCalibration:
    """End-to-end calibration: OHLC → MVMixingDistribution + diagnostics.

    Composes the four pipeline stages with reproducibility metadata
    captured automatically. Notebook callers wanting to inspect
    intermediate stages should call the four stage functions directly.
    """
    log.info(
        "regime_calibration.start",
        extra={
            "n_symbols": len(ohlc), "m": m, "rs_half_life": rs_half_life,
            "ewma_corr_half_life": ewma_corr_half_life,
        },
    )
    vol = rogers_satchell_vol(ohlc, half_life=rs_half_life)
    standardised = standardise_returns(ohlc, vol)
    w_hat = regime_statistic(
        standardised, ewma_corr_half_life=ewma_corr_half_life,
    )
    mixing, diagnostics = fit_regime_mixture(
        w_hat, m=m, random_state=random_state,
    )
    cal = RegimeCalibration(
        mixing=mixing,
        w_hat=w_hat,
        posterior_probs=diagnostics["posterior_probs"],
        log_likelihood=diagnostics["log_likelihood"],
        bic=diagnostics["bic"],
        converged=diagnostics["converged"],
        n_iter=diagnostics["n_iter"],
        symbols=tuple(sorted(ohlc.keys())),
        date_range=(w_hat.index[0], w_hat.index[-1]),
        m=m,
        rs_half_life=rs_half_life,
        ewma_corr_half_life=ewma_corr_half_life,
    )
    log.info(
        "regime_calibration.done",
        extra={
            "converged": cal.converged, "n_iter": cal.n_iter, "bic": cal.bic,
        },
    )
    return cal


def compare_m(
    ohlc: dict[str, pd.DataFrame],
    *,
    m_values: list[int] | None = None,
    **calibrate_kwargs: Any,
) -> pd.DataFrame:
    """Fit calibrate_regime for each m in m_values; return a comparison
    frame indexed by m with columns:
      [log_likelihood, bic, converged, n_iter, smallest_pi, w_range].

    `w_range = max(w) / min(w)` is a one-number summary of regime
    separation; values near 1 indicate degenerate fits.
    `smallest_pi` flags the 'effectively dormant' regime case.
    """
    if m_values is None:
        m_values = [2, 3, 4]
    rows = []
    for m in m_values:
        cal = calibrate_regime(ohlc, m=m, **calibrate_kwargs)
        rows.append({
            "m": m,
            "log_likelihood": cal.log_likelihood,
            "bic": cal.bic,
            "converged": cal.converged,
            "n_iter": cal.n_iter,
            "smallest_pi": float(np.min(cal.mixing.pi_values)),
            "w_range": (
                float(np.max(cal.mixing.w_values))
                / float(np.min(cal.mixing.w_values))
            ),
        })
    return pd.DataFrame(rows).set_index("m")
