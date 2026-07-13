# Market contextualization

**Status:** design approved, not yet implemented
**Date:** 2026-07-12

## Purpose

Markets are high-dimensional. Humans are not. This capability compresses a live
equity universe into a small, *stable* vocabulary of themes, and then reports
only what has **changed** about that vocabulary since last time — which themes are
emerging, which are waning, and which correlations have moved.

The existing library already estimates structure. What it cannot do is *compare*
two structures and say what is different. That comparison layer is this project.

## The organising idea: a hierarchy of removal

```
returns
  -> remove market                  (global PC1)
  -> remove anchored themes         (the current vocabulary)
  -> residual
```

At every level, look for coherence, and gate it with the BBP certificate.

- **Waning** = an anchored theme loses coherence, or rotates away from itself.
- **Emerging** = coherence appears in the residual — a block the market is
  trading together that the vocabulary has no word for yet.
- **Changing correlations** = the relationships *between* themes, and of
  individual names *to* themes, move by more than their own noise.

## Non-goals

- Not an alerting system, not a scheduled brief, not a dashboard. The deliverable
  is a pure domain object plus `notebooks/08_context.ipynb`. A narration layer may
  sit on top later; the object is designed to make that cheap (every finding
  carries an effect size and a significance, so a narrator can *rank* statements
  rather than dump them), but it is out of scope here.
- Not IPCA. Time-varying betas are handled here descriptively (rolling
  `estimate_exposures`), not by a structural model. Rung 5 of the factor ladder
  remains blocked on `ReferenceDataPort`.

## Section 1 — Anchored themes

### What a theme is

A theme is a **cluster of names** (its human-readable identity) together with the
**within-cluster PC1** it carries (its direction, which any name — member or not —
can be regressed onto). Both halves matter: the membership list is what a human
reads; the loading vector is what lets you decompose an arbitrary underlying's
return onto themes.

`ClusterFactor` in `factor_models/clustered.py` is already exactly this object.

### Anchoring: freeze the vocabulary

`fit_clustered_factors` recomputes loadings on every call, so cluster identity
churns between windows: "cluster 3" this month is not "cluster 3" last month. A
system whose vocabulary changes every week cannot be learned, and comprehension is
the entire point. So:

1. Fit clusters **once** on a long reference window.
2. Promote each recoverable `ClusterFactor` to an `AnchoredTheme`, freezing
   `members` **and** `loadings`.
3. Roll forward by **scoring, not refitting**: the theme's return on any window is
   `standardised_returns[members] @ frozen_loadings`. The linear combination never
   changes, so the series is comparable across time and across regimes. It is a
   fixed portfolio, not a moving target.

**The panel must be devolatised at the boundary.** Every public entry point in
`eos.analytics.themes` requires `ReturnKind.STANDARDISED` and raises otherwise. The
panel is standardised *once*, up front, by `estimators.volatility.devolatise` —
which is causal (one-step-ahead EWMA, `.shift(1)`, no look-ahead).

This is not a formality. If instead each window re-standardised its own slice, the
effective weight on name `i` would become `loading_i / sigma_i,window` and would
drift with volatility. The loadings would still *look* frozen while the portfolio
they describe quietly changed underneath — and "a fixed portfolio, not a moving
target", the claim the entire layer rests on, would be false.

Theme identity is therefore stable **by construction**. There is no cluster
matching / tracking problem, because clusters are never re-derived.

### Health: four numbers per theme per window

| metric | question it answers | source |
| --- | --- | --- |
| internal ρ̄ of members | is the block still a block? | `estimators/correlation.py` |
| local BBP margin | is it still a *factor*, or now just a grouping? | `selection.spike_diagnostic` at local `q` |
| variance share of universe | does it still *matter*? | frozen factor vs panel |
| angle(frozen loadings, current within-block PC1) | is it still the *same* theme? | `subspace.principal_angles` |

### Waning is two events, not one

The fourth metric is the load-bearing design decision. Refitting loadings each
window would silently *absorb* internal rotation. Freezing them turns that
rotation into an observable. Consequently waning decomposes into two genuinely
different market events, which the system must never conflate:

- **Dissolution** — ρ̄ and BBP margin decay. The block stops co-moving. The theme
  is dying.
- **Drift** — ρ̄ and BBP margin stay high, but the angle to the frozen vector
  opens. The block still co-moves, around a *different axis*. The theme is
  quietly becoming a different theme under a stable name (semis moving from
  "cyclical memory" to "AI compute").

Under refit-every-window, drift is invisible by construction. Under
freeze-and-measure it is a first-class alarm.

### Emergence: the residual channel

Same machinery, different panel. Regress every name on `[market] + [all anchored
theme factors]`, cluster the residual panel, and any block clearing its **local**
BBP threshold is an emerging-theme candidate.

**Correctness detail.** The residuals are orthogonal to the `K+1` removed factors
by construction, so the BBP null must use `q = N_c / (T - K - 1)`, not `N_c / T`.
Using the naive `q` over-reports emergence.

**Sub-theme fission falls out free.** A residual block whose members lie *inside*
an existing theme is that theme splitting ("semis is separating into AI-compute
and analog"). Same detector, no extra code.

### Birth and death need hysteresis

Context is evaluated on a **monthly step** (21 trading days).

- **Promotion:** a residual block clears local BBP on **3 consecutive** evaluations
  → it enters the vocabulary as an `AnchoredTheme`, anchored on the window at
  which it was promoted.
- **Demotion:** an anchored theme fails its local BBP certificate on **3
  consecutive** evaluations → it leaves the vocabulary.

Without hysteresis, a block hovering at the threshold flickers in and out and the
vocabulary is unstable again.

## Section 2 — What is changing

### The universal rule

> **Every change statement compares two *non-overlapping* windows.**

Adjacent rolling windows share almost all their data; their sampling errors are
near-perfectly correlated and their difference has no computable noise level.
Non-overlapping windows have independent errors, so every Δ has an honest standard
error and every claim is testable.

Default: **window A = the last 126 observations (~6m), window B = the 126 before
that.** These never overlap.

This matters more than it looks. A system whose job is to surface interesting
things will surface interesting things about nothing, and rolling-window wiggle is
indistinguishable from a regime shift unless it is gated.

### The four change channels

| channel | statistic | noise gate |
| --- | --- | --- |
| theme cohesion (dissolution) | Δρ̄ of members | Fisher-z, `1/(T_A-3) + 1/(T_B-3)` |
| theme identity (drift) | angle(frozen loadings, current PC1) | block-bootstrap CI on the angle |
| **theme × theme** | Δρ between frozen theme returns | Fisher-z, two windows |
| **name → theme** | Δβ from `estimate_exposures` per window | `se_A² + se_B²` (independent windows) |
| emergence | local BBP margin on the residual panel | the threshold *is* the gate |

### The two-window rule cancels the simplex bias

Removing the market from `K` roughly balanced blocks constrains their residual
factors to sum to ~zero, forcing pairwise correlation ≈ `-1/(K-1)` between them
(see the module docstring of `clustered.py`). So the theme×theme correlation
**level is biased**, and a naive report would hallucinate "semis and energy are
negatively correlated" every single day.

But that bias is a function of `K`, not of time. With `K` fixed **it cancels in
the difference.** Levels are biased; *changes are not*.

Therefore the theme×theme channel **leads with Δρ** and reports the level only as
a footnote, annotated with its `-1/(K-1)` baseline. A known gotcha becomes a
design constraint.

### Multiple testing

The name→theme channel runs `K × N` tests per evaluation (with K≈11 and N≈48,
that is ~500). At a nominal 5% level, ~25 spurious "loading drift" findings per
month is a *guaranteed* false narrative. Each channel's family of tests therefore
gets **Benjamini–Hochberg FDR control at q = 0.10**, applied within-channel.
Reported findings carry both the raw p-value and the BH-adjusted one.

### Upstream change

`weighted_ols` in `analytics/regression.py` returns betas with no uncertainty.
The name→theme channel needs standard errors, so `OLSResult` gains
`beta_se`, from `sigma² · (XᵀWX)⁻¹`. This is a gap in `OLSResult` regardless of
this project.

## Module layout

Follows the existing pure-library / isolated-viz split; the core stays
render-free.

```
src/eos/domain/themes.py           AnchoredTheme, ThemeHealth, EmergingCandidate,
                                   ThemeDrift, MarketContext
src/eos/analytics/themes/
    anchor.py        promote ClusterFactor -> AnchoredTheme (build the vocabulary)
    health.py        score a frozen theme on a window (rho-bar, BBP, var share, angle)
    emergence.py     residual panel -> cluster -> local BBP -> candidates
    drift.py         theme-x-theme and name->theme change, two-window
    _significance.py Fisher-z, two-window delta tests, bootstrap angle CI, BH-FDR
    context.py       orchestrator: contextualise(...) -> MarketContext
src/eos/viz/themes.py              plots
notebooks/08_context.ipynb         the story
src/eos/analytics/regression.py    + beta_se on OLSResult
```

`MarketContext` is the single return value: the vocabulary with each theme's
health, the emerging candidates with their BBP margins, the theme×theme drift
matrix, and the name→theme drift table. Every finding carries an effect size and a
significance so that a later narrator can rank rather than dump.

## Testing

The governing constraint is the anti-pattern recorded in
`eos-copula-test-tautology`: tests that re-spell the implementation instead of
confronting it. Every test below uses a synthetic panel whose truth is known
**independently of the code**.

1. **Recovery** — 3 planted blocks; anchoring finds them.
2. **Emergence** — a 4th block switches on at `t = T/2`. Assert it is promoted
   *after* the switch, and provably **absent** before it.
3. **Dissolution vs drift are distinguished** — plant a block whose loading vector
   *rotates* while staying tight. Assert ρ̄ and BBP margin stay high **and** the
   angle opens. A system that conflated the two fails this test. This is the test
   that earns the freeze-and-measure design.
4. **The null / false-positive test — the most important one.** A pure-noise panel,
   and separately a *stable-theme* panel, run through many evaluations. Assert
   **zero promotions**, and change-alarm rate ≤ nominal after BH-FDR. The suite's
   job is to prove the system stays **quiet when nothing is happening**; "it found
   something interesting" is not evidence of anything.
5. **Simplex baseline** — `K` balanced blocks, market removed. Assert theme×theme
   correlation sits near `-1/(K-1)`, **and** that the change statistic correctly
   reports *no change* despite that biased level.
6. **`beta_se` correctness** — check against a closed-form OLS case; verify the
   weighted case against an analytic result, not against the implementation.

## Known risks

- **The reference window is a choice, and it leaks into everything.** A vocabulary
  anchored on 2021 will describe 2026 badly. Re-anchoring is a manual, deliberate
  act (it resets the vocabulary the human has learned), not an automatic one. The
  promotion/demotion process is what absorbs slow change between re-anchorings.
- **Clustering k must be passed explicitly.** Auto-selection is unreliable on real
  universes (silhouette lands on macro groups, gap statistic runs to the ceiling —
  sector structure is hierarchical with no single true k). See
  `eos-factor-model-ladder`.
- **Non-stationary vol** is not addressed here beyond what `estimators/volatility.py`
  already does upstream. Correlation is scale-invariant, so devolatising does not
  fix the Forbes–Rigobon conditioning bias; a "correlations rose in the crash"
  finding may be partly mechanical. This is a caveat on interpretation, not a bug
  to fix in this layer.
