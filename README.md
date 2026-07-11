# eos — eye of sauron

Tools for understanding *why* markets move: attributing moves to their drivers,
contextualising them against history, and examining the correlation structure
that links them.

## Why the architecture looks like this

Two constraints shaped it.

**The same analytics must run on different data.** At home the sources are free
(Yahoo, FRED) and thin. At work they are a vendor feed: intraday, point-in-time,
complete. Nothing above the `ports` layer may know which one it is talking to.

**The universe is wide, the inference target is narrow.** To explain the S&P you
need hundreds of single names, plus rates, FX, and commodities — but the answer
you want is about one instrument. The panel types have to make the wide part
cheap and the narrow part precise.

## Layers

Dependencies point strictly inward. `import-linter` enforces this in CI — it is
not a convention that decays.

| Layer | Knows about | Contains |
|---|---|---|
| `domain` | nothing | `InstrumentId`, `Frequency`, `Panel`, `Attribution`, `CorrelationMatrix` |
| `analytics` | `domain` | returns, WLS, PCA, factor selection, robust PCA, subspace stability, attribution |
| `ports` | `domain` | `MarketDataPort`, `ReferenceDataPort`, `SymbologyPort` |
| `application` | `ports`, `analytics` | use cases: `AttributeMove` |
| `adapters` | `ports` | Yahoo, FRED, cache, synthetic, vendor |
| `composition` | everything | the one place adapters are chosen |

The core is pure: no `requests`, no `yfinance`, no filesystem. `pandas` and
`numpy` are treated as language-level data structures, not as I/O.

### Ports carry capabilities, not just methods

Every `MarketDataPort` answers the same question, but they differ in what they
*can* answer. Yahoo will not serve a year of minute bars. So adapters publish
`Capabilities`, and a request that exceeds them raises `UnsupportedRequest` at
the boundary rather than returning a quietly-truncated frame.

`point_in_time` is part of that contract. Free sources restate their data and
have no historical index membership; anything computed from them carries
survivorship bias. The flag makes that visible instead of folkloric.

### Synthetic intraday

High-frequency data isn't available for free, but the analytics that consume it
can still be built. `SyntheticIntradayMarketData` wraps a real daily source and
fills each session with a Brownian bridge — pinned to yesterday's real close and
today's real close, with a U-shaped intraday volatility and volume profile.

Daily facts stay true; intraday texture is plausible. Code written against it
runs unchanged against the vendor feed. It is **not** a market simulator: no
microstructure, no jumps, no volume–price coupling. Don't calibrate on it.

### Composing adapters

Adapters implement the same protocol they wrap, so they stack:

```python
Caching( Synthetic( Routing([ Fred, Yahoo ]) ) )
```

Routing picks a source per instrument (FRED for macro, Yahoo for the rest).
Synthetic intercepts intraday requests. Caching sits outermost, so it memoises
the final answer — synthetic paths included, which keeps notebooks reproducible
across kernel restarts. Moving to work replaces the inner stack with
`VendorMarketData` and changes nothing else.

## The first vertical slice: move attribution

```python
from datetime import date
from eos.application.use_cases.attribute_move import AttributeMove, AttributeMoveRequest
from eos.composition.container import build_market_data
from eos.domain.instruments import equity

attribute = AttributeMove(build_market_data())
result = attribute(AttributeMoveRequest(
    target=equity("NVDA"),
    factors={"market": equity("SPY"), "tech": equity("XLK"), "semis": equity("SMH")},
    as_of=date(2024, 8, 5),
))
print(result.to_frame())
```

```
          contribution_bp      beta  factor_move_z
market            -623.51      2.11          -3.98
semis              365.26      1.49           2.92
tech               261.79      2.53           1.73
residual          -652.36       NaN          -3.87
total             -656.89       NaN            NaN
```

On the yen-carry unwind, NVDA fell 6.6% — but semis, its own sector, fell only
2.4%, and *outperformed* a −4σ market. The factor contributions nearly cancel;
essentially the whole move is a −3.9σ residual. NVDA underperformed the basket it
belongs to, and no amount of beta accounts for it. **That is the output the tool
exists to produce.** `|residual_z| > 2` is the interesting case, not a failure.

Three decisions make that number mean something:

**Nothing is estimated on the day being explained.** Betas *and* the
orthogonalisation basis are both fit on `training_window(index, as_of, lookback)`
— the observations strictly before `as_of`. One definition, used by both, because
the first version of this leaked the event day into the basis through
`orthogonalise` and shifted the reported betas by ~10%. A residual is only a
measure of surprise if it is out-of-sample.

**Factors are orthogonalised in a declared order.** Regress NVDA on raw
{SPY, XLK, SMH} and you get a market beta of **−1.39** — not a hedge, just a
near-singular design matrix letting the betas trade variance among themselves.
Sequential residualisation gives each factor only what the earlier ones did not
span. Putting `market` first says the market gets credit for shared moves;
reverse the order and you reverse the attribution, so choose deliberately.

**The residual does not depend on that choice.** Orthogonalisation is a change of
basis, so `total`, `residual` and `R²` are invariant to `order` — only the split
of credit moves. This is asserted in the test suite, and it is what makes the
decomposition a decomposition of something rather than an artefact of an
arbitrary ordering. Fit the basis on the wrong window and the invariance still
holds; only the betas quietly go wrong. Hence the shared training window.

## Statistical factors over a wide universe

The second vertical slice (`notebooks/02_statistical_factors.ipynb`) extracts a
small factor set from a large cross-section. It is built as a ladder, each rung
relaxing one assumption that ordinary PCA makes and that financial data violates:

- **Devolatise** (`analytics/estimators/volatility.py`) — standardise each column
  by its own *one-step-ahead* conditional vol. The counting tests below assume
  identically distributed rows; heteroskedastic rows fatten the eigenvalue bulk.
  The `.shift(1)` matters: divide by a vol that has seen today and you fabricate a
  well-behaved panel that is a lie. Does **not** undo Forbes–Rigobon conditioning
  bias — correlation is scale-invariant, so dividing by a constant leaves it alone.
- **Robust correlation** (`analytics/estimators/correlation.py`) — Kendall/Spearman
  with the `sin` transform back to a Pearson-interpretable matrix, then Higham's
  nearest-PSD projection, since an elementwise transform of a PSD matrix need not
  be PSD.
- **Count factors** (`analytics/factor_models/selection.py`) — three estimators
  with different nulls, reported together. On a 48-name panel they disagree
  loudly, and the disagreement is the point: Marchenko–Pastur says ~25 (its
  single-noise-level null cannot represent per-asset idiosyncratic variance, so it
  reads the spread as factors), Ahn–Horenstein says 1 (the market dominates the
  largest spectral gap; `skip=1` looks below it and then agrees on 3), parallel
  analysis says 3 (permutation preserves each marginal, so it is immune to both
  failures). Plus `spike_diagnostic`: the BBP closed form for how much of a
  detected *eigenvector* is real, since clearing the noise bulk certifies the
  eigenvalue, not the loadings.
- **Subspace stability** (`analytics/subspace.py`) — the falsifiability layer.
  Eigenvectors are gauge-dependent (sign, and rotation within degenerate blocks),
  so comparing them across windows measures noise. Principal angles between the
  spanned *subspaces* are invariant to that gauge; this is the only honest way to
  claim the factor structure did or did not move.
- **Robust PCA** (`analytics/factor_models/robust.py`) — separate systematic `L`
  from idiosyncratic events `S`. Exact PCP is misspecified for returns, which are
  low-rank + sparse + *dense* noise; with nowhere for the noise to go it floods
  `S` (only 13% zeros) and inflates `rank(L)` to 30. Stable PCP adds a dense term
  and recovers rank 4 with a 99.7%-sparse `S` whose top entries are, unlabelled,
  real single-name news events (META −26%, INTC dividend suspension, ABBV trial
  failure). This is the attribution residual estimated jointly across the panel.

The recurring lesson, and the reason `count_factors` returns three numbers
instead of one: every estimator has a distinct failure mode on non-stationary,
fat-tailed, heteroskedastic data, and running several with different nulls turns
each one's blind spot into a cross-check.

The BBP detection threshold, `sum(beta^2) > sqrt(N/T)`, is why "large universe,
small inference target" is a real tension rather than a free lunch: widening the
panel strengthens the market factor and *weakens* every narrow sector factor,
because N grows but a sector's signal does not.

**Cluster-then-PCA** (`analytics/factor_models/clustered.py`,
`notebooks/03_cluster_then_pca.ipynb`) is the answer to that: shrink the effective
N. Cluster the names on correlation distance `sqrt(2(1-rho))` — which is Euclidean
in standardised-return space, so Ward linkage is legitimate — then take within-
cluster PC1 as each sector's factor, where the local threshold `sqrt(N_c/T)` is a
fraction of the global one. Every cluster factor is certified against its *own*
local BBP overlap, so a cluster is reported as a factor only if its loadings carry
information. On the live 48-name universe this recovers GICS sectors at ~98%
purity with every factor's eigenvector overlap above 0.9, using no sector labels.

Three things it taught us, each by running it:

- **Cluster on the market-in correlation, but extract market-neutral factors.**
  Leaving the market in lifts within-sector correlation above cross-sector, so the
  blocks separate more cleanly (96% vs 92% purity); the market is removed only for
  what the factors *mean*.
- **Auto-selecting the number of clusters is unreliable here, and the code says
  so.** Sector structure is hierarchical — macro groups → sectors → sub-sectors,
  all real — so silhouette lands coarse and a gap statistic runs to the ceiling.
  Pass an explicit `k` chosen from the dendrogram; the tool certifies whatever
  granularity you pick rather than pretending to know the right one.
- **The market-neutral sector factors are not orthogonal.** Removing one common
  mode from K balanced sectors forces a `-1/(K-1)` correlation among the residuals
  — they live on a simplex. Impose orthogonality explicitly if you need it.

The remaining rung is an observed proxy like `SMH` to skip statistical estimation
of a narrow factor entirely (already used in the attribution use case), and IPCA
below.

## Getting started

```bash
uv sync --extra free --extra notebook

uv run pytest                # 64 tests, no network
uv run lint-imports          # the layering contract
uv run mypy                  # strict on domain/analytics/ports/application
uv run ruff check src tests

uv run jupyter lab notebooks/01_move_attribution.ipynb
```

The test suite never touches the network: `tests/conftest.py` has a
`FakeMarketData` port with a known factor structure, so the analytics are checked
against betas we planted rather than against whatever the market did.

Configuration is environment-driven (`EOS_PROFILE=home|work`); see
`eos/composition/settings.py`.

## Status

Built: domain, attribution, PCA, the factor-estimation ladder (devolatise, robust
correlation, three-way factor counting with BBP eigenvector diagnostics, subspace
stability, stable robust PCA, cluster-then-PCA), the port layer, four adapters,
one use case, three executed notebooks.

Also built (merged from the `covmgr` line of work, adopting eos's types): a
covariance/forecasting stack under `analytics/`. `CovarianceMatrix` is the
covariance sibling of `CorrelationMatrix`. `analytics/estimators` adds sample,
Ledoit-Wolf shrinkage, Marchenko-Pastur eigenvalue-clipped, realized, realized-
kernel, and DCC-GARCH covariance estimators (each takes a `ReturnPanel`, returns
a `CovarianceMatrix` via `covariance_matrix_of`). `analytics/forecasters` adds
static, DCC-filter, HAR-RV, HEAVY, and bottom-up-RC forecasters (one-shot and
rolling-path). `analytics/evaluation` adds the out-of-sample scoring harness
(Frobenius, Gaussian log-likelihood, energy score, spectral diagnostics) that
scores a forecaster against rolling realized covariance. On the data side, a
Parquet `MarketDataPort` plus a FirstRate CSV→Parquet ingest and a DuckDB query
helper give eos a real intraday store that composes under the caching decorator.

Also built (second wave — the joint-distribution stack): `analytics/copulas`
(Gaussian, Student-t, Clayton 0°/180°, skew-t, and NMVM copulas with Patton
time-varying recursions), `analytics/density` (bivariate/multivariate density
forecasts + empirical KDE/copula grids), the pair-copula density forecasters
(GARCH and HEAVY marginals) in `analytics/forecasters`, the density scoring track
in `analytics/evaluation`, `analytics/regime` (NMVM regime calibration), and
`eos/viz` (matplotlib plotters — density heatmaps, residual grids, tail-dependence,
regime-coloured scatter; the core is kept render-free by the import contract).

Still deferred (a self-contained stack in `covmgr`, not ported): the
Hamilton/CLI/artifact-lineage orchestration layer. eos keeps its
use-case/notebook style; that was an explicit scoping choice, not a gap.

Next: IPCA for loadings that vary with observable characteristics — blocked on
`ReferenceDataPort` (characteristics + point-in-time membership), the same gap as
survivorship. After that: historical analogues, then FastAPI entrypoints and the
React frontend once the analytics have settled.

Known gaps, in the order they will bite:

- `ReferenceDataPort` is defined but has no adapter, so there is no universe
  construction and no point-in-time index membership. Every wide-universe result
  currently carries survivorship bias.
- `VendorMarketData` is a stub. It is the only file that must be written to move
  to a desk.
- `weighted_ols` guards on the condition number but the default limit (`1e8`) is
  far too loose to catch the collinearity that actually matters in factor
  regressions. Orthogonalise instead of relying on it.
- Attribution is single-period. Multi-period requires compounding the
  contributions, which log returns make additive but which nobody has written.
