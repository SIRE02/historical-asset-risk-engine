# Tail risk and stress

These estimators measure the tail of the released portfolio-loss
sample and apply named shocks to the same book. They are static
bounded-sample measurements: no coverage tests, no research splits, no
next-session forecast records. VaR/ES use one-session return intervals;
stress scenarios can compound shocks over multiple sessions.
Source review: `0.3.0`, 2026-11-29.

The loss sample is `-portfolio_return` (return dimension) and
`hypothetical_loss` (currency dimension) over every aligned interval in the
configured sample, including intervals that end after `as_of_date`. Both
dimensions are reported separately. `--tail-risk-window` does not shorten this
sample; it applies only to the trailing series below.

## Historical Value at Risk

For ascending ordered losses `L_(1) <= ... <= L_(n)` and `0.5 < alpha < 1`,
the canonical historical VaR is the generalized-inverse empirical quantile:

```
VaR_alpha(L) = L_(ceil(n * alpha))
```

- **Units:** loss units of the dimension. **Sign:** loss positive; a negative
  VaR stays negative and is never floored at zero.
- The descriptive `quantile_method` is an asset-level statistic and
  does **not** redefine risk VaR.
- Reports `observation_count`, the order-statistic rank, and a small-tail
  warning when the expected tail count `m = n * (1 - alpha)` is below 10. Below
  1, the warning says the estimate is dominated by the single most extreme
  loss. VaR and ES carry the same warning because they read the same `m`.
- **Artifact:** `portfolio_value_at_risk.csv` (frozen columns).

Direct historical VaR/ES calls accept a single observation, but require a
non-empty one-dimensional finite sample. The normal comparison requires at
least two observations. The CLI's combined descriptive summary separately
requires at least four returns per asset.

## Historical Expected Shortfall

Same equal-mass empirical distribution; upper-tail probability exactly
`1 - alpha`. Let `m = n * (1 - alpha)`, `k = floor(m)`, `delta = m - k`:

```
ES_alpha(L) = (sum of the largest k losses + delta * L_(n - k)) / m
```

- The sum is empty when `k = 0`.
- `m`, `k`, `delta`, and the VaR rank `ceil(n * alpha)` use exact rational
  arithmetic from the shortest decimal representation of the validated float
  `alpha` (`0.99` becomes `99/100`). The warning uses the resulting tail mass.
  In binary floating point `10 * (1 - 0.80)` is
  `1.9999999999999996`, so `floor` would drop a full-weight observation, and
  `100 * (1 - 0.99)` is `1.0000000000000009`, which would add a spurious
  boundary observation with weight about `9e-16`.
- The reported `tail_contributions` weights (`1 / m` on each of the `k` largest
  losses, `delta / m` on `L_(n - k)`) always sum to one and are written to
  `portfolio_expected_shortfall_tail_weights.csv` so ES is auditable.
- `ES_alpha >= VaR_alpha` is verified within tolerance under the loss-positive
  convention.
- **Artifact:** `portfolio_expected_shortfall.csv` (frozen columns).

## Normal-parametric comparison

A Gaussian benchmark, not a claim that losses are normal. With sample mean
`mean_loss`, sample standard deviation `sd_loss` (`ddof = 1`), standard-normal
quantile `z_alpha`, and density `phi`:

```
normal_var_mean_included = mean_loss + sd_loss * z_alpha
normal_es_mean_included  = mean_loss + sd_loss * phi(z_alpha) / (1 - alpha)
normal_var_zero_mean     = sd_loss * z_alpha
normal_es_zero_mean      = sd_loss * phi(z_alpha) / (1 - alpha)
```

Both the mean-included and zero-mean variants are reported. `z_alpha` and
`phi` come from `statistics.NormalDist` (no extra dependency). Student-t and
conditional distributions stay in the forecasting project.

- **Artifact:** `tail_risk_comparison.csv` - historical VaR/ES beside the four
  normal values (frozen columns).

## Trailing book VaR and ES

With an exposure history, the loss sample is rebuilt at each `as_of_date` from
the snapshot known that day:

```
historical_loss[s | t] = -transpose(x_t) * simple_return[s]
```

for intervals `s` ending no later than `t`, over the configured
`--tail-risk-window` (or all prior intervals). The series is keyed by
`as_of_date`, `exposure_snapshot_id`, window, and confidence. It carries no
`forecast_id`, research split, or `generation_mode` - it is a risk report of
dated books, not a forecast store.

The window is a maximum observation count, not a minimum sample requirement.
CLI confidence defaults to `0.95`; a configured window must be an integer
of at least two, and omitting it uses all prior available intervals.
Any non-empty available sample is reported as `measured`, even before the
configured window fills. An empty sample produces `no_trailing_observations`
with blank VaR/ES. Rows are in base-currency loss units only; the headline
tables separately report return and currency dimensions.

The underlying estimators calculate small-tail warnings, but the trailing
CSV does not store them, and the quality-report warning list covers headline
samples only. `measured` is therefore not evidence of an adequate tail sample.
Direct `compute_tail_analytics` calls validate `window >= 2` (when provided),
reject duplicate `as_of_date` snapshots, and require every history snapshot
to match the primary book's `portfolio_id` and `market_calendar_id`. See
[the portfolio boundary](portfolio-contract.md#exposure-history-boundary).

- **Artifact:** `trailing_portfolio_tail_risk.csv` (frozen columns).

## Named historical and hypothetical stress

A scenario has no probability. Scenarios are authored in a catalog JSON
(`--stress-catalog-path`); each `(scenario_id, scenario_version)` pair is
intended to remain immutable and its `content_hash` is re-verified on load.
The loader rejects duplicate pairs within one catalog, but has no registry of
previously published pairs. Editing content and recomputing its hash can pass;
version discipline is an authoring responsibility.

- **Historical** scenarios are authored from observed simple returns over an
  explicit session range with `historical_shock_vector`:
  `cumulative_shock[i] = product(1 + simple_return[i, d]) - 1`. A run applies
  the stored, hash-verified shocks and never re-derives them, so a published
  scenario does not change when the price file does. A historical scenario
  must record `session_start` and `session_end`; a hypothetical one gives both
  or neither. Both are exact `YYYY-MM-DD` dates with start no later than end.
  The helper requires both `session_start` and `session_end` to exist in the
  return index and accepts an optional `calendar` to verify consecutive
  sessions across the range. The catalog loader checks date syntax/order and
  content integrity, not that stored shocks reproduce the declared historical
  period. Independently verify historical provenance when authoring a
  scenario; a valid hash does not establish it.
- **Hypothetical** scenarios are explicit `instrument_id` simple-return shocks
  `q[i]`.
- Both `load_stress_catalog` and direct `StressScenario` construction /
  `apply_stress` enforce shock non-emptiness, unique non-empty instrument ids,
  finite non-boolean shocks `>= -1`, valid session ranges, non-boolean finite
  exposures, held-instrument coverage, and canonical `content_hash`
  verification.

Applied to the current as-of currency exposures:

```
scenario_pnl[i]  = x[i] * q[i]
scenario_loss[i] = -scenario_pnl[i]
```

- Every held instrument must be shocked by the scenario; a held instrument
  with no shock fails. Instrument contributions sum to the portfolio P&L.
  Zero shock gives zero P&L; a short exposure reverses a linear shock.
- Factor shocks and silent proxies are out of scope.
- Scenario instruments not held by the book are retained with zero exposure
  and zero contribution.
- **Artifacts:** `stress_scenario_catalog.json` (resolved view),
  `stress_test_results.csv`, `stress_contributions.csv` (frozen columns).

The resolved catalog is a summary of scenario identities, dates, and shock
counts; it omits the full shock vectors and cannot be reloaded as an authoring
catalog. Keep the input catalog to reproduce scenarios. Instrument shocks used
in the run are also present in `stress_contributions.csv`.

## Tests

Source: [`tail_risk.py`](../../src/historical_asset_risk/tail_risk.py),
[`tail_analytics.py`](../../src/historical_asset_risk/tail_analytics.py),
[`stress.py`](../../src/historical_asset_risk/stress.py), and the column
contracts in [`contracts.py`](../../src/historical_asset_risk/contracts.py).

`tests/test_tail_risk.py`, `tests/test_stress.py`,
`tests/test_tail_analytics_cli.py`, `tests/test_tail_analytics_freeze.py`:
hand-calculated
VaR / fractionally weighted ES on small ordered samples; constant, all-gain,
and single-outlier fixtures; confidence-level monotonicity; `ES >= VaR`;
normal formulas against an independent derivation; next-session trailing
alignment; zero-shock and short-exposure stress; scenario content-hash
rejection of mutated content; frozen tail-analytics column contracts.
