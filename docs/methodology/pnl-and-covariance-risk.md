# Portfolio P&L and simple-return covariance risk

The CLI composes the public pure calculation functions with a validated book
and the `simple_returns` matrix. Portfolio CSV artifacts are written only when
a book is present; the descriptive `simple_returns.csv` contract is unchanged.
Source review: `0.3.0`, 2026-11-29.

## Aligned simple returns

`align_portfolio_simple_returns` maps the provider return columns to canonical
`instrument_id` through the registry, restricts to the held book, and records
each return's explicit interval (`period_start`, `period_end`) recovered from
the adjusted-price session index.

- **Fails on** a held instrument with no return column, a duplicate provider
  mapping, or a required id absent from the registry.
- Extra market tickers not held by the book are ignored.
- The direct alignment function requires non-empty held ids, unique ascending
  return dates, finite held returns, and a preceding price-index entry for
  every return. It recovers intervals from that index; it does not itself
  verify that those entries are consecutive market sessions. The CLI owns
  that calendar check.
- **Artifact:** `portfolio_aligned_simple_returns.csv` (long form).

## Hypothetical historical P&L

For as-of currency exposures `x_t` and a historical simple-return vector `r_s`
aligned by `instrument_id`:

```
hypothetical_pnl[s | t]  = transpose(x_t) * r_s
hypothetical_loss[s | t] = -hypothetical_pnl[s | t]
```

- **Units:** base currency. **Sign:** loss positive.
- Exposures are frozen at `t`; the return scenario spans historical interval
  `s`. This is current-portfolio historical simulation, never labeled realized
  performance. Cash has zero market return and is not in the P&L vector.
- The direct `hypothetical_pnl` function can produce all-zero market P&L for
  an empty exposure mapping and a return matrix with no instrument columns.
  The CLI's snapshot validation requires a position, so cash-only CLI books
  are not supported.
- **Artifact:** `hypothetical_portfolio_pnl.csv` (frozen columns).

## Proxy realized P&L and realization identity

Given an ordered history of dated snapshots
(`--positions-history-path` / `--cash-history-path`):

```
proxy_realized_pnl[t + 1] = transpose(x_t) * simple_return[t + 1]
```

where `t + 1` is the next valid session on the declared calendar. Snapshots
whose target return is outside the sample, reached across a session gap, or
missing a held instrument's return are reported with a non-`realized`
`outcome_status` and a null P&L rather than dropped. A snapshot on the
calendar's last supported session has no resolvable `t + 1`; it is reported as
`missing_target_return` with an empty `target_period_end`.

Two statuses arise only when `proxy_realized_pnl` is called directly, because
a CLI run rejects their cause up front. `target_return_spans_session_gap`: the
CLI fails price dates that skip a session. `missing_instrument_return`: the CLI
validates every history snapshot against the selected tickers, so an
instrument the history holds but the run does not price fails the run with the
instrument named.

The direct function sorts history by date, rejects duplicate dates, requires
a single `portfolio_id` and matching `market_calendar_id`, and uses the
supplied `next_session` callback. `ProxyExposureSnapshot` defensively freezes
its exposure mapping on construction. Its reduced snapshots do not carry
timestamps or base currency; direct callers outside the CLI must validate
those upstream, whereas the CLI checks every history snapshot's after-close
timestamps, `portfolio_id`, `base_currency`, `market_calendar_id`, and
`market_timezone` against the primary book. See
[the portfolio boundary](portfolio-contract.md#exposure-history-boundary).

- Adjusted total returns omit intraday position changes, fees, taxes,
  financing, and separately reconciled corporate-action cash flows. This is an
  educational outcome, not accounting P&L.
- Each row is also a **realization record**: portfolio, exposure snapshot,
  calendar, exact target interval, units, loss sign, data snapshot, and
  `calculation_version`. A downstream forecasting engine joins its own
  predictions to these rows; HARE does not generate forecasts or run
  Kupiec / Christoffersen / pinball tests.
- In CLI outputs, `data_snapshot_id` hashes provider/source, realized date
  bounds, observation count, instrument order, and the aligned price-content
  hash. `compute_data_snapshot_id` does not calculate the price hash itself;
  a direct caller must supply it. The realization calculation version is
  `historical-asset-risk/proxy-realization@1`. These metadata do not turn
  proxy P&L into a complete accounting record.
- **Artifacts:** `proxy_realized_portfolio_pnl.csv`, `risk_realizations.csv`
  (frozen columns).

## Simple-return covariance and companions

`sample_simple_return_covariance` defaults to sample covariance (`ddof = 1`) of the
aligned simple-return matrix. It is a **distinct artifact** from the
descriptive log-return `covariance_matrix.csv`: different schema id, different units
(`daily_simple_return_squared`).

The CLI uses `ddof = 1`; direct callers may override its keyword parameter.
The covariance calculation requires at least `ddof + 1` observations and
finite values with unique instrument columns.

- Sibling `simple_return_correlation` on the same sample; undefined for a
  constant series (fails rather than emitting NaN).
- `simple_return_summary`: count, mean, std, min, max per instrument.
- `compound_simple_returns`: `product(1 + r) - 1` over an explicit session
  range, inclusive of both endpoints - the multi-session shock helper the
  stress layer uses. When `start` or `end` is supplied, that exact endpoint
  must exist in the return index (and `start <= end`), and an optional
  `calendar` verifies that every intervening session is present without gaps.
- No shrinkage, EWMA, GARCH, or DCC. Sigma is never annualized or projected
  silently. A singular / ill-conditioned matrix is flagged, not repaired.
- **Artifacts:** `portfolio_simple_return_covariance.csv`,
  `portfolio_simple_return_correlation.csv`, `simple_return_summary.csv`.

## Portfolio risk aggregation (Euler contributions)

For return weights `w_t`, currency exposures `x_t`, and aligned simple-return
covariance `Sigma_t`:

```
portfolio_return_variance    = transpose(w_t) * Sigma_t * w_t
portfolio_return_volatility  = sqrt(portfolio_return_variance)
portfolio_currency_variance  = transpose(x_t) * Sigma_t * x_t
portfolio_currency_volatility = sqrt(portfolio_currency_variance)
```

For positive portfolio volatility:

```
portfolio_covariance_vector = Sigma_t * w_t
marginal_volatility[i]      = portfolio_covariance_vector[i] / portfolio_volatility
component_volatility[i]     = w[i] * marginal_volatility[i]
percentage_component[i]     = component_volatility[i] / portfolio_volatility
```

- `Sigma_t * w_t` is the covariance of each instrument return with the
  portfolio return, not "marginal variance"; the gradient of portfolio
  variance is `2 * Sigma_t * w_t`.
- Component contributions sum to portfolio volatility; percentage
  contributions sum to one when volatility is positive.
- **Negative component contributions are valid for hedges and are never
  clipped.**
- A zero-volatility portfolio uses an explicit policy: marginal, component,
  and percentage contributions are set to zero and never divide. Variance
  within `1e-12 * |v|' |Sigma| |v|` of zero (or `0` when that scale is zero)
  counts as zero: rounding leaves a perfect hedge on a singular Sigma a few
  ulps either side of zero, while exact non-zero variance at small NAV or
  weight scale is preserved rather than clamped by an unscaled floor. Only
  variance more negative than that tolerance is rejected as not positive
  semidefinite.
- Sigma must be symmetric and positive semidefinite as a matrix, not only in
  the book's direction: `Sigma * w` is the volatility gradient only for a
  symmetric Sigma. Asymmetry beyond `1e-12 * max|Sigma|`, or a smallest
  eigenvalue below minus that tolerance times the dimension, is rejected. A
  singular sample covariance stays within it.
- `observations_per_year` must be a positive integer, as for the descriptive
  volatility estimators.
- Annualized volatility is a labeled square-root-of-time approximation.
- Gross concentration summary: gross weight, Herfindahl, effective names. No
  optimizer. With `g = sum(abs(w))`, the Herfindahl measure is
  `sum((abs(w[i]) / g)^2)` and effective names is its reciprocal; both are
  zero when `g` is zero. Cash is outside this instrument concentration vector.
- The direct risk function aligns weights/exposures to exactly the covariance
  ids and checks finite inputs. It does not establish
  `currency_exposure[i] = portfolio_value * weight[i]`; the CLI obtains both
  vectors from the same valuation to ensure that relationship.
- **Artifacts:** `portfolio_risk_summary.csv`,
  `portfolio_risk_contributions.csv`, `portfolio_concentration_summary.csv`.

## Tests

Source: [`pnl.py`](../../src/historical_asset_risk/pnl.py),
[`portfolio_risk.py`](../../src/historical_asset_risk/portfolio_risk.py),
[`portfolio_analytics.py`](../../src/historical_asset_risk/portfolio_analytics.py),
and the column contracts in
[`contracts.py`](../../src/historical_asset_risk/contracts.py).

`tests/test_pnl.py`, `tests/test_portfolio_risk.py`,
`tests/test_portfolio_analytics_cli.py`,
`tests/test_portfolio_analytics_freeze.py`: hand-calculated
one- and two-asset P&L / Sigma / volatility / Euler; long/short with a negative
hedge; cash-only; perfect +/-1 correlation and singular Sigma; zero-volatility
no-division; missing held instrument fails while extra tickers are ignored;
instrument reordering leaves totals unchanged; next-session proxy alignment;
frozen consumer and portfolio-analytics column contracts.
