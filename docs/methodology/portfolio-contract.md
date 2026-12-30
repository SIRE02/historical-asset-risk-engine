# Portfolio contract, valuation, and exposure

Defines exactly what a portfolio is before any P&L or risk calculation.
One immutable snapshot is processed at a time; a collection
of snapshots (P&L and tail-risk histories) reuses this same row schema.
Source review: `0.3.0`, 2026-11-29.

## Input contracts

A versioned instrument registry, position rows, and exactly one explicit cash
record per snapshot. Every held instrument uses the portfolio calendar,
timezone, and base currency (no FX conversion in the initial release); registry
rows the snapshot does not hold need only unique identifiers. Valuation prices
are a separately named as-of market price - never a silently substituted
adjusted close. Cash is an explicit signed base-currency amount; zero cash is
a valid explicit record.

The engine rejects missing / non-finite quantities and prices, zero
quantities, non-positive prices, mixed currencies / calendars / timezones,
timestamps inconsistent with the session, unknown instrument ids, duplicate
identifiers within a snapshot, and unsupported
instrument types (including leveraged or inverse ETFs).

At least one position and a non-empty registry are required. A cash-only
snapshot cannot be loaded through this validation path. Eligibility is checked
from declared registry metadata, not independently verified against a market
reference database. Cash may be positive, negative, or zero.

The built-in calendar supports only `XNYS`, `America/New_York`, years
1990-2035, version `xnys-1990-2035.2`. It defines session dates, holidays,
special closures, regular closes (`16:00 America/New_York`), and scheduled
early closes (`13:00 America/New_York` on the day after Thanksgiving, July 3
when open, and Christmas Eve when open). Timestamps must be timezone-aware,
have the market's UTC offset, fall on the snapshot's local session date,
occur at or after the session close, and have valuation time no later than
`as_of_timestamp`. Pre-close snapshots and pre-close valuation prices are
rejected.

A portfolio run also requires the aligned adjusted-price dates to be
consecutive sessions on the portfolio calendar. A price on a non-session, or a
session missing from every instrument, fails the run: the return across that
hole would cover more than one session but be treated as one day.

## Valuation and exposure

```
position_value[i]        = quantity[i] * valuation_price[i]
net_instrument_exposure  = sum(position_value[i])
gross_exposure           = sum(abs(position_value[i]))
portfolio_value          = cash + net_instrument_exposure
```

For strictly positive portfolio value:

```
weight[i]            = position_value[i] / portfolio_value
gross_exposure_ratio = gross_exposure / portfolio_value
net_exposure_ratio   = net_instrument_exposure / portfolio_value
```

Currency-exposure summaries may be reported for any finite portfolio value;
weight-, return-, and volatility-based calculations fail explicitly for
non-positive value rather than dividing by an unstable denominator.

## Snapshot identity

After validation the engine derives a deterministic `exposure_snapshot_id`
from the schema version and canonical normalized content. Reordering
instruments does not change it; changing material content does. Scaling
quantities and cash by the same positive factor scales currency values by that
factor and leaves weights and ratios unchanged.

The id includes timestamps, source labels, calendar version, and contract
versions as well as economic exposures. It is not an identity of quantities
alone. The CLI refuses a different derived exposure id in an output folder
whose existing manifest identifies a portfolio run. This is a local overwrite
guard, not a global registry preventing reuse of a supplied
`portfolio_snapshot_id` across folders or history files.

## Exposure-history boundary

History CSVs use the same position/cash columns. The CLI groups by
`portfolio_snapshot_id`, validates each group with exactly one matching cash
row against the selected market tickers, rejects cash groups without
positions, and sorts snapshots by `as_of_date`. Proxy P&L then rejects
duplicate dates.

Each group is validated individually (including the after-close timestamp
cutoff) and checked against the primary book's `portfolio_id`,
`base_currency`, `market_calendar_id`, and `market_timezone`, so unrelated
books or currencies cannot be commingled under `units="base_currency"`.
Reduced `ProxyExposureSnapshot` objects defensively freeze their exposure
mapping, and lower-level P&L / trailing functions still enforce a single
`portfolio_id` and matching `market_calendar_id`; however, direct callers
constructing `ProxyExposureSnapshot` outside the CLI omit timestamps and
base currency and remain responsible for validating those upstream. See
[P&L](pnl-and-covariance-risk.md) and [trailing risk](tail-risk-and-stress.md).

## Outputs

`validated_instruments.csv`, `validated_positions.csv`,
`portfolio_valuation.csv`, `portfolio_exposure_summary.csv`, plus portfolio
sections in the data-quality report and run manifest.

In `data_quality_report.json`, `portfolio.missing_market_data_instruments` and
`portfolio.validation_exceptions` are always empty lists (`[]`) on a completed
run: missing market data for a held ticker or any portfolio validation failure
aborts the run before outputs are written. Both keys are retained for schema
compatibility.

## Tests

Source: [`contracts.py`](../../src/historical_asset_risk/contracts.py),
[`portfolio.py`](../../src/historical_asset_risk/portfolio.py),
[`market_calendar.py`](../../src/historical_asset_risk/market_calendar.py),
[`artifacts.py`](../../src/historical_asset_risk/artifacts.py), and
[`cli.py`](../../src/historical_asset_risk/cli.py).

`tests/test_portfolio.py`, `tests/test_portfolio_cli.py`,
`tests/test_artifacts.py`: hand-calculated long-only and long/short books,
reconciliation invariants, identity stability, scaling invariance,
non-positive-NAV failure, session gaps, and specific validation failures.
These tests do not establish an enforced after-close cutoff or global
snapshot-id uniqueness.
