# Descriptive asset-risk statistics

These operate on the validated adjusted-price matrix and use daily **log**
returns unless noted. The calculation functions are on the public API; the
CLI writes their CSV artifacts. Source review: `0.3.0`, 2026-11-29.

## Price acquisition and cleaning

The CLI uses Yahoo's `Adj Close` (`auto_adjust=False`, sequential requests)
or a local long-form CSV with `date`, `ticker`, and `adjusted_close`
(duplicate canonical column headers are rejected). It never
falls back to raw close or another provider. Requested dates satisfy
`start_date <= date < end_date`; requested tickers are trimmed and uppercased.

The shared loader discards invalid dates and out-of-range/unrequested records.
An in-range requested record with a time of day other than midnight fails.
Missing, nonnumeric, non-positive, and infinite prices are treated as missing.
For each date/ticker it keeps the last valid source row when one exists;
otherwise it keeps the last unusable row. Quality counts record removal and
alignment, with some counts taken after deduplication rather than over every
original record. No forward filling is performed.

In `data_quality_report.json`, the market-data quality counts use distinct
scopes that remain frozen for `v0.1.1` compatibility:

- Top-level `missing_adjusted_close_values` counts only source-null
  `adjusted_close` values on deduplicated in-range requested rows (separate from
  `invalid_price_values_removed`, which counts nonnumeric, non-positive, and
  infinite values on those same rows).
- Per-instrument `missing_values_before_alignment` counts every date in the
  pre-alignment union index without a usable price for that ticker, combining
  source-nulls, invalid prices, and dates absent from that ticker's records.
- Per-instrument `rows_after_date_filter` counts rows remaining after ticker
  filtering, date-range filtering, and deduplication.
- `returned_instruments` always equals `requested_instruments` sorted
  alphabetically on any written report, because the loader fails before writing
  outputs if any requested ticker has no usable price.

Only dates with a usable price for every requested ticker remain. A missing
ticker or fewer than `rolling_min_observations + 1` common prices fails.
Removing an incomplete leading or trailing date can succeed; removing an
interior provider observation date between retained dates fails. The loader
does not identify an expected session absent from every ticker; portfolio CLI
runs add that check against the portfolio calendar.

Yahoo runs save `acquired_adjusted_prices.csv`, the normalized pre-alignment
records, for explicit CSV reuse. `CSVProvider` uses pandas' default float
parser, whereas `load_artifact` uses round-trip precision: re-ingesting a
saved acquisition as provider input can change a last-bit price and its hash.
Provider/source identity also contributes to the data snapshot id, so changing
providers is not expected to preserve that id.

- **Source:** [`providers.py`](../../src/historical_asset_risk/providers.py),
  [`data_loader.py`](../../src/historical_asset_risk/data_loader.py).
- **Artifacts:** `adjusted_prices.csv`, `data_quality_report.json`,
  `run_manifest.json`; Yahoo also writes `acquired_adjusted_prices.csv`.

## Returns

```
simple_return(t) = P(t) / P(t - 1) - 1
log_return(t)    = log(P(t) / P(t - 1))
```

Simple and log returns are kept as separate, visibly named artifacts, indexed
by interval end date. Units are decimal returns, not percentage points. The
direct functions reject empty prices, unordered/repeated dates, non-positive
prices, and infinities. Missing values produce missing returns, and rows with
any missing return are dropped; an empty result fails. These functions do not
run provider cleaning or session-gap checks themselves. The CLI supplies the
validated complete-case prices described above; portfolio runs additionally
use the calendar rules in [`portfolio-contract.md`](portfolio-contract.md).

- **Artifacts:** `simple_returns.csv`, `log_returns.csv` (frozen consumer
  files), `return_summary.csv`.

## Volatility

Sample standard deviation of daily log returns (`ddof = 1`), and its
square-root-of-time annualization:

```
annualized_volatility = daily_volatility * sqrt(observations_per_year)
```

Rolling volatility is annualized by the same factor, trailing and inclusive
of the current observation. It is `NaN` until `rolling_min_observations`.
Defaults are 252 observations per year and a 21-observation rolling window;
the minimum defaults to the full window and must satisfy
`2 <= rolling_min_observations <= rolling_window`. A smaller minimum permits
partial initial windows. Annualization is an approximation, not a forecast.

- **Artifacts:** `volatility_summary.csv`, `rolling_volatility.csv` (+ chart).

## Dependence

Pearson correlation and sample covariance (`ddof = 1`) of daily log returns;
rolling variants use centered window deviations with the same trailing
window/minimum policy as volatility.
Covariance units are daily log return squared; correlation is dimensionless.
The functions require at least two assets, replace infinities with missing
values, and use complete-case returns; static estimates require two rows.
Correlation is `NaN` for a constant series. The CLI reports the highest and
lowest available unique off-diagonal pairs; if none exist it fails. This
differs from portfolio simple-return correlation, which rejects a constant
held series explicitly.

- **Artifacts:** `correlation_matrix.csv`, `covariance_matrix.csv`,
  `rolling_correlation.csv`, `rolling_covariance.csv` (+ heatmap). The
  log-return covariance is descriptive and is **not** reused as the
  simple-return P&L covariance.

## Distribution statistics

On daily log returns: arithmetic mean, median, min, max; configurable
empirical quantiles with an explicit interpolation method (labeled with
round-trip float precision so distinct probabilities never collide);
scale-invariant bias-corrected sample skewness (>= 3 observations) and excess
kurtosis (>= 4 observations); downside deviation with an explicit target and
`all_non_missing_observations` denominator. The combined summary requires at
least four non-missing returns per instrument, even though skewness alone
needs only three.

```
downside_deviation = sqrt(sum(min(log_return - target, 0)^2) / n)
```

The target defaults to zero daily log return; downside deviation is not
annualized. Default quantiles are `0.05, 0.25, 0.75, 0.95` with `linear`
interpolation. Supported alternatives are `lower`, `higher`, `midpoint`, and
`nearest`. These descriptive quantiles do not define portfolio VaR.

- **Artifacts:** `return_summary.csv`, plus two charts built from the same
  daily log returns, each standardized to mean 0 and standard deviation 1
  (`ddof = 1`). Panel titles show the `return_summary.csv` value.
  - `return_kurtosis.png` draws each asset's density (a Gaussian kernel density
    with an outlier-robust bandwidth) over a normal curve. The curves share a
    mean and spread, so they differ only in shape: a taller peak and heavier
    tails show excess kurtosis.
  - `return_skewness.png` plots, on a log axis, the share of days that fell by
    at least `x` standard deviations against the share that rose by at least
    `x`, with the normal curve as reference. Equal curves mean no skew;
    negative skew puts the down curve above the up curve.

  Both are descriptive, not a fit or a normality test.

## Tests

Source: [`returns.py`](../../src/historical_asset_risk/returns.py),
[`risk_metrics.py`](../../src/historical_asset_risk/risk_metrics.py),
[`correlation.py`](../../src/historical_asset_risk/correlation.py),
[`estimation.py`](../../src/historical_asset_risk/estimation.py),
[`visualizations.py`](../../src/historical_asset_risk/visualizations.py).

`tests/test_metrics.py`, `tests/test_dependence.py`, `tests/test_data_loader.py`,
`tests/test_providers.py`, `tests/test_visualizations.py`:
known-value returns and volatility reconciliation, rolling-window boundaries,
correlation invariants, constant-series behavior, insufficient-sample failures,
gap-spanning return rejection.
