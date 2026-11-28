# Historical Asset Risk Engine

A Python CLI and reusable package for reproducible historical market-risk
analysis. It validates adjusted daily prices for two or more assets, calculates
returns and risk statistics, and writes tables, charts, quality evidence, and
source lineage. Given an explicit instrument, position, and cash book it also
values the portfolio and measures its risk: hypothetical and proxy realized
P&L, simple-return covariance with Euler contributions, historical and normal
Value at Risk / Expected Shortfall, and named stress scenarios.

Results describe a historical sample. They are not forecasts or investment
advice. The engine does not forecast, optimize, trade, or run risk-model
coverage tests.

## Capabilities

- Yahoo Finance and local CSV market-data providers
- Simple and logarithmic returns; distribution summaries; daily and annualized
  volatility
- Multi-asset covariance and Pearson correlation, plus trailing versions
- Optional portfolio valuation, weights, and exposure measures
- Portfolio P&L: hypothetical historical simulation and proxy realized P&L with
  a versioned realization identity
- Simple-return covariance risk with Euler marginal, component, and percentage
  contributions
- Historical and normal-parametric VaR and Expected Shortfall in return and
  currency terms, with an optional trailing book series
- Named historical or hypothetical stress scenarios, hash-verified and carrying
  no probability
- Data-quality reports and reproducible run manifests
- CLI and importable Python APIs

```text
adjusted prices -> validation and alignment -> returns -> descriptive risk estimates
optional book   -> valuation -> P&L -> simple-return covariance -> VaR / ES / stress
                                             |
                                             v
                         tables, charts, quality report, manifest
```

Adjusted prices prevent splits and cash distributions from appearing as ordinary
market gains or losses. Cross-asset statistics use one complete set of common
dates.

## Installation

Python 3.12 or later is required.

```powershell
conda env create -f environment.yml
conda activate historical-asset-risk-engine
python -m pip install --no-deps --no-build-isolation -e .
```

To update an existing environment:

```powershell
conda env update -n historical-asset-risk-engine -f environment.yml --prune
conda activate historical-asset-risk-engine
python -m pip install --no-deps --no-build-isolation -e .
```

`environment.yml` installs the exact Python resolution in `requirements.lock`.
CI installs the same `requirements.lock` and the package the same way, so the
documented setup is continuously tested.

## Quick start

Run the four-asset Yahoo Finance example:

```powershell
historical-asset-risk --config config.example.toml
```

It analyzes `SPY`, `QQQ`, `TLT`, and `GLD` over their full common history
(complete-case alignment starts at `GLD`'s November 2004 inception) through
2024, with a 63-session rolling window. It values a four-instrument long/short
book (long SPY and QQQ, short TLT, long GLD), runs 99% one-day VaR/ES plus a
three-scenario stress catalog, and writes to `outputs/example/`. This run
requires network access.
`examples/data/` is safe to commit; the ignored root `data/` directory is
reserved for private or licensed user data.

For an offline end-to-end run with no network, use the bundled synthetic
examples instead:

```powershell
historical-asset-risk --config examples/config.long_short.toml
historical-asset-risk --config examples/config.long_only.toml
```

Run a Yahoo Finance analysis:

```powershell
historical-asset-risk --tickers SPY QQQ TLT GLD --start-date 2021-01-01 --end-date 2025-01-01 --rolling-window 21
```

Yahoo requires internet access. `end_date` is exclusive, so the example excludes
January 1, 2025. Results go to `outputs/` unless `--output-dir` is supplied.

Use `historical-asset-risk --help` for all CLI options.

## Configuration

Configuration may be TOML or JSON. Either format may place options at top level
or inside an `[analysis]` / `analysis` table, but not mixed together. `start_date`
and `end_date` require strict `YYYY-MM-DD` strings (or native TOML `date`
values).

```toml
[analysis]
provider = "yahoo"                     # or "csv" with csv_path
tickers = ["SPY", "QQQ", "TLT", "GLD"]
start_date = "2021-01-01"
end_date = "2025-01-01"                # exclusive
rolling_window = 21
rolling_min_observations = 21          # defaults to rolling_window
observations_per_year = 252
quantiles = [0.05, 0.25, 0.75, 0.95]
quantile_method = "linear"
downside_target = 0.0
output_dir = "outputs"

# Optional portfolio book. Supplying all three enables valuation,
# P&L and covariance risk, and tail risk.
# instrument_registry_path = "examples/data/instrument_registry.csv"
# positions_path = "examples/data/positions.csv"
# cash_path = "examples/data/cash.csv"

# Optional ordered snapshot history -> proxy realized P&L, realization records,
# and a trailing tail-risk series.
# positions_history_path = "..."
# cash_history_path = "..."

# Tail-risk knobs.
# tail_risk_confidence_level = 0.95    # 0.5 < alpha < 1
# tail_risk_window = 252               # trailing series only; omit for all prior intervals
# stress_catalog_path = "examples/stress_catalog.example.json"
```

`config.example.toml` is a complete portfolio-plus-tail-risk configuration.

```powershell
historical-asset-risk --config analysis.toml
```

Precedence is command line, then configuration file, then built-in defaults.

Relative paths written in a configuration file (`csv_path`, `output_dir`, the
portfolio and history paths, `stress_catalog_path`) resolve against that
file's folder, so a configuration means the same thing from any working
directory. Paths given as command-line flags resolve against the directory the
command runs in.

## Market-data inputs

### Yahoo Finance

Yahoo is the default provider. The adapter uses `yfinance` with
`auto_adjust=False`, explicitly selects `Adj Close`, and never substitutes raw
closing prices. Requested tickers are downloaded sequentially to avoid races in
`yfinance`'s shared SQLite cache; this affects acquisition speed, not the returned
price definition or downstream calculations.

If Yahoo reports `database is locked`, close other Python processes using
`yfinance`, remove its local cache, and retry:

```powershell
python -c "import yfinance as yf; print(yf.cache.get_cache_location())"
# Remove the printed cache directory only after checking the path.
```

A successful Yahoo run also writes `acquired_adjusted_prices.csv`: normalized,
requested, in-range records after duplicate and price-value handling but before
complete-case alignment. Missing observations remain visible for inspection and
CSV-provider reuse. There is no automatic fallback to a file or cache.

### Local CSV

```powershell
historical-asset-risk --provider csv --csv-path examples/data/adjusted_prices.csv --tickers SPY QQQ TLT GLD --start-date 2024-01-01 --end-date 2024-02-01 --rolling-window 3
```

The CSV must be in long form. Additional columns are ignored.

| Column | Requirement |
| --- | --- |
| `date` | Parseable session date satisfying `start_date <= date < end_date`; no time of day |
| `ticker` | Symbol; trimmed and normalized to uppercase |
| `adjusted_close` | Finite numeric adjusted close greater than zero |

Do not place raw closes in `adjusted_close`; the engine cannot reconstruct
provider-specific split or distribution adjustments.

### Validation and alignment

- Yahoo and CSV records use the same normalization and validation.
- Prices are end-of-day observations keyed by session date. A row carrying a
  time of day (other than midnight) fails the run rather than being truncated
  to its date, so intraday data cannot pass as daily returns.
- Missing, nonnumeric, zero, and negative prices are never filled.
- Duplicate date/ticker rows keep the last valid source row and are disclosed.
  A missing or invalid duplicate never replaces a valid price.
- A date is retained only when every requested asset has a valid price.
- Prices are never forward-filled.
- The run fails if alignment would create a return spanning an intervening
  provider observation date.
- Portfolio runs also fail unless the aligned price dates are consecutive
  sessions on the portfolio calendar. This catches a session missing from
  every ticker, which leaves no provider date to compare against. Returns-only
  runs have no calendar and get only the provider-date check.
- Rolling analysis requires at least `rolling_min_observations + 1` aligned prices.
- The combined return summary requires at least four non-missing log returns per
  asset.

Complete-case alignment gives every asset pair a consistent sample, but it may
shorten history and introduce selection effects. The quality report records the
reduction.

## Outputs

| Purpose | Files |
| --- | --- |
| Validated prices | `adjusted_prices.csv` |
| Returns | `simple_returns.csv`, `log_returns.csv`, `return_summary.csv`, `return_kurtosis.png`, `return_skewness.png` |
| Volatility | `volatility_summary.csv`, `rolling_volatility.csv`, `rolling_volatility.png` |
| Dependence | `covariance_matrix.csv`, `rolling_covariance.csv`, `correlation_matrix.csv`, `rolling_correlation.csv`, `correlation_heatmap.png` |
| Reproducibility | `data_quality_report.json`, `run_manifest.json` |

Yahoo runs add `acquired_adjusted_prices.csv`. Portfolio runs add:

- `validated_instruments.csv`
- `validated_positions.csv`
- `portfolio_valuation.csv`
- `portfolio_exposure_summary.csv`

Portfolio runs also emit the book P&L and covariance-risk layer:

- `portfolio_aligned_simple_returns.csv` — held-book simple returns aligned by
  `instrument_id` with explicit intervals
- `hypothetical_portfolio_pnl.csv` — current-book historical simulation P&L and
  loss (`loss = -pnl`) over each return interval
- `portfolio_simple_return_covariance.csv`,
  `portfolio_simple_return_correlation.csv`,
  `simple_return_summary.csv` — sample simple-return covariance risk inputs,
  distinct in schema id and units from the log-return `covariance_matrix.csv`
- `portfolio_risk_summary.csv` — return- and currency-space variance and
  volatility from `w' Sigma w` / `x' Sigma x`, with a labeled
  square-root-of-time annualized volatility
- `portfolio_risk_contributions.csv` — Euler marginal, component, and percentage
  volatility contributions; negative hedge contributions are kept, not clipped
- `portfolio_concentration_summary.csv` — gross weight, Herfindahl, effective
  names

Passing `--positions-history-path` and `--cash-history-path` (an ordered
collection of dated book snapshots, same row schema) additionally writes
`proxy_realized_portfolio_pnl.csv` and the versioned `risk_realizations.csv`
identity that a downstream forecasting engine can join its own predictions to.
The engine does not generate forecasts or run coverage tests.

Portfolio runs also measure the tail of that released loss sample:

- `portfolio_value_at_risk.csv` — canonical historical VaR
  `L_(ceil(n * alpha))`, in return and currency dimensions, never floored at
  zero. The descriptive `--quantile-method` never redefines this.
- `portfolio_expected_shortfall.csv` plus
  `portfolio_expected_shortfall_tail_weights.csv` — exact finite-sample ES with
  the audit weights that produce it
- `tail_risk_comparison.csv` — historical VaR/ES beside the mean-included and
  zero-mean Gaussian benchmarks (a comparison, not a normality claim)
- `trailing_portfolio_tail_risk.csv` — with an exposure history, VaR/ES rebuilt
  at each `as_of_date` from that day's snapshot; a risk report, not a forecast

Set `--tail-risk-confidence-level` (default 0.95) and `--tail-risk-window`.
The headline VaR/ES always use the full aligned sample, which can include dates
after the book's `as_of_date`: they describe today's book replayed over the
whole sample, not risk known on that date. The window shortens only the
trailing series, which uses intervals ending no later than each snapshot's
`as_of_date`.
Passing `--stress-catalog-path` (a hash-verified scenario catalog JSON) applies
named `instrument_id` simple-return shocks to the current book and writes
`stress_scenario_catalog.json`, `stress_test_results.csv`, and
`stress_contributions.csv`. Scenarios carry no probability.

## Example results

These figures come directly from `historical-asset-risk --config config.example.toml`:
`SPY` / `QQQ` / `TLT` / `GLD` over 5,062 complete-case daily log returns (5,063
aligned trading sessions from November 18, 2004 through December 31, 2024), a
63-session trailing window, sample standard deviation (`ddof=1`), and
square-root-of-time annualization with 252 observations per year. Every run
writes its own `rolling_volatility.png` and `correlation_heatmap.png`. Results
are historical descriptions, not forecasts.

![Rolling annualized volatility for SPY, QQQ, TLT, and GLD](assets/readme/rolling_volatility.png)

![Pearson correlation heatmap for SPY, QQQ, TLT, and GLD daily log returns](assets/readme/correlation_heatmap.png)

## Statistical conventions

The descriptive estimators below use daily log returns. Portfolio P&L,
simple-return covariance, and tail risk use daily simple returns because
currency P&L aggregates linearly as `exposure * simple_return`; those
conventions are documented under [`docs/methodology/`](docs/methodology/README.md).

| Metric | Convention |
| --- | --- |
| Simple return | `P(t) / P(t-1) - 1` |
| Log return | `log(P(t) / P(t-1))` |
| Basic summary | Sample mean, median, minimum, maximum, and standard deviation with `ddof=1` |
| Quantiles | Configurable; defaults are 5%, 25%, 75%, and 95% with `linear` interpolation |
| Skewness | Bias-corrected Fisher-Pearson sample skewness |
| Excess kurtosis | Bias-corrected Fisher excess kurtosis |
| Downside deviation | `sqrt(sum(min(r - target, 0)^2) / n)` over all non-missing observations; not annualized |
| Daily volatility | Sample standard deviation with `ddof=1` |
| Annualized volatility | Daily volatility times `sqrt(observations_per_year)` |
| Covariance | Daily complete-case sample covariance with `ddof=1`; not annualized |
| Correlation | Complete-case sample-centered Pearson correlation |
| Rolling estimates | Corresponding estimator over a trailing window that includes the current observation |

`observations_per_year` defaults to 252 and affects only volatility annualization.
Square-root-of-time scaling is a baseline approximation. The daily log-return
downside target defaults to zero; its denominator includes all non-missing
observations, not only shortfalls. Correlation is undefined for a constant series
and does not establish causation.

`rolling_min_observations` defaults to `rolling_window`, leaving the first
`window - 1` estimates empty. A smaller minimum permits incomplete trailing
windows; it must be at least two and cannot exceed the window. Rolling covariance
and correlation CSVs use `(date, ticker)` row keys and one column per paired
ticker. The manifest records all conventions in machine-readable form.

## Optional portfolio valuation

Portfolio valuation is enabled only when the instrument registry, positions file,
and cash file are all supplied.

`adjusted_close` is a historical adjusted series for returns. `valuation_price` is
a point-in-time price for a signed quantity. The engine never substitutes one for
the other.

```text
position value          = signed quantity * valuation price
long exposure           = sum of positive position values
short exposure          = sum of negative position values
gross exposure          = sum of absolute position values
net instrument exposure = sum of signed position values
portfolio value         = cash + net instrument exposure
```

Weights and ratios divide by calculated portfolio value. A zero or negative value
fails explicitly. Use `calculate_currency_valuation` when only currency values are
needed.

### Input contracts

Runnable synthetic inputs are in `examples/data/`.

| File | Required columns |
| --- | --- |
| Instrument registry | `instrument_id`, `provider_ticker`, `listing_venue`, `instrument_type`, `price_currency`, `market_calendar_id`, `market_timezone`, `adjusted_return_series_id`, `return_adjustment_basis` |
| Positions | `portfolio_snapshot_id`, `portfolio_id`, `as_of_date`, `instrument_id`, `quantity`, `valuation_price`, `valuation_price_timestamp`, `valuation_price_source`; optional `source_row_id` |
| Cash | `portfolio_snapshot_id`, `portfolio_id`, `as_of_date`, `as_of_timestamp`, `base_currency`, `market_calendar_id`, `market_timezone`, `cash_amount`, `cash_source` |

Unknown columns are rejected. Additional rules:

- `instrument_type` is `equity` or `standard_etf`; `standard_etf` asserts that the
  fund is neither leveraged nor inverse.
- Canonical IDs, provider tickers, and adjusted-return-series IDs stay separate
  for reconciliation and lineage.
- `source_row_id` is unique when present.
- Quantities are finite, signed, and non-zero; valuation prices are finite and
  strictly positive.
- Duplicate snapshot/instrument positions are rejected, not aggregated.
- Exactly one cash row is required, including when cash is zero.
- Cash is signed. The engine does not infer short-sale proceeds, financing,
  interest, margin, or borrow costs.

### Portfolio validation

- Every held instrument exists in the registry. When a market-data universe is
  supplied, every held provider ticker must also be selected.
- Registry identifiers and position source-row identifiers are unique.
- Held instruments share the portfolio base currency, calendar, and timezone,
  and have a supported type. Registry rows a snapshot does not hold are checked
  only for unique identifiers, so one registry can serve several books.
- The built-in `XNYS` calendar covers 1990–2035 and requires
  `America/New_York`.
- Snapshot and price timestamps include a UTC offset consistent with that timezone
  and belong to the session date.
- A price timestamp cannot be later than the snapshot timestamp.
- Outputs preserve source lineage and include a deterministic
  `exposure_snapshot_id`.
- Reordering registry or position rows does not change this ID; changing normalized
  material content does.
- A run refuses to overwrite a different exposure snapshot in the same output
  directory, including with a run that has no portfolio. A rerun removes
  engine-owned artifacts it no longer writes (for example stress files when
  the catalog is dropped); other files in the directory are left alone.
- A run calculates and stages every file before publishing. A failure before
  publication leaves the previous run intact. Publishing removes the old
  manifest, moves files one at a time, and writes the new manifest last; a
  failure during publication can leave partial files without a manifest.
  Nothing locks the directory against a second run. Give each run its own
  output directory, especially when runs overlap or another program reads the
  results.

## Python API

For a shared experiment or downstream application, install an immutable commit:

```powershell
python -m pip install "historical-asset-risk-engine @ git+https://github.com/SIRE02/historical-asset-risk-engine.git@<commit>"
```

Everything re-exported from the top-level `historical_asset_risk` namespace is
the supported, versioned surface: the exported calculation functions, their
result and contract dataclasses, the artifact schema registry
(`ARTIFACT_SCHEMAS`, `ARTIFACT_UNITS`), `load_artifact`, `AnalysisConfig`, the
CSV readers, and the market calendar. `historical_asset_risk.__all__` is the
authoritative list. Run orchestration (`cli.run_analysis`,
`compute_portfolio_analytics`, `compute_tail_analytics`), providers, and
plotting are intentionally not part of that
surface; import them from their submodules if you need them. Every estimator is
documented under [`docs/methodology/`](docs/methodology/README.md).

### Calculate statistics in memory

```python
import pandas as pd

from historical_asset_risk import (
    calculate_log_returns,
    correlation_matrix,
    volatility_summary,
)

prices = pd.DataFrame(
    {
        "SPY": [100.0, 101.0, 102.0, 101.0, 103.0],
        "QQQ": [50.0, 51.0, 50.0, 52.0, 53.0],
        "TLT": [90.0, 90.5, 89.5, 91.0, 90.0],
        "GLD": [180.0, 181.0, 180.5, 182.0, 183.0],
    },
    index=pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    ),
)
prices.index.name = "date"

log_returns = calculate_log_returns(prices)
volatility = volatility_summary(log_returns, observations_per_year=252)
correlations = correlation_matrix(log_returns)
```

Calculation modules perform no network access and create no files.

### Load an artifact

```python
from pathlib import Path

from historical_asset_risk import load_artifact

root = Path("outputs/example")
simple_returns = load_artifact(
    root / "simple_returns.csv",
    root / "run_manifest.json",
)
```

For every supported CSV, `load_artifact` requires a recognized filename and a
matching manifest declaration for schema identity, version, and units. Price and
return matrices also validate dates, numeric values, and instrument ordering.
Exact columns are enforced for tables with strict column contracts. Designated
as-of-book tables also check identity columns present in the file against the
manifest's book; exposure-history rows are not checked against that primary
book. `adjusted_prices.csv` is checked against the manifest's price-content hash
when one is present. Summary and dependence tables are not exhaustively
validated cell by cell, and numeric-looking identifiers may be changed by pandas
type inference. See the [artifact validation boundary](docs/methodology/README.md#api-and-artifact-boundaries).

Artifact schemas are experimental. Consumers should explicitly support the
versions and table shapes they accept.

### Value a portfolio

```python
from pathlib import Path

from historical_asset_risk import (
    read_cash,
    read_instrument_registry,
    read_positions,
    validate_portfolio_snapshot,
    value_portfolio,
)

root = Path("examples/data")
snapshot = validate_portfolio_snapshot(
    read_instrument_registry(root / "instrument_registry.csv"),
    read_positions(root / "positions.csv"),
    read_cash(root / "cash.csv"),
    market_data_instruments=("SPY", "QQQ", "TLT", "GLD"),
)
valuation = value_portfolio(snapshot)
```

All supported immutable data classes and typed exceptions are re-exported from
the top-level `historical_asset_risk` package (portfolio contract types are
defined in `historical_asset_risk.contracts`, and P&L, covariance, tail-risk,
and stress types in their respective submodules). Copying
`src/historical_asset_risk` into another repository is unsupported; install the
package so versions and dependencies remain explicit.

## Quality and reproducibility

`data_quality_report.json` records requested and returned instruments, actual common
dates, per-instrument counts, duplicates, invalid/missing prices, alignment
reduction, and optional portfolio reconciliation.

`missing_adjusted_close_values` covers requested, in-range, deduplicated records.
`source_missing_adjusted_close_values`, `source_row_count`, and
`invalid_date_count` cover the provider-normalized source before scope filters,
including rows for tickers that were not requested.

`run_manifest.json` records:

- Package version, source commit when available, and execution time. VCS installs
  use their immutable installation metadata; editable source checkouts query only
  this package's repository, never the caller's working directory.
  `git_worktree_dirty` is `true` when tracked files differ from that commit,
  `false` when they match, and `null` when it cannot be checked (an installed
  copy, or git unavailable). Untracked files do not count.
- Effective configuration
- Actual provider, source, read/acquisition time, range, and instruments, plus
  `price_content_hash`, a SHA-256 of the aligned adjusted prices. It feeds the
  `data_snapshot_id` that realization rows join on, so revised prices under the
  same dates and source get a new id.
- Dependency versions
- Generated artifacts with schema identities, versions, and units
- Estimation and missing-data conventions
- Portfolio sources, calendar, reconciliation, and snapshot identity when
  enabled, plus `portfolio_analytics` and `tail_analytics` sections recording
  the P&L, covariance, tail-risk, and stress conventions

CSV runs also record the resolved source path and file modification time. These
reports describe the data actually analyzed, not only what was requested.

## Limitations

- Results are historical descriptions, not predictions.
- Complete-case alignment can reduce the sample and introduce selection effects.
- Volatility annualization assumes square-root-of-time scaling.
- Yahoo supplies adjusted values; this project does not independently reconstruct
  or guarantee its methodology, corrections, or completeness.
- Provider availability, response shape, rate limits, and historical values may
  change. Retain the acquisition file and manifest for reproducibility.
- `yfinance` is independent of and not endorsed by Yahoo. Users must determine
  permitted use under the [yfinance notice](https://pypi.org/project/yfinance/)
  and [Yahoo API terms](https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html).
- Software and market data have separate licensing considerations.
- Session-date and timezone checks do not enforce an after-close cutoff.
  Exposure histories are validated snapshot by snapshot, without enforcing a
  common portfolio, currency, and calendar against the primary book. Callers
  must ensure consistent histories and information availability; see
  [portfolio validation limits](docs/methodology/portfolio-contract.md#exposure-history-boundary).
- Trailing VaR/ES can use fewer observations than the configured window and
  omit the headline estimators' small-tail warnings. `measured` does not mean
  the tail sample is adequate; see [trailing risk](docs/methodology/tail-risk-and-stress.md#trailing-book-var-and-es).
- A stress-catalog hash verifies content integrity, not historical provenance.
  Historical shock helpers do not enforce full requested-range coverage, and
  direct scenario construction bypasses catalog validation. See
  [stress authoring limits](docs/methodology/tail-risk-and-stress.md#named-historical-and-hypothetical-stress).
- CSV-provider re-ingestion uses a different float parser from the artifact
  loader, so replay can change last-bit prices and hashes. Retain original
  artifacts and provenance; see [price acquisition and cleaning](docs/methodology/descriptive-statistics.md#price-acquisition-and-cleaning).

Expected validation failures exit with a concise `Analysis failed: ...` message.

## Development

Tests use deterministic synthetic data and saved provider-shaped responses; they
do not require network access.

```powershell
conda run -n historical-asset-risk-engine python -m pytest -q
```

Run all CI checks:

```powershell
python -m pip install -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m ruff format --check .
python -m ruff check .
python -m mypy
python -m pytest -q
python -m build --no-isolation
```

The suite covers calculations, rolling boundaries, trailing-window
no-look-ahead behavior, alignment, Yahoo/CSV equivalence, reports, portfolio
valuation, P&L, covariance risk, VaR/ES, stress, frozen schema contracts, the
public API surface, packaging, clean installation, and the installed CLI.

Version history is in [CHANGELOG.md](CHANGELOG.md); methodology per estimator is
in [`docs/methodology/`](docs/methodology/README.md).

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
