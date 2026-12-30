# Methodology

These pages document every estimator the Historical Asset Risk Engine
publishes: its use case, formula, units, sign convention, alignment and
missing-data rules, assumptions, known limitations, and the tests that pin it.

Reviewed against package `0.3.1` on 2026-12-31.
This is a source and test review, not a new independent numerical audit.
The pages describe current implementation behavior and validation boundaries.

This is a measurement package. It does not forecast returns, volatility, or
tail risk; it does not optimize or trade; it does not run risk-model coverage
diagnostics. Those belong to consuming research projects.

| Page | Scope |
| --- | --- |
| [Descriptive statistics](descriptive-statistics.md) | Returns, volatility, correlation, distribution statistics |
| [Portfolio contract](portfolio-contract.md) | Valuation, exposure, weights, snapshot identity |
| [P&L and covariance risk](pnl-and-covariance-risk.md) | Hypothetical and proxy realized P&L, simple-return covariance, Euler contributions, realization identity |
| [Tail risk and stress](tail-risk-and-stress.md) | Historical and normal VaR/ES, trailing book series, named stress |

## Cross-cutting conventions

- **Return construction.** Asset-level descriptive statistics use daily **log**
  returns. Portfolio P&L, covariance, and tail risk use daily **simple**
  returns, because currency P&L aggregates linearly as
  `exposure * simple_return`. The two return artifacts are always distinct.
- **Loss sign.** `loss = -pnl`: a positive number means a loss and a negative
  number means a gain. VaR and ES are not floored at zero. Artifact units are
  declared in the manifest; some tables also carry row-level unit fields.
- **Time.** `as_of_date` is a session on the portfolio's declared calendar. A
  one-day proxy or trailing step uses the next / prior valid session on that
  calendar, never civil `date ± 1`. The headline book measures (hypothetical
  P&L, covariance risk, VaR / ES) replay the as-of book over every aligned
  interval in the configured sample, which may end after `as_of_date`; they
  describe the book under that sample, not risk known on `as_of_date`. The
  trailing VaR / ES series uses only intervals ending no later than each
  snapshot's `as_of_date`.
- **Data policy.** The market-data loader normalizes tickers, filters dates,
  removes duplicates, and performs complete-case alignment with quality
  counts. Invalid price values become missing observations; their presence
  does not always fail a run. Interior gaps and insufficient common history
  fail. Prices are never forward-filled, and raw closes are not substituted
  for adjusted closes. See [descriptive statistics](descriptive-statistics.md).
- **Schema versions.** Every schema introduced after the `v0.1.1` handoff
  carries an `experimental` version. Frozen `v0.1.1` consumer files
  (`adjusted_prices.csv`, `simple_returns.csv`, `log_returns.csv`,
  `data_quality_report.json`, `run_manifest.json`) keep their meaning, columns,
  units, schema id, and released `1.experimental` version string until a
  coordinated consumer release, because changing the version label itself would
  break consumers pinned to `v0.1.1`.

## API and artifact boundaries

The supported package surface is listed in
[`src/historical_asset_risk/__init__.py`](../../src/historical_asset_risk/__init__.py).
Providers, plotting, reporting, `cli.run_analysis`, and the two analytics
orchestrators are submodule interfaces, outside that supported top-level
surface. Direct calculation calls must meet their own input preconditions;
they do not automatically repeat the CLI's provider and calendar validation.

[`artifacts.py`](../../src/historical_asset_risk/artifacts.py) owns
`ARTIFACT_SCHEMAS`, `ARTIFACT_UNITS`, and `load_artifact(path, manifest_path)`.
The loader accepts registered CSV files only, checks the supplied manifest's
schema and units, preserves text/identifier columns verbatim (without NA
coercion or numeric type inference), and checks exact columns for tables with
strict contracts. On price and return matrices it verifies timezone-naive,
unique, ascending session dates and verifies `price_content_hash` for
`adjusted_prices.csv` when the manifest has one (old manifests without a hash
remain accepted). Book-identity checks apply to designated as-of-book files
and identity columns present in those files; `data_snapshot_id` is verified
against `manifest["portfolio_analytics"]["data_snapshot_id"]` on tables that
carry it. It is not a general checksum or semantic validation of every cell.

[`cli.py`](../../src/historical_asset_risk/cli.py) writes a flat output folder
through a temporary staging directory. Files are published after calculation
and staging succeed, with the manifest last. Publishing is a sequence of file
moves, not an atomic directory swap: a failed publish can leave partial files
without a manifest. A rerun removes stale registered artifacts, refuses to
replace a different exposure snapshot when an existing portfolio manifest
identifies it, and refuses to run when any configured input path sits inside
`output_dir` under an engine-managed filename (preventing CSV replay from
deleting or overwriting its own source file). Keep separate output folders
for different books and replays.

The remaining per-page limitations document actual validation boundaries,
including trailing small-tail warnings, stress historical provenance, and
CSV-provider float parsing. A passing test suite does not establish that
documented limits have been removed.
