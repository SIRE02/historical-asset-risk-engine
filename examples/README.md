# Runnable examples

Three configurations:

- **`../config.example.toml`** (repo root) - a four-instrument long/short book
  measured over a multi-year **live Yahoo** window. Needs network access; also
  writes `acquired_adjusted_prices.csv` so the window replays offline afterward.
- **`config.long_short.toml`** and **`config.long_only.toml`** - offline
  (`provider = "csv"`) against the tiny synthetic price matrix in this
  checkout. An installed package can run them without network access when the
  example files are also available. With the same inputs and environment,
  numerical results are reproducible; manifests include run-specific times
  and source metadata, so entire output folders need not be byte-identical.

All bundled data is synthetic; the Yahoo run fetches real prices.

## Install

Follow the repository's [installation instructions](../README.md#installation)
to create the Conda environment and install the package from this checkout.

For a non-editable installation, after that environment setup, run from the
repository root:

```powershell
python -m pip install --no-deps --no-build-isolation .
```

The wheel installs the Python package and CLI. It does not install the
repository's `examples/` folder or root `config.example.toml`. Keep this
checkout, or copy the example configurations, `data/`, and stress catalog
together with their relative layout intact. The Yahoo example additionally
needs the root configuration and its referenced `examples/` files.

## Run

```powershell
# Offline long/short book + tail risk and stress
historical-asset-risk --config examples/config.long_short.toml

# Offline long-only book
historical-asset-risk --config examples/config.long_only.toml

# Realistic multi-year run (needs network)
historical-asset-risk --config config.example.toml
```

Paths inside each configuration resolve against the configuration's own folder.
The commands above run from the repo root, but any working directory works as
long as `--config` points at the file; outputs land in the repo-root `outputs/`
folder either way.

Each run writes to its own `output_dir`: the frozen return artifacts, the
valuation and exposure tables, the P&L / covariance / Euler artifacts, and
the VaR / ES / comparison / stress artifacts, plus the
`run_manifest.json` and `data_quality_report.json` lineage records.

A returns-only run needs no portfolio files and writes only the descriptive
and frozen-consumer set:

```powershell
historical-asset-risk --provider csv --csv-path examples/data/adjusted_prices.csv --tickers SPY QQQ TLT GLD --start-date 2024-01-01 --end-date 2024-02-01 --rolling-window 3 --output-dir outputs/example-returns-only
```

For offline Yahoo replay, change `provider` to `csv` and supply the saved
acquisition path in a separate configuration. Paths resolve against that new
configuration's folder. Use a separate output directory to preserve the
original run. CSV re-ingestion can change last-bit prices and their hash;
changing provider/source metadata also changes data snapshot identity. See
[price acquisition and cleaning](../docs/methodology/descriptive-statistics.md#price-acquisition-and-cleaning).

## Files

| File | Purpose |
| --- | --- |
| `data/adjusted_prices.csv` | Synthetic adjusted-close matrix (SPY, QQQ, TLT, GLD; 8 sessions) for the offline runs |
| `data/instrument_registry.csv` | Canonical metadata for the four instruments |
| `data/positions.csv` / `data/cash.csv` | Offline long/short snapshot (SPY, QQQ) |
| `data/positions_long_only.csv` / `data/cash_long_only.csv` | Offline long-only snapshot |
| `data/positions_market.csv` / `data/cash_market.csv` | Four-instrument long/short book (long SPY + QQQ, short TLT, long GLD) for the Yahoo run |
| `stress_catalog.example.json` | Three hash-verified scenarios covering all four instruments: two hypothetical and one historical scenario derived from compounded 2008-10-06..10 simple returns |
| `config.long_short.toml` / `config.long_only.toml` | Offline end-to-end runs |

See [`docs/methodology/`](../docs/methodology/README.md) for what each artifact
means. Note that a valid catalog content hash verifies scenario integrity, not
automatic re-derivation against arbitrary price histories; see
[stress authoring limits](../docs/methodology/tail-risk-and-stress.md#named-historical-and-hypothetical-stress).
