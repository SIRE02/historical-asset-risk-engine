"""Strict parsing and version-aware consumer artifact tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from historical_asset_risk.artifacts import (
    ADJUSTED_PRICES_SCHEMA_ID,
    ARTIFACT_UNITS,
    TABULAR_ARTIFACT_SCHEMA_VERSION,
    load_artifact,
    read_cash,
    read_instrument_registry,
    read_positions,
)
from historical_asset_risk.contracts import (
    ArtifactSchemaError,
    PortfolioSchemaError,
)


def test_book_csv_parsers_preserve_lineage_and_reject_unknown_columns(
    tmp_path: Path,
) -> None:
    registry_path = tmp_path / "registry.csv"
    registry_path.write_text(
        "instrument_id,provider_ticker,listing_venue,instrument_type,"
        "price_currency,market_calendar_id,market_timezone,"
        "adjusted_return_series_id,return_adjustment_basis\n"
        "US_SPY, spy ,ARCX,standard_etf,usd,xnys,America/New_York,"
        "yahoo:SPY:adj-close,vendor total return\n",
        encoding="utf-8",
    )
    positions_path = tmp_path / "positions.csv"
    positions_path.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,instrument_id,quantity,"
        "valuation_price,valuation_price_timestamp,valuation_price_source,"
        "source_row_id\n"
        "snapshot-1,portfolio-1,2024-01-02,US_SPY,10,100,"
        "2024-01-02T16:00:00-05:00,official close,row-1\n",
        encoding="utf-8",
    )
    cash_path = tmp_path / "cash.csv"
    cash_path.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,as_of_timestamp,"
        "base_currency,market_calendar_id,market_timezone,cash_amount,cash_source\n"
        "snapshot-1,portfolio-1,2024-01-02,2024-01-02T16:05:00-05:00,"
        "usd,xnys,America/New_York,0,custodian\n",
        encoding="utf-8",
    )

    instrument = read_instrument_registry(registry_path)[0]
    position = read_positions(positions_path)[0]
    cash = read_cash(cash_path)[0]
    assert instrument.provider_ticker == "SPY"
    assert instrument.price_currency == "USD"
    assert instrument.market_calendar_id == "XNYS"
    assert position.source_row_id == "row-1"
    assert cash.cash_amount == 0.0

    positions_path.write_text(
        positions_path.read_text(encoding="utf-8").replace(
            "source_row_id\n", "source_row_id,mystery\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(PortfolioSchemaError, match="unknown column"):
        read_positions(positions_path)


def test_artifact_loader_requires_exact_manifest_schema_and_identity_order(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "adjusted_prices.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "SPY": [100.0, 101.0],
            "QQQ": [50.0, 51.0],
        }
    ).to_csv(artifact_path, index=False)
    manifest_path = tmp_path / "run_manifest.json"
    manifest = {
        "data_source": {"instruments": ["SPY", "QQQ"]},
        "artifact_schemas": {
            "adjusted_prices.csv": {
                "schema_id": ADJUSTED_PRICES_SCHEMA_ID,
                "schema_version": TABULAR_ARTIFACT_SCHEMA_VERSION,
                "units": ARTIFACT_UNITS["adjusted_prices.csv"],
            }
        },
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_artifact(artifact_path, manifest_path)
    assert list(loaded.columns) == ["SPY", "QQQ"]
    assert isinstance(loaded.index, pd.DatetimeIndex)

    manifest["artifact_schemas"]["adjusted_prices.csv"]["schema_version"] = "999"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactSchemaError, match="Unsupported schema"):
        load_artifact(artifact_path, manifest_path)

    manifest.pop("artifact_schemas")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactSchemaError, match="missing artifact_schemas"):
        load_artifact(artifact_path, manifest_path)


def test_book_csv_and_artifact_loaders_reject_truncated_rows_compact_dates_and_bad_json(
    tmp_path: Path,
) -> None:
    from historical_asset_risk.artifacts import read_cash, read_positions
    from historical_asset_risk.contracts import PortfolioDateError, PortfolioSchemaError

    # Truncated positions rows must fail instead of turning missing fields into "None".
    truncated = tmp_path / "truncated_positions.csv"
    truncated.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,instrument_id,quantity,"
        "valuation_price,valuation_price_timestamp,valuation_price_source\n"
        "snap1,p1,2024-01-02,US_SPY,10,100.0,2024-01-02T16:00:00-05:00\n",
        encoding="utf-8",
    )
    with pytest.raises(PortfolioSchemaError, match="missing column"):
        read_positions(truncated)

    # Extra trailing column on a data row must fail.
    extra_col = tmp_path / "extra_positions.csv"
    extra_col.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,instrument_id,quantity,"
        "valuation_price,valuation_price_timestamp,valuation_price_source\n"
        "snap1,p1,2024-01-02,US_SPY,10,100.0,2024-01-02T16:00:00-05:00,close,EXTRA\n",
        encoding="utf-8",
    )
    with pytest.raises(PortfolioSchemaError, match="extra columns"):
        read_positions(extra_col)

    # Compact YYYYMMDD date in book CSV must be rejected.
    compact_cash = tmp_path / "compact_cash.csv"
    compact_cash.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,as_of_timestamp,"
        "base_currency,market_calendar_id,market_timezone,cash_amount,cash_source\n"
        "snap1,p1,20240102,2024-01-02T16:00:00-05:00,USD,XNYS,America/New_York,1000,stmt\n",
        encoding="utf-8",
    )
    with pytest.raises(PortfolioDateError, match="YYYY-MM-DD"):
        read_cash(compact_cash)

    # Empty CSV and non-object JSON manifest must raise ArtifactSchemaError.
    empty_csv = tmp_path / "adjusted_prices.csv"
    empty_csv.write_text("", encoding="utf-8")
    manifest_path = tmp_path / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "data_source": {"instruments": ["SPY"]},
                "artifact_schemas": {
                    "adjusted_prices.csv": {
                        "schema_id": ADJUSTED_PRICES_SCHEMA_ID,
                        "schema_version": TABULAR_ARTIFACT_SCHEMA_VERSION,
                        "units": ARTIFACT_UNITS["adjusted_prices.csv"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactSchemaError, match="Could not load"):
        load_artifact(empty_csv, manifest_path)

    manifest_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ArtifactSchemaError, match="JSON object"):
        load_artifact(empty_csv, manifest_path)


def test_load_artifact_rejects_intraday_duplicate_and_unsorted_dates(
    tmp_path: Path,
) -> None:
    from historical_asset_risk.data_loader import price_content_hash

    manifest_path = tmp_path / "run_manifest.json"
    manifest = {
        "data_source": {"instruments": ["SPY", "QQQ"]},
        "artifact_schemas": {
            "adjusted_prices.csv": {
                "schema_id": ADJUSTED_PRICES_SCHEMA_ID,
                "schema_version": TABULAR_ARTIFACT_SCHEMA_VERSION,
                "units": ARTIFACT_UNITS["adjusted_prices.csv"],
            }
        },
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Intraday timestamp must fail load_artifact and price_content_hash.
    intraday = tmp_path / "adjusted_prices.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02 12:00:00", "2024-01-03 12:00:00"],
            "SPY": [100.0, 101.0],
            "QQQ": [50.0, 51.0],
        }
    ).to_csv(intraday, index=False)
    with pytest.raises(ArtifactSchemaError, match="intraday timestamps"):
        load_artifact(intraday, manifest_path)

    noon_frame = pd.DataFrame(
        {"SPY": [100.0, 101.0]},
        index=pd.DatetimeIndex(["2024-01-02 12:00:00", "2024-01-03 12:00:00"]),
    )
    with pytest.raises(ValueError, match="without a time of day"):
        price_content_hash(noon_frame)

    # Duplicate or descending dates must fail load_artifact.
    for bad_dates in (
        ["2024-01-02", "2024-01-02"],
        ["2024-01-03", "2024-01-02"],
    ):
        pd.DataFrame(
            {"date": bad_dates, "SPY": [100.0, 101.0], "QQQ": [50.0, 51.0]}
        ).to_csv(intraday, index=False)
        with pytest.raises(ArtifactSchemaError, match="unique and ascending"):
            load_artifact(intraday, manifest_path)


def test_load_artifact_preserves_text_ids_and_checks_data_snapshot_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from historical_asset_risk import cli
    from historical_asset_risk.config import AnalysisConfig

    monkeypatch.setattr(
        cli, "plot_rolling_volatility", lambda _d, p, _w: p.write_bytes(b"c")
    )
    monkeypatch.setattr(
        cli, "plot_correlation_heatmap", lambda _d, p: p.write_bytes(b"c")
    )
    monkeypatch.setattr(
        cli, "plot_return_kurtosis", lambda _r, _s, p: p.write_bytes(b"c")
    )
    monkeypatch.setattr(
        cli, "plot_return_skewness", lambda _r, _s, p: p.write_bytes(b"c")
    )

    prices_csv = tmp_path / "prices.csv"
    rows = []
    for day, na_p, qqq_p in (
        ("2024-01-02", 100.0, 50.0),
        ("2024-01-03", 102.0, 51.0),
        ("2024-01-04", 101.0, 52.0),
        ("2024-01-05", 104.0, 51.5),
        ("2024-01-08", 103.0, 53.0),
        ("2024-01-09", 105.0, 54.0),
    ):
        rows.append(f"{day},NA,{na_p}")
        rows.append(f"{day},QQQ,{qqq_p}")
    prices_csv.write_text(
        "date,ticker,adjusted_close\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    # Use ticker "NA", all-digit "12345", leading-zero "01", and "007" book id.
    registry = tmp_path / "registry.csv"
    registry.write_text(
        "instrument_id,provider_ticker,listing_venue,instrument_type,price_currency,"
        "market_calendar_id,market_timezone,adjusted_return_series_id,"
        "return_adjustment_basis\n"
        "12345,NA,ARCX,standard_etf,USD,XNYS,America/New_York,fx:NA,adj\n"
        "01,QQQ,XNAS,standard_etf,USD,XNYS,America/New_York,fx:QQQ,adj\n",
        encoding="utf-8",
    )
    positions = tmp_path / "positions.csv"
    positions.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,instrument_id,quantity,"
        "valuation_price,valuation_price_timestamp,valuation_price_source,source_row_id\n"
        "NA,007,2024-01-02,12345,10,100,2024-01-02T16:00:00-05:00,close,01\n"
        "NA,007,2024-01-02,01,5,50,2024-01-02T16:00:00-05:00,close,1\n",
        encoding="utf-8",
    )
    cash = tmp_path / "cash.csv"
    cash.write_text(
        "portfolio_snapshot_id,portfolio_id,as_of_date,as_of_timestamp,"
        "base_currency,market_calendar_id,market_timezone,cash_amount,cash_source\n"
        "NA,007,2024-01-02,2024-01-02T16:05:00-05:00,USD,XNYS,America/New_York,500,cust\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    cli.run_analysis(
        AnalysisConfig(
            provider="csv",
            csv_path=prices_csv,
            tickers=("NA", "QQQ"),
            start_date="2024-01-01",
            end_date="2024-02-01",
            rolling_window=3,
            output_dir=out,
            instrument_registry_path=registry,
            positions_path=positions,
            cash_path=cash,
        )
    )
    manifest_path = out / "run_manifest.json"
    summary = load_artifact(out / "return_summary.csv", manifest_path)
    assert summary["ticker"].tolist() == ["NA", "QQQ"]

    val_instruments = load_artifact(out / "validated_instruments.csv", manifest_path)
    assert val_instruments["instrument_id"].tolist() == ["12345", "01"]
    assert val_instruments["provider_ticker"].tolist() == ["NA", "QQQ"]

    val_positions = load_artifact(out / "validated_positions.csv", manifest_path)
    assert val_positions["portfolio_snapshot_id"].tolist() == ["NA", "NA"]
    assert val_positions["portfolio_id"].tolist() == ["007", "007"]
    assert val_positions["source_row_id"].tolist() == ["01", "1"]

    var_path = out / "portfolio_value_at_risk.csv"
    loaded_var = load_artifact(var_path, manifest_path)
    assert loaded_var["portfolio_id"].tolist() == ["007", "007"]

    # Tampering with data_snapshot_id must fail load_artifact.
    var_path.write_text(
        var_path.read_text(encoding="utf-8").replace(
            loaded_var["data_snapshot_id"].iloc[0], "data_stale"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactSchemaError, match="data_snapshot_id"):
        load_artifact(var_path, manifest_path)
