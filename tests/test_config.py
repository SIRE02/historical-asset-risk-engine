"""Configuration loading and validation tests."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import get_type_hints

import pytest

from historical_asset_risk.config import (
    _PATH_OPTIONS,
    AnalysisConfig,
    load_configuration,
)


def test_json_configuration_is_normalized_and_overridden(tmp_path: Path) -> None:
    config_path = tmp_path / "analysis.json"
    config_path.write_text(
        json.dumps(
            {
                "provider": "yahoo",
                "tickers": [" spy ", "QQQ", "spy"],
                "start_date": "2023-01-01",
                "end_date": "2024-01-01",
                "rolling_window": 20,
                "rolling_min_observations": 4,
                "observations_per_year": 260,
                "quantiles": [0.9, 0.1, 0.1],
                "quantile_method": "nearest",
                "downside_target": -0.001,
            }
        ),
        encoding="utf-8",
    )
    config = load_configuration(config_path, {"rolling_window": 5})
    assert config.tickers == ("SPY", "QQQ")
    assert config.rolling_window == 5
    assert config.rolling_min_observations == 4
    assert config.observations_per_year == 260
    assert config.quantiles == (0.1, 0.9)
    assert config.quantile_method == "nearest"
    assert config.downside_target == pytest.approx(-0.001)


def test_csv_configuration_requires_an_existing_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CSV_PATH is required"):
        AnalysisConfig(provider="csv", tickers=("AAA", "BBB"))
    with pytest.raises(ValueError, match="readable file"):
        AnalysisConfig(
            provider="csv",
            csv_path=tmp_path / "missing.csv",
            tickers=("AAA", "BBB"),
        )


def test_unknown_options_and_invalid_core_values_fail_early(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.json"
    config_path.write_text('{"mystery": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration"):
        load_configuration(config_path)
    with pytest.raises(ValueError, match="earlier"):
        AnalysisConfig(
            tickers=("AAA", "BBB"),
            start_date="2025-01-01",
            end_date="2024-01-01",
        )
    with pytest.raises(ValueError, match="OBSERVATIONS_PER_YEAR"):
        AnalysisConfig(tickers=("AAA", "BBB"), observations_per_year=0)
    with pytest.raises(ValueError, match="must not exceed"):
        AnalysisConfig(
            tickers=("AAA", "BBB"),
            rolling_window=5,
            rolling_min_observations=6,
        )
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        AnalysisConfig(tickers=("AAA", "BBB"), quantiles=(0.0, 0.95))
    with pytest.raises(ValueError, match="QUANTILE_METHOD"):
        AnalysisConfig(tickers=("AAA", "BBB"), quantile_method="unknown")
    with pytest.raises(ValueError, match="DOWNSIDE_TARGET"):
        AnalysisConfig(tickers=("AAA", "BBB"), downside_target=float("nan"))


def test_rolling_minimum_defaults_to_full_window() -> None:
    config = AnalysisConfig(tickers=("AAA", "BBB"), rolling_window=7)
    assert config.rolling_min_observations == 7
    assert config.observations_per_year == 252
    assert config.quantiles == (0.05, 0.25, 0.75, 0.95)
    assert config.quantile_method == "linear"
    assert config.downside_target == 0.0


def test_portfolio_paths_are_all_or_nothing_and_serialized(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    positions = tmp_path / "positions.csv"
    cash = tmp_path / "cash.csv"
    for path in (registry, positions, cash):
        path.write_text("fixture\n", encoding="utf-8")

    with pytest.raises(ValueError, match="requires all three paths"):
        AnalysisConfig(
            tickers=("AAA", "BBB"),
            instrument_registry_path=registry,
        )

    config = AnalysisConfig(
        tickers=("AAA", "BBB"),
        instrument_registry_path=registry,
        positions_path=positions,
        cash_path=cash,
    )
    assert config.portfolio_enabled is True
    assert config.to_dict()["instrument_registry_path"] == str(registry)


def test_file_paths_resolve_against_the_config_folder_and_flags_against_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "project" / "configs"
    (config_dir / "data").mkdir(parents=True)
    (config_dir / "data" / "prices.csv").write_text("date,ticker,adjusted_close\n")
    config_path = config_dir / "analysis.toml"
    config_path.write_text(
        "[analysis]\n"
        'provider = "csv"\n'
        'csv_path = "data/prices.csv"\n'
        'output_dir = "../outputs/run"\n',
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    config = load_configuration(config_path)
    assert config.csv_path == config_dir / "data" / "prices.csv"
    assert config.output_dir == tmp_path / "project" / "outputs" / "run"

    # A command-line path is relative to where the command runs.
    (elsewhere / "flag.csv").write_text("date,ticker,adjusted_close\n")
    flagged = load_configuration(config_path, {"csv_path": Path("flag.csv")})
    assert flagged.csv_path == Path("flag.csv")
    # A default the file does not set keeps its working-directory meaning.
    defaulted = load_configuration(
        None, {"provider": "csv", "csv_path": Path("flag.csv")}
    )
    assert defaulted.output_dir == Path("outputs")


def test_top_level_keys_alongside_analysis_table_are_rejected(tmp_path: Path) -> None:
    toml_path = tmp_path / "mixed.toml"
    toml_path.write_text(
        'rolling_window = 10\n[analysis]\nprovider = "yahoo"\n',
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="Unexpected top-level configuration.*rolling_window"
    ):
        load_configuration(toml_path)

    json_path = tmp_path / "mixed.json"
    json_path.write_text(
        json.dumps({"extra": 1, "analysis": {"provider": "yahoo"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unexpected top-level configuration.*extra"):
        load_configuration(json_path)


def test_empty_output_dir_is_rejected_before_path_coercion(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="OUTPUT_DIR must not be empty"):
        AnalysisConfig(tickers=("AAA", "BBB"), output_dir="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="OUTPUT_DIR must not be empty"):
        AnalysisConfig(tickers=("AAA", "BBB"), output_dir=Path("   "))
    with pytest.raises(ValueError, match="OUTPUT_DIR must not be empty"):
        load_configuration(None, {"output_dir": ""})

    toml_path = tmp_path / "empty_output.toml"
    toml_path.write_text('[analysis]\noutput_dir = ""\n', encoding="utf-8")
    with pytest.raises(ValueError, match="OUTPUT_DIR must not be empty"):
        load_configuration(toml_path)

    explicit_dot = load_configuration(None, {"output_dir": "."})
    assert explicit_dot.output_dir == Path(".")


def test_path_options_cover_every_path_field_on_analysis_config() -> None:
    hints = get_type_hints(AnalysisConfig)
    path_fields = tuple(
        field.name
        for field in fields(AnalysisConfig)
        if hints[field.name] is Path or hints[field.name] == (Path | None)
    )
    assert _PATH_OPTIONS == path_fields


def test_dates_require_strict_iso_or_toml_date_and_store_isoformat(
    tmp_path: Path,
) -> None:
    # Compact YYYYMMDD and datetime values are rejected.
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        AnalysisConfig(
            tickers=("AAA", "BBB"),
            start_date="20200101",
            end_date="2021-01-01",
        )
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        AnalysisConfig(
            tickers=("AAA", "BBB"),
            start_date="2020-01-01T00:00:00",
            end_date="2021-01-01",
        )

    # Surrounding whitespace is normalized to canonical ISO format.
    spaced = AnalysisConfig(
        tickers=("AAA", "BBB"),
        start_date=" 2020-01-01 ",
        end_date=" 2021-01-01 ",
    )
    assert spaced.start_date == "2020-01-01"
    assert spaced.end_date == "2021-01-01"

    # Unquoted TOML dates are accepted and stored as ISO strings.
    toml_path = tmp_path / "dates.toml"
    toml_path.write_text(
        "[analysis]\nstart_date = 2023-01-01\nend_date = 2024-01-01\n",
        encoding="utf-8",
    )
    loaded = load_configuration(toml_path)
    assert loaded.start_date == "2023-01-01"
    assert loaded.end_date == "2024-01-01"
    assert loaded.to_dict()["start_date"] == "2023-01-01"

    # Unquoted TOML datetimes (carrying a time) are rejected.
    toml_dt_path = tmp_path / "datetimes.toml"
    toml_dt_path.write_text(
        "[analysis]\nstart_date = 2023-01-01T10:30:00\nend_date = 2024-01-01\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        load_configuration(toml_dt_path)
