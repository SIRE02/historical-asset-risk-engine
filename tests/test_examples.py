"""Checks for committed, runnable documentation examples."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from historical_asset_risk import cli
from historical_asset_risk.config import load_configuration
from historical_asset_risk.stress import load_stress_catalog

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_committed_example_configuration_resolves_full_market_settings() -> None:
    config = load_configuration(_REPO_ROOT / "config.example.toml")

    assert config.provider == "yahoo"
    assert config.tickers == ("SPY", "QQQ", "TLT", "GLD")
    assert config.start_date == "2001-01-01"
    assert config.end_date == "2025-01-01"
    assert config.rolling_window == 63
    assert config.rolling_min_observations == 63
    assert config.portfolio_enabled is True
    assert config.csv_path is None
    # Paths in the file resolve against the file's folder, the repo root here.
    examples = _REPO_ROOT / "examples"
    assert config.instrument_registry_path == examples / "data/instrument_registry.csv"
    assert config.positions_path == examples / "data/positions_market.csv"
    assert config.cash_path == examples / "data/cash_market.csv"
    assert config.tail_risk_confidence_level == 0.99
    assert config.tail_risk_window is None
    assert config.stress_catalog_path == examples / "stress_catalog.example.json"
    assert config.output_dir == _REPO_ROOT / "outputs/example"


@pytest.mark.parametrize(
    ("config_name", "expected_dir"),
    [
        ("config.long_short.toml", "outputs/example-long-short"),
        ("config.long_only.toml", "outputs/example-long-only"),
    ],
)
def test_offline_portfolio_examples_run_from_any_directory(
    config_name: str,
    expected_dir: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Run from a directory unrelated to the repository: the config's own
    # folder, not the working directory, anchors its relative paths.
    monkeypatch.chdir(tmp_path)
    config = load_configuration(_REPO_ROOT / "examples" / config_name)
    assert config.provider == "csv"
    assert config.output_dir == _REPO_ROOT / expected_dir
    assert config.stress_catalog_path == (
        _REPO_ROOT / "examples" / "stress_catalog.example.json"
    )

    monkeypatch.setattr(
        cli, "plot_rolling_volatility", lambda _d, p, _w: p.write_bytes(b"c")
    )
    monkeypatch.setattr(
        cli, "plot_correlation_heatmap", lambda _d, p: p.write_bytes(b"c")
    )
    config = replace(config, output_dir=tmp_path / "out")
    cli.run_analysis(config)

    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {
        "simple_returns.csv",
        "hypothetical_portfolio_pnl.csv",
        "portfolio_value_at_risk.csv",
        "stress_test_results.csv",
        "run_manifest.json",
    }.issubset(names)
    manifest = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert manifest["tail_analytics"]["stress"]["scenario_count"] == 3


@pytest.mark.parametrize(
    ("config_name", "expected"),
    [
        (
            "config.long_short.toml",
            {
                "portfolio_value": 1250.0,
                "gross_exposure": 1250.0,
                "net_instrument_exposure": 750.0,
                "return_volatility": 0.0099331426723234,
                "currency_volatility": 12.416428340404268,
                "return_var": 0.0158431372549019,
                "currency_var": 19.803921568627423,
                "return_es": 0.0158431372549019,
                "currency_es": 19.803921568627423,
                "stress_losses": {
                    "broad-risk-off": 80.0,
                    "rates-shock": 22.5,
                    "gfc-2008-worst-week": 164.3515612616229,
                },
            },
        ),
        (
            "config.long_only.toml",
            {
                "portfolio_value": 3700.0,
                "gross_exposure": 2200.0,
                "net_instrument_exposure": 2200.0,
                "return_volatility": 0.0061780523155759,
                "currency_volatility": 22.85879356763089,
                "return_var": 0.0020882851401197,
                "currency_var": 7.726655018443051,
                "return_es": 0.0020882851401197,
                "currency_es": 7.726655018443051,
                "stress_losses": {
                    "broad-risk-off": 304.0,
                    "rates-shock": 118.0,
                    "gfc-2008-worst-week": 371.8488355173144,
                },
            },
        ),
    ],
)
def test_offline_example_numbers_are_reproducible(
    config_name: str,
    expected: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    output_dir = tmp_path / "out"
    config = replace(
        load_configuration(_REPO_ROOT / "examples" / config_name),
        output_dir=output_dir,
    )
    cli.run_analysis(config)

    vol = pd.read_csv(output_dir / "volatility_summary.csv", index_col=0)
    assert vol.loc["SPY", "annualized_volatility"] == pytest.approx(0.1401058014643766)
    assert vol.loc["QQQ", "annualized_volatility"] == pytest.approx(0.3840364954756985)

    valuation = pd.read_csv(output_dir / "portfolio_valuation.csv").iloc[0]
    assert valuation["portfolio_value"] == pytest.approx(expected["portfolio_value"])
    assert valuation["gross_exposure"] == pytest.approx(expected["gross_exposure"])
    assert valuation["net_instrument_exposure"] == pytest.approx(
        expected["net_instrument_exposure"]
    )

    risk = pd.read_csv(output_dir / "portfolio_risk_summary.csv").iloc[0]
    assert risk["return_volatility"] == pytest.approx(expected["return_volatility"])
    assert risk["currency_volatility"] == pytest.approx(expected["currency_volatility"])

    var = pd.read_csv(output_dir / "portfolio_value_at_risk.csv").set_index("dimension")
    assert var.loc["return", "value_at_risk"] == pytest.approx(expected["return_var"])
    assert var.loc["currency", "value_at_risk"] == pytest.approx(
        expected["currency_var"]
    )

    es = pd.read_csv(output_dir / "portfolio_expected_shortfall.csv").set_index(
        "dimension"
    )
    assert es.loc["return", "expected_shortfall"] == pytest.approx(
        expected["return_es"]
    )
    assert es.loc["currency", "expected_shortfall"] == pytest.approx(
        expected["currency_es"]
    )

    stress = pd.read_csv(output_dir / "stress_test_results.csv").set_index(
        "scenario_id"
    )
    expected_stress = expected["stress_losses"]
    assert isinstance(expected_stress, dict)
    for scenario_id, loss in expected_stress.items():
        assert stress.loc[scenario_id, "scenario_loss"] == pytest.approx(loss)

    catalog = {
        s.scenario_id: s
        for s in load_stress_catalog(
            _REPO_ROOT / "examples" / "stress_catalog.example.json"
        )
    }
    assert catalog["gfc-2008-worst-week"].scenario_version == "2"
