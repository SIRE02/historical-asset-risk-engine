"""Validated configuration loading for analysis runs."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from historical_asset_risk.estimation import (
    DEFAULT_DOWNSIDE_TARGET,
    DEFAULT_OBSERVATIONS_PER_YEAR,
    DEFAULT_QUANTILE_METHOD,
    DEFAULT_QUANTILES,
    DEFAULT_ROLLING_WINDOW,
    resolve_rolling_min_observations,
    validate_finite_number,
    validate_positive_integer,
    validate_quantile_method,
    validate_quantiles,
)

DEFAULT_CONFIGURATION: dict[str, Any] = {
    "provider": "yahoo",
    "tickers": ["SPY", "QQQ", "TLT", "GLD"],
    "start_date": "2020-01-01",
    "end_date": "2025-01-01",
    "rolling_window": DEFAULT_ROLLING_WINDOW,
    "rolling_min_observations": None,
    "observations_per_year": DEFAULT_OBSERVATIONS_PER_YEAR,
    "quantiles": list(DEFAULT_QUANTILES),
    "quantile_method": DEFAULT_QUANTILE_METHOD,
    "downside_target": DEFAULT_DOWNSIDE_TARGET,
    "output_dir": "outputs",
    "csv_path": None,
    "instrument_registry_path": None,
    "positions_path": None,
    "cash_path": None,
    "positions_history_path": None,
    "cash_history_path": None,
    "tail_risk_confidence_level": 0.95,
    "tail_risk_window": None,
    "stress_catalog_path": None,
}

_PATH_OPTIONS = (
    "output_dir",
    "csv_path",
    "instrument_registry_path",
    "positions_path",
    "cash_path",
    "positions_history_path",
    "cash_history_path",
    "stress_catalog_path",
)

_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_iso_date(value: object) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip()
        if _ISO_DATE_PATTERN.match(text):
            return date.fromisoformat(text)
    raise ValueError("START_DATE and END_DATE must use YYYY-MM-DD format.")


def _coerce_path(value: object, option_name: str) -> Path:
    if value is None:
        raise ValueError(f"{option_name.upper()} must not be empty.")
    if isinstance(value, Path):
        raw_text = str(value)
    elif isinstance(value, str):
        raw_text = value
    else:
        raise ValueError(f"{option_name.upper()} must be a path string.")
    if not raw_text.strip():
        raise ValueError(f"{option_name.upper()} must not be empty.")
    return Path(raw_text).expanduser()


@dataclass(frozen=True)
class AnalysisConfig:
    """Complete validated configuration for one analysis run."""

    provider: str = "yahoo"
    tickers: tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD")
    start_date: str = "2020-01-01"
    end_date: str = "2025-01-01"
    rolling_window: int = DEFAULT_ROLLING_WINDOW
    rolling_min_observations: int | None = None
    observations_per_year: int = DEFAULT_OBSERVATIONS_PER_YEAR
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    quantile_method: str = DEFAULT_QUANTILE_METHOD
    downside_target: float = DEFAULT_DOWNSIDE_TARGET
    output_dir: Path = Path("outputs")
    csv_path: Path | None = None
    instrument_registry_path: Path | None = None
    positions_path: Path | None = None
    cash_path: Path | None = None
    positions_history_path: Path | None = None
    cash_history_path: Path | None = None
    tail_risk_confidence_level: float = 0.95
    tail_risk_window: int | None = None
    stress_catalog_path: Path | None = None

    def __post_init__(self) -> None:
        provider = str(self.provider).strip().lower()
        if provider not in {"yahoo", "csv"}:
            raise ValueError("PROVIDER must be either 'yahoo' or 'csv'.")

        tickers_value = self.tickers
        if isinstance(tickers_value, (str, bytes)):
            tickers_value = tuple(str(tickers_value).split(","))
        symbols = tuple(
            dict.fromkeys(str(ticker).strip().upper() for ticker in tickers_value)
        )
        symbols = tuple(symbol for symbol in symbols if symbol)
        if len(symbols) < 2:
            raise ValueError("At least two unique ticker symbols are required.")

        try:
            start = _parse_iso_date(self.start_date)
            end = _parse_iso_date(self.end_date)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "START_DATE and END_DATE must use YYYY-MM-DD format."
            ) from exc
        if start >= end:
            raise ValueError("START_DATE must be earlier than END_DATE.")

        rolling_min_observations = resolve_rolling_min_observations(
            self.rolling_window, self.rolling_min_observations
        )
        validate_positive_integer(self.observations_per_year, "OBSERVATIONS_PER_YEAR")
        quantiles = validate_quantiles(self.quantiles)
        quantile_method = validate_quantile_method(self.quantile_method)
        downside_target = validate_finite_number(
            self.downside_target, "DOWNSIDE_TARGET"
        )

        output_dir = _coerce_path(self.output_dir, "output_dir")
        if output_dir.exists() and not output_dir.is_dir():
            raise ValueError(f"OUTPUT_DIR is not a directory: {output_dir}")
        csv_path = (
            _coerce_path(self.csv_path, "csv_path")
            if self.csv_path is not None
            else None
        )
        if provider == "csv":
            if csv_path is None:
                raise ValueError("CSV_PATH is required when PROVIDER is 'csv'.")
            if not csv_path.is_file():
                raise ValueError(
                    f"CSV_PATH does not identify a readable file: {csv_path}"
                )
        portfolio_paths = {
            "INSTRUMENT_REGISTRY_PATH": self.instrument_registry_path,
            "POSITIONS_PATH": self.positions_path,
            "CASH_PATH": self.cash_path,
        }
        supplied_portfolio_paths = {
            name: value for name, value in portfolio_paths.items() if value is not None
        }
        if supplied_portfolio_paths and len(supplied_portfolio_paths) != len(
            portfolio_paths
        ):
            missing = sorted(set(portfolio_paths) - set(supplied_portfolio_paths))
            raise ValueError(
                "Portfolio analysis requires all three paths; missing "
                + ", ".join(missing)
                + "."
            )
        normalized_portfolio_paths: dict[str, Path | None] = {}
        for name, value in portfolio_paths.items():
            path = _coerce_path(value, name) if value is not None else None
            if path is not None and not path.is_file():
                raise ValueError(f"{name} does not identify a readable file: {path}")
            normalized_portfolio_paths[name] = path

        history_paths = {
            "POSITIONS_HISTORY_PATH": self.positions_history_path,
            "CASH_HISTORY_PATH": self.cash_history_path,
        }
        supplied_history = {
            name: value for name, value in history_paths.items() if value is not None
        }
        if supplied_history:
            if len(supplied_history) != len(history_paths):
                missing = sorted(set(history_paths) - set(supplied_history))
                raise ValueError(
                    "Proxy realized P&L requires both history paths; missing "
                    + ", ".join(missing)
                    + "."
                )
            if not supplied_portfolio_paths:
                raise ValueError(
                    "POSITIONS_HISTORY_PATH and CASH_HISTORY_PATH require the "
                    "primary portfolio paths as well."
                )
        normalized_history_paths: dict[str, Path | None] = {}
        for name, value in history_paths.items():
            path = _coerce_path(value, name) if value is not None else None
            if path is not None and not path.is_file():
                raise ValueError(f"{name} does not identify a readable file: {path}")
            normalized_history_paths[name] = path

        confidence = validate_finite_number(
            self.tail_risk_confidence_level, "TAIL_RISK_CONFIDENCE_LEVEL"
        )
        if not 0.5 < confidence < 1.0:
            raise ValueError("TAIL_RISK_CONFIDENCE_LEVEL must satisfy 0.5 < alpha < 1.")
        window = self.tail_risk_window
        if window is not None:
            validate_positive_integer(window, "TAIL_RISK_WINDOW")
            if window < 2:
                raise ValueError("TAIL_RISK_WINDOW must be at least 2.")
        stress_catalog_path = (
            _coerce_path(self.stress_catalog_path, "stress_catalog_path")
            if self.stress_catalog_path is not None
            else None
        )
        if stress_catalog_path is not None:
            if not supplied_portfolio_paths:
                raise ValueError(
                    "STRESS_CATALOG_PATH requires the portfolio paths as well."
                )
            if not stress_catalog_path.is_file():
                raise ValueError(
                    "STRESS_CATALOG_PATH does not identify a readable file: "
                    f"{stress_catalog_path}"
                )

        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "tickers", symbols)
        object.__setattr__(self, "start_date", start.isoformat())
        object.__setattr__(self, "end_date", end.isoformat())
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(self, "quantile_method", quantile_method)
        object.__setattr__(self, "downside_target", downside_target)
        object.__setattr__(self, "rolling_min_observations", rolling_min_observations)
        object.__setattr__(self, "output_dir", output_dir)
        object.__setattr__(self, "csv_path", csv_path)
        object.__setattr__(
            self,
            "instrument_registry_path",
            normalized_portfolio_paths["INSTRUMENT_REGISTRY_PATH"],
        )
        object.__setattr__(
            self, "positions_path", normalized_portfolio_paths["POSITIONS_PATH"]
        )
        object.__setattr__(self, "cash_path", normalized_portfolio_paths["CASH_PATH"])
        object.__setattr__(
            self,
            "positions_history_path",
            normalized_history_paths["POSITIONS_HISTORY_PATH"],
        )
        object.__setattr__(
            self, "cash_history_path", normalized_history_paths["CASH_HISTORY_PATH"]
        )
        object.__setattr__(self, "tail_risk_confidence_level", confidence)
        object.__setattr__(self, "stress_catalog_path", stress_catalog_path)

    @property
    def portfolio_enabled(self) -> bool:
        """Whether the complete portfolio-book input set is configured."""
        return self.instrument_registry_path is not None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        values = asdict(self)
        values["tickers"] = list(self.tickers)
        values["quantiles"] = list(self.quantiles)
        for name in _PATH_OPTIONS:
            path_value = getattr(self, name)
            values[name] = str(path_value) if path_value is not None else None
        return values


def _read_config_file(path: Path) -> dict[str, Any]:
    try:
        if path.suffix.lower() == ".json":
            loaded = json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix.lower() == ".toml":
            with path.open("rb") as stream:
                loaded = tomllib.load(stream)
        else:
            raise ValueError("Configuration files must use .toml or .json.")
    except OSError as exc:
        raise ValueError(f"Could not read configuration file {path}: {exc}") from exc
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Invalid configuration file {path}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ValueError("The configuration file must contain an object/table.")
    if "analysis" in loaded:
        analysis = loaded["analysis"]
        if not isinstance(analysis, dict):
            raise ValueError("The 'analysis' configuration must be an object/table.")
        extra_top_level = sorted(key for key in loaded if key != "analysis")
        if extra_top_level:
            raise ValueError(
                "Unexpected top-level configuration key(s) alongside 'analysis': "
                f"{', '.join(extra_top_level)}"
            )
        loaded = analysis
    return loaded


def _resolve_file_path(config_directory: Path, value: object, option_name: str) -> Path:
    """Resolve a path written in a config file against that file's folder.

    A config then means the same thing from any working directory. Absolute
    and ``~`` paths are kept as written.
    """
    path = _coerce_path(value, option_name)
    if path.is_absolute():
        return path
    return Path(os.path.normpath(config_directory / path))


def load_configuration(
    config_path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> AnalysisConfig:
    """Merge defaults, an optional TOML/JSON file, and command-line overrides.

    Relative paths in the file resolve against the file's folder. Relative
    paths given as overrides (command-line flags) resolve against the working
    directory, like any other command-line path.
    """
    values = dict(DEFAULT_CONFIGURATION)
    if config_path is not None:
        path = Path(config_path)
        file_values = _read_config_file(path)
        unknown = sorted(set(file_values) - set(DEFAULT_CONFIGURATION))
        if unknown:
            raise ValueError(f"Unknown configuration option(s): {', '.join(unknown)}")
        for name in _PATH_OPTIONS:
            if file_values.get(name) is not None:
                file_values[name] = _resolve_file_path(
                    path.parent, file_values[name], name
                )
        values.update(file_values)

    if overrides:
        unknown = sorted(set(overrides) - set(DEFAULT_CONFIGURATION))
        if unknown:
            raise ValueError(f"Unknown configuration override(s): {', '.join(unknown)}")
        values.update(
            {key: value for key, value in overrides.items() if value is not None}
        )

    tickers = values["tickers"]
    if isinstance(tickers, str):
        values["tickers"] = tuple(part for part in tickers.split(","))
    elif isinstance(tickers, Sequence):
        values["tickers"] = tuple(tickers)
    else:
        raise ValueError("TICKERS must be a list or a comma-separated string.")
    quantiles = values["quantiles"]
    if isinstance(quantiles, str):
        values["quantiles"] = tuple(part for part in quantiles.split(","))
    elif isinstance(quantiles, Sequence):
        values["quantiles"] = tuple(quantiles)
    else:
        raise ValueError("QUANTILES must be a list or a comma-separated string.")
    for path_name in _PATH_OPTIONS:
        if path_name == "output_dir" or values.get(path_name) is not None:
            values[path_name] = _coerce_path(values.get(path_name), path_name)
    return AnalysisConfig(**values)


__all__ = ["DEFAULT_CONFIGURATION", "AnalysisConfig", "load_configuration"]
