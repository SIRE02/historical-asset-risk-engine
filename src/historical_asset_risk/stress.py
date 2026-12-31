"""Named historical and hypothetical stress scenarios.

Stress is deliberately separate from probabilistic VaR: a scenario carries no
probability. A scenario applies explicit ``instrument_id`` simple-return shocks
to the current as-of currency exposures:

``scenario_pnl[i] = x[i] * q[i]`` and ``scenario_loss[i] = -scenario_pnl[i]``.

Historical scenarios derive their shocks from observed simple returns over an
explicit session range using the compounding helper
``cumulative_shock[i] = product(1 + simple_return[i, d]) - 1``. Published
``(scenario_id, scenario_version)`` pairs are immutable and content-hashed;
loading a catalog re-verifies every hash. Factor shocks and silent proxies are
out of scope.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from historical_asset_risk.contracts import (
    STRESS_CATALOG_SCHEMA_ID,
    STRESS_SCENARIO_SCHEMA_VERSION,
)
from historical_asset_risk.market_calendar import MarketCalendar
from historical_asset_risk.portfolio_risk import compound_simple_returns

_SCENARIO_KINDS = frozenset({"historical", "hypothetical"})


class StressScenarioError(ValueError):
    """Raised when a stress scenario or catalog violates its contract."""


@dataclass(frozen=True)
class InstrumentShock:
    """One instrument's simple-return shock in a scenario."""

    instrument_id: str
    simple_return_shock: float


@dataclass(frozen=True)
class StressScenario:
    """An immutable, content-hashed named shock to a book."""

    scenario_id: str
    scenario_version: str
    name: str
    kind: str
    description: str
    shocks: tuple[InstrumentShock, ...]
    content_hash: str
    session_start: str | None = None
    session_end: str | None = None

    def __post_init__(self) -> None:
        _validate_stress_scenario(self)


def _validate_stress_scenario(scenario: StressScenario) -> dict[str, float]:
    """Validate scenario metadata, shock invariants, and content hash."""
    scenario_id = (
        scenario.scenario_id.strip() if isinstance(scenario.scenario_id, str) else ""
    )
    scenario_version = (
        scenario.scenario_version.strip()
        if isinstance(scenario.scenario_version, str)
        else ""
    )
    if not scenario_id or not scenario_version:
        raise StressScenarioError(
            "Every scenario needs a scenario_id and scenario_version."
        )
    kind = scenario.kind.strip().lower() if isinstance(scenario.kind, str) else ""
    if kind not in _SCENARIO_KINDS:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} kind must be 'historical' or 'hypothetical'."
        )
    _parse_session_range(
        {"session_start": scenario.session_start, "session_end": scenario.session_end},
        scenario_id,
        kind,
    )
    if not scenario.shocks:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} must list at least one shock."
        )
    shock_by_id: dict[str, float] = {}
    for shock in scenario.shocks:
        instrument_id = (
            shock.instrument_id.strip() if isinstance(shock.instrument_id, str) else ""
        )
        if not instrument_id or instrument_id != shock.instrument_id:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} has a shock with an invalid instrument_id."
            )
        if instrument_id in shock_by_id:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} shocks {instrument_id!r} more than once."
            )
        shock_value = _normalized_shock_float(
            shock.simple_return_shock, scenario_id, instrument_id
        )
        if shock_value < -1.0:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} shock for {instrument_id!r} is "
                f"{shock_value!r}; a simple return cannot fall below -1."
            )
        shock_by_id[instrument_id] = shock_value
    declared_hash = (
        scenario.content_hash.strip() if isinstance(scenario.content_hash, str) else ""
    )
    if not declared_hash:
        raise StressScenarioError(f"Scenario {scenario_id!r} is missing content_hash.")
    payload = canonical_scenario_payload(
        scenario_id=scenario.scenario_id,
        scenario_version=scenario.scenario_version,
        name=scenario.name,
        kind=scenario.kind,
        description=scenario.description,
        shocks=scenario.shocks,
        session_start=scenario.session_start,
        session_end=scenario.session_end,
    )
    expected_hash = scenario_content_hash(payload)
    if declared_hash != expected_hash:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} version {scenario_version!r} content "
            f"hash does not match its declared identity ({declared_hash} != "
            f"{expected_hash})."
        )
    return shock_by_id


def canonical_scenario_payload(
    *,
    scenario_id: str,
    scenario_version: str,
    name: str,
    kind: str,
    description: str,
    shocks: Sequence[InstrumentShock],
    session_start: str | None = None,
    session_end: str | None = None,
) -> dict[str, Any]:
    """Return the canonical dict a scenario's ``content_hash`` is taken over."""
    return {
        "scenario_id": scenario_id,
        "scenario_version": scenario_version,
        "name": name,
        "kind": kind,
        "description": description,
        "session_start": session_start,
        "session_end": session_end,
        "shocks": [
            {
                "instrument_id": shock.instrument_id,
                "simple_return_shock": _normalized_shock_float(
                    shock.simple_return_shock, scenario_id, shock.instrument_id
                ),
            }
            for shock in sorted(shocks, key=lambda item: item.instrument_id)
        ],
    }


def _normalized_shock_float(
    raw_value: object, scenario_id: str, instrument_id: str
) -> float:
    if isinstance(raw_value, bool):
        raise StressScenarioError(
            f"Scenario {scenario_id!r} shock for {instrument_id!r} is not "
            "a finite number."
        )
    try:
        shock_value = float(raw_value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} shock for {instrument_id!r} is not "
            "a finite number."
        ) from exc
    if not math.isfinite(shock_value):
        raise StressScenarioError(
            f"Scenario {scenario_id!r} shock for {instrument_id!r} is not finite."
        )
    return shock_value


def scenario_content_hash(payload: Mapping[str, Any]) -> str:
    """Return the deterministic ``sha256:`` identity of a scenario payload."""
    canonical = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def _parse_shocks(raw: Any, scenario_id: str) -> tuple[InstrumentShock, ...]:
    if not isinstance(raw, list) or not raw:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} must list at least one shock."
        )
    shocks: list[InstrumentShock] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise StressScenarioError(
                f"Scenario {scenario_id!r} has a malformed shock entry."
            )
        raw_id = entry.get("instrument_id")
        instrument_id = raw_id.strip() if isinstance(raw_id, str) else ""
        if not instrument_id:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} has a shock with no instrument_id."
            )
        if instrument_id in seen:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} shocks {instrument_id!r} more than once."
            )
        seen.add(instrument_id)
        if "simple_return_shock" not in entry:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} shock for {instrument_id!r} is not "
                "a finite number."
            )
        shock_value = _normalized_shock_float(
            entry["simple_return_shock"], scenario_id, instrument_id
        )
        if shock_value < -1.0:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} shock for {instrument_id!r} is "
                f"{shock_value!r}; a simple return cannot fall below -1."
            )
        shocks.append(InstrumentShock(instrument_id, shock_value))
    return tuple(shocks)


def _parse_session_date(value: object, field: str, scenario_id: str) -> str:
    text = str(value)
    parsed: date | None
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        parsed = None
    # Exactly YYYY-MM-DD: the string is hashed as written, so a looser form
    # such as "20081006" would be a second spelling of the same identity.
    if parsed is None or parsed.isoformat() != text:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} {field} must be a YYYY-MM-DD date; "
            f"received {value!r}."
        )
    return text


def _parse_session_range(
    raw: Mapping[str, Any], scenario_id: str, kind: str
) -> tuple[str | None, str | None]:
    """Return the scenario's session range, both ends or neither.

    A historical scenario records the sessions its shocks were derived from,
    so it requires both ends. A hypothetical one may omit them.
    """
    start_raw = raw.get("session_start")
    end_raw = raw.get("session_end")
    if start_raw is None and end_raw is None:
        if kind == "historical":
            raise StressScenarioError(
                f"Historical scenario {scenario_id!r} needs session_start and "
                "session_end."
            )
        return None, None
    if start_raw is None or end_raw is None:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} must give both session_start and "
            "session_end, or neither."
        )
    start = _parse_session_date(start_raw, "session_start", scenario_id)
    end = _parse_session_date(end_raw, "session_end", scenario_id)
    if start > end:
        raise StressScenarioError(
            f"Scenario {scenario_id!r} session_start {start} is after "
            f"session_end {end}."
        )
    return start, end


def load_stress_catalog(path: Path) -> tuple[StressScenario, ...]:
    """Load and hash-verify a stress-scenario catalog JSON file."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StressScenarioError(
            f"Could not read stress catalog {path}: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise StressScenarioError("The stress catalog must be a JSON object.")
    if document.get("schema_id") != STRESS_CATALOG_SCHEMA_ID:
        raise StressScenarioError(
            f"Stress catalog schema_id must be {STRESS_CATALOG_SCHEMA_ID!r}."
        )
    if document.get("schema_version") != STRESS_SCENARIO_SCHEMA_VERSION:
        raise StressScenarioError(
            f"Stress catalog schema_version must be {STRESS_SCENARIO_SCHEMA_VERSION!r}."
        )
    raw_scenarios = document.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise StressScenarioError("The stress catalog lists no scenarios.")

    scenarios: list[StressScenario] = []
    identities: set[tuple[str, str]] = set()
    for raw in raw_scenarios:
        if not isinstance(raw, dict):
            raise StressScenarioError("Each scenario must be a JSON object.")
        raw_id = raw.get("scenario_id")
        raw_version = raw.get("scenario_version")
        scenario_id = raw_id.strip() if isinstance(raw_id, str) else ""
        scenario_version = raw_version.strip() if isinstance(raw_version, str) else ""
        if not scenario_id or not scenario_version:
            raise StressScenarioError(
                "Every scenario needs a scenario_id and scenario_version."
            )
        identity = (scenario_id, scenario_version)
        if identity in identities:
            raise StressScenarioError(
                f"Duplicate scenario identity {scenario_id!r} "
                f"version {scenario_version!r}."
            )
        identities.add(identity)
        raw_kind = raw.get("kind")
        kind = raw_kind.strip().lower() if isinstance(raw_kind, str) else ""
        if kind not in _SCENARIO_KINDS:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} kind must be 'historical' or 'hypothetical'."
            )
        raw_name = raw.get("name")
        if raw_name is not None and not isinstance(raw_name, str):
            raise StressScenarioError(f"Scenario {scenario_id!r} name must be text.")
        name = (
            raw_name.strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else scenario_id
        )
        raw_desc = raw.get("description")
        if raw_desc is not None and not isinstance(raw_desc, str):
            raise StressScenarioError(
                f"Scenario {scenario_id!r} description must be text."
            )
        description = raw_desc.strip() if isinstance(raw_desc, str) else ""
        session_start, session_end = _parse_session_range(raw, scenario_id, kind)
        shocks = _parse_shocks(raw.get("shocks"), scenario_id)

        payload = canonical_scenario_payload(
            scenario_id=scenario_id,
            scenario_version=scenario_version,
            name=name,
            kind=kind,
            description=description,
            shocks=shocks,
            session_start=session_start,
            session_end=session_end,
        )
        expected_hash = scenario_content_hash(payload)
        raw_hash = raw.get("content_hash")
        declared_hash = raw_hash.strip() if isinstance(raw_hash, str) else ""
        if not declared_hash:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} is missing content_hash."
            )
        if declared_hash != expected_hash:
            raise StressScenarioError(
                f"Scenario {scenario_id!r} version {scenario_version!r} content "
                f"hash does not match its declared identity ({declared_hash} != "
                f"{expected_hash})."
            )
        scenarios.append(
            StressScenario(
                scenario_id=scenario_id,
                scenario_version=scenario_version,
                name=name,
                kind=kind,
                description=description,
                shocks=shocks,
                content_hash=expected_hash,
                session_start=session_start,
                session_end=session_end,
            )
        )
    return tuple(scenarios)


def historical_shock_vector(
    simple_returns: pd.DataFrame,
    *,
    session_start: str | pd.Timestamp,
    session_end: str | pd.Timestamp,
    calendar: MarketCalendar | None = None,
) -> dict[str, float]:
    """Compounded ``product(1 + r) - 1`` shock per instrument over a session range."""
    compounded = compound_simple_returns(
        simple_returns, start=session_start, end=session_end, calendar=calendar
    )
    return {str(key): float(value) for key, value in compounded.items()}


@dataclass(frozen=True)
class StressContribution:
    """One instrument's linear contribution to a stress result."""

    instrument_id: str
    currency_exposure: float
    simple_return_shock: float
    scenario_pnl: float
    scenario_loss: float


@dataclass(frozen=True)
class StressResult:
    """Deterministic P&L of a book under one named scenario."""

    scenario_id: str
    scenario_version: str
    name: str
    kind: str
    content_hash: str
    scenario_pnl: float
    scenario_loss: float
    contributions: tuple[StressContribution, ...]


def apply_stress(
    scenario: StressScenario,
    currency_exposures: Mapping[str, float],
) -> StressResult:
    """Apply a scenario's shocks to signed base-currency exposures.

    Every held instrument (an entry in ``currency_exposures``) must be shocked
    by the scenario; a held instrument with no shock fails. Scenario shocks for
    instruments the book does not hold contribute zero and are retained for
    audit.
    """
    shock_by_id = _validate_stress_scenario(scenario)
    exposures: dict[str, float] = {}
    for key, raw_value in currency_exposures.items():
        instrument_id = str(key)
        if isinstance(raw_value, bool):
            raise StressScenarioError(
                f"Currency exposure for {instrument_id!r} is not a finite number."
            )
        try:
            exposure = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise StressScenarioError(
                f"Currency exposure for {instrument_id!r} is not a finite number."
            ) from exc
        if not math.isfinite(exposure):
            raise StressScenarioError(
                f"Currency exposure for {instrument_id!r} is not finite."
            )
        exposures[instrument_id] = exposure
    missing = sorted(
        instrument_id for instrument_id in exposures if instrument_id not in shock_by_id
    )
    if missing:
        raise StressScenarioError(
            f"Scenario {scenario.scenario_id!r} does not shock held instrument(s): "
            + ", ".join(missing)
            + "."
        )

    contributions: list[StressContribution] = []
    for instrument_id in sorted(set(exposures) | set(shock_by_id)):
        exposure = exposures.get(instrument_id, 0.0)
        shock = shock_by_id.get(instrument_id, 0.0)
        pnl = exposure * shock
        contributions.append(
            StressContribution(
                instrument_id=instrument_id,
                currency_exposure=exposure,
                simple_return_shock=shock,
                scenario_pnl=pnl,
                scenario_loss=-pnl,
            )
        )
    scenario_pnl = math.fsum(item.scenario_pnl for item in contributions)
    return StressResult(
        scenario_id=scenario.scenario_id,
        scenario_version=scenario.scenario_version,
        name=scenario.name,
        kind=scenario.kind,
        content_hash=scenario.content_hash,
        scenario_pnl=scenario_pnl,
        scenario_loss=-scenario_pnl,
        contributions=tuple(contributions),
    )


__all__ = [
    "STRESS_CATALOG_SCHEMA_ID",
    "STRESS_SCENARIO_SCHEMA_VERSION",
    "InstrumentShock",
    "StressContribution",
    "StressResult",
    "StressScenario",
    "StressScenarioError",
    "apply_stress",
    "canonical_scenario_payload",
    "historical_shock_vector",
    "load_stress_catalog",
    "scenario_content_hash",
]
