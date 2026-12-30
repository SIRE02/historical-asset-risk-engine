"""Known-value and invariant tests for stress scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from historical_asset_risk.stress import (
    STRESS_CATALOG_SCHEMA_ID,
    STRESS_SCENARIO_SCHEMA_VERSION,
    InstrumentShock,
    StressScenarioError,
    apply_stress,
    canonical_scenario_payload,
    historical_shock_vector,
    load_stress_catalog,
    scenario_content_hash,
)


def _scenario_dict(
    scenario_id: str,
    shocks: dict[str, float],
    *,
    kind: str = "hypothetical",
    version: str = "1",
) -> dict[str, object]:
    shock_objects = [
        InstrumentShock(instrument_id, value) for instrument_id, value in shocks.items()
    ]
    payload = canonical_scenario_payload(
        scenario_id=scenario_id,
        scenario_version=version,
        name=scenario_id,
        kind=kind,
        description="fixture scenario",
        shocks=shock_objects,
    )
    return {**payload, "content_hash": scenario_content_hash(payload)}


def _catalog(tmp_path: Path, scenarios: list[dict[str, object]]) -> Path:
    path = tmp_path / "stress_catalog.json"
    path.write_text(
        json.dumps(
            {
                "schema_id": STRESS_CATALOG_SCHEMA_ID,
                "schema_version": STRESS_SCENARIO_SCHEMA_VERSION,
                "scenarios": scenarios,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_catalog_loads_and_verifies_hashes(tmp_path: Path) -> None:
    catalog = _catalog(
        tmp_path,
        [_scenario_dict("risk-off", {"US_SPY": -0.10, "US_QQQ": -0.05})],
    )
    scenarios = load_stress_catalog(catalog)
    assert len(scenarios) == 1
    assert scenarios[0].scenario_id == "risk-off"
    assert scenarios[0].content_hash.startswith("sha256:")


def test_catalog_rejects_mutated_content_under_same_identity(tmp_path: Path) -> None:
    scenario = _scenario_dict("risk-off", {"US_SPY": -0.10})
    # keep the original hash but change the shock magnitude
    scenario["shocks"] = [{"instrument_id": "US_SPY", "simple_return_shock": -0.30}]
    catalog = _catalog(tmp_path, [scenario])
    with pytest.raises(StressScenarioError, match="content hash does not match"):
        load_stress_catalog(catalog)


def test_catalog_rejects_a_shock_below_total_loss(tmp_path: Path) -> None:
    total_loss = _catalog(tmp_path, [_scenario_dict("wipeout", {"US_SPY": -1.0})])
    assert load_stress_catalog(total_loss)[0].shocks[0].simple_return_shock == -1.0

    beyond = _catalog(tmp_path, [_scenario_dict("impossible", {"US_SPY": -1.2})])
    with pytest.raises(StressScenarioError, match="cannot fall below -1"):
        load_stress_catalog(beyond)


def _with_sessions(
    scenario_id: str, kind: str, start: object, end: object
) -> dict[str, object]:
    shocks = [InstrumentShock("US_SPY", -0.1)]
    payload = canonical_scenario_payload(
        scenario_id=scenario_id,
        scenario_version="1",
        name=scenario_id,
        kind=kind,
        description="fixture scenario",
        shocks=shocks,
        session_start=None if start is None else str(start),
        session_end=None if end is None else str(end),
    )
    scenario = {**payload, "content_hash": scenario_content_hash(payload)}
    # Store the raw values, so a non-string date reaches the loader as written.
    return {**scenario, "session_start": start, "session_end": end}


def test_historical_session_range_is_validated(tmp_path: Path) -> None:
    valid = _catalog(
        tmp_path, [_with_sessions("crash", "historical", "2008-10-06", "2008-10-10")]
    )
    scenario = load_stress_catalog(valid)[0]
    assert (scenario.session_start, scenario.session_end) == (
        "2008-10-06",
        "2008-10-10",
    )

    rejected = [
        (_with_sessions("x", "historical", None, None), "needs session_start"),
        (_with_sessions("x", "hypothetical", "2008-10-06", None), "or neither"),
        (_with_sessions("x", "historical", "banana", "2008-10-10"), "YYYY-MM-DD"),
        (_with_sessions("x", "historical", "20081006", "2008-10-10"), "YYYY-MM-DD"),
        (_with_sessions("x", "historical", "2008-10-10", "2008-10-06"), "is after"),
    ]
    for scenario_dict, message in rejected:
        with pytest.raises(StressScenarioError, match=message):
            load_stress_catalog(_catalog(tmp_path, [scenario_dict]))

    # A hypothetical scenario may omit the range entirely.
    hypothetical = _catalog(tmp_path, [_with_sessions("y", "hypothetical", None, None)])
    assert load_stress_catalog(hypothetical)[0].session_start is None


def test_catalog_rejects_duplicate_identity(tmp_path: Path) -> None:
    catalog = _catalog(
        tmp_path,
        [
            _scenario_dict("dup", {"US_SPY": -0.1}),
            _scenario_dict("dup", {"US_SPY": -0.2}),
        ],
    )
    with pytest.raises(StressScenarioError, match="Duplicate scenario identity"):
        load_stress_catalog(catalog)


def test_apply_stress_known_values_and_contribution_reconciliation(
    tmp_path: Path,
) -> None:
    catalog = load_stress_catalog(
        _catalog(
            tmp_path,
            [_scenario_dict("risk-off", {"US_SPY": -0.10, "US_QQQ": -0.05})],
        )
    )
    result = apply_stress(catalog[0], {"US_SPY": 1000.0, "US_QQQ": -500.0})
    # 1000*-0.10 = -100 ; -500*-0.05 = +25
    assert result.scenario_pnl == pytest.approx(-75.0)
    assert result.scenario_loss == pytest.approx(75.0)
    assert sum(c.scenario_pnl for c in result.contributions) == pytest.approx(-75.0)
    qqq = next(c for c in result.contributions if c.instrument_id == "US_QQQ")
    assert qqq.scenario_pnl == pytest.approx(25.0)  # short exposure reverses the shock


def test_zero_shock_produces_zero_pnl(tmp_path: Path) -> None:
    catalog = load_stress_catalog(
        _catalog(tmp_path, [_scenario_dict("calm", {"US_SPY": 0.0, "US_QQQ": 0.0})])
    )
    result = apply_stress(catalog[0], {"US_SPY": 1000.0, "US_QQQ": -500.0})
    assert result.scenario_pnl == 0.0
    assert result.scenario_loss == 0.0


def test_apply_stress_fails_on_unshocked_held_instrument(tmp_path: Path) -> None:
    catalog = load_stress_catalog(
        _catalog(tmp_path, [_scenario_dict("partial", {"US_SPY": -0.1})])
    )
    with pytest.raises(StressScenarioError, match="does not shock held instrument"):
        apply_stress(catalog[0], {"US_SPY": 1000.0, "US_QQQ": -500.0})


def test_historical_shock_vector_compounds_simple_returns() -> None:
    simple_returns = pd.DataFrame(
        {"US_SPY": [0.1, -0.1], "US_QQQ": [0.0, 0.2]},
        index=pd.to_datetime(["2024-01-03", "2024-01-04"]),
    )
    shock = historical_shock_vector(
        simple_returns, session_start="2024-01-03", session_end="2024-01-04"
    )
    assert shock["US_SPY"] == pytest.approx(1.1 * 0.9 - 1.0)
    assert shock["US_QQQ"] == pytest.approx(1.0 * 1.2 - 1.0)


def test_stress_catalog_rejects_null_and_bool_and_normalizes_int_shocks(
    tmp_path: Path,
) -> None:
    from historical_asset_risk.stress import (
        InstrumentShock,
        canonical_scenario_payload,
        scenario_content_hash,
    )

    # Int and float shocks must hash identically and round-trip through JSON.
    int_payload = canonical_scenario_payload(
        scenario_id="crash",
        scenario_version="1",
        name="Crash",
        kind="hypothetical",
        description="Full wipeout",
        shocks=(InstrumentShock("US_SPY", -1),),
    )
    float_payload = canonical_scenario_payload(
        scenario_id="crash",
        scenario_version="1",
        name="Crash",
        kind="hypothetical",
        description="Full wipeout",
        shocks=(InstrumentShock("US_SPY", -1.0),),
    )
    assert scenario_content_hash(int_payload) == scenario_content_hash(float_payload)
    int_entry = dict(int_payload, content_hash=scenario_content_hash(int_payload))
    int_entry["shocks"] = [{"instrument_id": "US_SPY", "simple_return_shock": -1}]
    loaded = load_stress_catalog(_catalog(tmp_path, [int_entry]))
    assert loaded[0].shocks[0].simple_return_shock == -1.0

    # JSON null for scenario_id or instrument_id must fail instead of becoming "None".
    null_id = _scenario_dict("x", {"US_SPY": -0.1})
    null_id["scenario_id"] = None
    with pytest.raises(StressScenarioError, match="scenario_id"):
        load_stress_catalog(_catalog(tmp_path, [null_id]))

    bool_shock = _scenario_dict("bool-shock", {"US_SPY": -0.1})
    bool_shock["shocks"] = [{"instrument_id": "US_SPY", "simple_return_shock": True}]
    with pytest.raises(StressScenarioError, match="not a finite number"):
        load_stress_catalog(_catalog(tmp_path, [bool_shock]))


def test_direct_stress_scenario_and_apply_stress_enforce_validation() -> None:
    from historical_asset_risk.contracts import PortfolioCalendarError
    from historical_asset_risk.market_calendar import resolve_market_calendar
    from historical_asset_risk.stress import StressScenario

    # Duplicate instrument shocks fail instead of silently overwriting.
    dup_shocks = (InstrumentShock("US_SPY", -0.5), InstrumentShock("US_SPY", 0.1))
    dup_payload = canonical_scenario_payload(
        scenario_id="dup",
        scenario_version="1",
        name="dup",
        kind="hypothetical",
        description="",
        shocks=dup_shocks,
    )
    with pytest.raises(StressScenarioError, match="more than once"):
        StressScenario(
            scenario_id="dup",
            scenario_version="1",
            name="dup",
            kind="hypothetical",
            description="",
            shocks=dup_shocks,
            content_hash=scenario_content_hash(dup_payload),
        )

    # Shocks below -1, non-finite shocks (even unheld inf), and mismatched hashes fail.
    valid_shocks = (InstrumentShock("US_SPY", -0.1),)
    valid_payload = canonical_scenario_payload(
        scenario_id="ok",
        scenario_version="1",
        name="ok",
        kind="hypothetical",
        description="",
        shocks=valid_shocks,
    )
    with pytest.raises(StressScenarioError, match="content hash does not match"):
        StressScenario(
            scenario_id="ok",
            scenario_version="1",
            name="ok",
            kind="hypothetical",
            description="",
            shocks=valid_shocks,
            content_hash="sha256:bad",
        )
    with pytest.raises(StressScenarioError, match="cannot fall below -1"):
        below_payload = canonical_scenario_payload(
            scenario_id="bad",
            scenario_version="1",
            name="bad",
            kind="hypothetical",
            description="",
            shocks=(InstrumentShock("US_SPY", -1.5),),
        )
        StressScenario(
            scenario_id="bad",
            scenario_version="1",
            name="bad",
            kind="hypothetical",
            description="",
            shocks=(InstrumentShock("US_SPY", -1.5),),
            content_hash=scenario_content_hash(below_payload),
        )
    with pytest.raises(StressScenarioError, match="not finite"):
        StressScenario(
            scenario_id="inf-unheld",
            scenario_version="1",
            name="inf-unheld",
            kind="hypothetical",
            description="",
            shocks=(
                InstrumentShock("US_SPY", -0.1),
                InstrumentShock("US_UNHELD", float("inf")),
            ),
            content_hash="sha256:ignored",
        )

    # Boolean currency exposures are rejected by apply_stress.
    valid = StressScenario(
        scenario_id="ok",
        scenario_version="1",
        name="ok",
        kind="hypothetical",
        description="",
        shocks=valid_shocks,
        content_hash=scenario_content_hash(valid_payload),
    )
    with pytest.raises(StressScenarioError, match="not a finite number"):
        apply_stress(valid, {"US_SPY": True})  # type: ignore[dict-item]

    # historical_shock_vector checks endpoints and optional calendar continuity.
    gapped = pd.DataFrame(
        {"US_SPY": [0.1, -0.1]},
        index=pd.to_datetime(["2024-01-03", "2024-01-05"]),
    )
    with pytest.raises(PortfolioCalendarError, match="skip XNYS session"):
        historical_shock_vector(
            gapped,
            session_start="2024-01-03",
            session_end="2024-01-05",
            calendar=resolve_market_calendar("XNYS"),
        )
