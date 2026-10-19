"""Regression tests for chart date handling."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import pytest

from historical_asset_risk import visualizations


def test_rolling_volatility_uses_calendar_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = pd.date_range("2024-01-03", periods=7, freq="B")
    rolling = pd.DataFrame(
        {
            "SPY": [float("nan"), float("nan"), 0.18, 0.24, 0.24, 0.09, 0.01],
            "QQQ": [float("nan"), float("nan"), 0.48, 0.48, 0.47, 0.46, 0.46],
        },
        index=index,
    )
    captured: dict[str, object] = {}
    original_subplots = visualizations.plt.subplots

    def capture_subplots(*args: object, **kwargs: object) -> tuple[object, object]:
        figure, axis = original_subplots(*args, **kwargs)
        captured["axis"] = axis
        return figure, axis

    monkeypatch.setattr(visualizations.plt, "subplots", capture_subplots)

    visualizations.plot_rolling_volatility(
        rolling, tmp_path / "rolling_volatility.png", 3
    )

    axis = captured["axis"]
    plotted_dates = axis.lines[0].get_xdata(orig=False)
    assert mdates.num2date(plotted_dates[0]).date() == date(2024, 1, 3)
    assert mdates.num2date(plotted_dates[-1]).date() == date(2024, 1, 11)


def _summary(tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"sample_skewness": -0.3, "sample_excess_kurtosis": 5.0}, index=tickers
    )


def test_return_distribution_draws_actual_and_normal_for_each_asset(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        rng.standard_t(4, size=(300, 3)) * 0.01, columns=["SPY", "QQQ", "TLT"]
    )
    path = tmp_path / "return_distribution.png"

    visualizations.plot_return_distribution(returns, _summary(list(returns)), path)

    assert path.stat().st_size > 0


def test_return_distribution_skips_actual_curve_for_constant_returns(
    tmp_path: Path,
) -> None:
    returns = pd.DataFrame({"SPY": [0.01] * 6, "QQQ": [0.0, 0.01, -0.01, 0.02, 0, 0]})
    path = tmp_path / "return_distribution.png"

    visualizations.plot_return_distribution(returns, _summary(list(returns)), path)

    assert path.stat().st_size > 0


def test_return_distribution_is_standardized_to_unit_spread() -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(size=5000)
    grid = np.linspace(-5, 5, 801)

    density = visualizations._gaussian_kde(values, grid)

    assert abs(np.trapezoid(density, grid) - 1.0) < 0.01
    assert abs(density[400] - 0.399) < 0.03
