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


@pytest.mark.parametrize("plot", ["plot_return_kurtosis", "plot_return_skewness"])
def test_return_shape_charts_write_an_image_for_each_asset(
    tmp_path: Path, plot: str
) -> None:
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        rng.standard_t(4, size=(300, 3)) * 0.01, columns=["SPY", "QQQ", "TLT"]
    )
    path = tmp_path / "chart.png"

    getattr(visualizations, plot)(returns, _summary(list(returns)), path)

    assert path.stat().st_size > 0


@pytest.mark.parametrize("plot", ["plot_return_kurtosis", "plot_return_skewness"])
def test_return_shape_charts_tolerate_constant_returns(
    tmp_path: Path, plot: str
) -> None:
    returns = pd.DataFrame({"SPY": [0.01] * 6, "QQQ": [0.0, 0.01, -0.01, 0.02, 0, 0]})
    path = tmp_path / "chart.png"

    getattr(visualizations, plot)(returns, _summary(list(returns)), path)

    assert path.stat().st_size > 0


def test_negative_skew_puts_the_down_curve_above_the_up_curve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(5)
    daily = rng.normal(0, 0.01, size=4000)
    daily[:200] -= 0.06  # a block of crash days gives the left tail
    returns = pd.DataFrame({"SPY": daily})
    captured: dict[str, object] = {}
    original_subplots = visualizations.plt.subplots

    def capture_subplots(*args: object, **kwargs: object) -> tuple[object, object]:
        figure, axes = original_subplots(*args, **kwargs)
        captured["axis"] = axes[0][0]
        return figure, axes

    monkeypatch.setattr(visualizations.plt, "subplots", capture_subplots)

    visualizations.plot_return_skewness(
        returns, _summary(["SPY"]), tmp_path / "skew.png"
    )

    lines = captured["axis"].lines  # normal, down, up
    at_two = 40  # x = 2 standard deviations on the 0..5 grid
    down = lines[1].get_ydata()[at_two]
    up = np.nan_to_num(lines[2].get_ydata()[at_two])  # an empty tail is masked
    assert down > 0.04 > up


def test_return_distribution_is_standardized_to_unit_spread() -> None:
    rng = np.random.default_rng(3)
    values = rng.normal(size=5000)
    grid = np.linspace(-5, 5, 801)

    density = visualizations._gaussian_kde(values, grid)

    assert abs(np.trapezoid(density, grid) - 1.0) < 0.01
    assert abs(density[400] - 0.399) < 0.03


def test_visualizations_guard_empty_inputs_non_finite_and_zero_iqr(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="empty"):
        visualizations.plot_rolling_volatility(pd.DataFrame(), tmp_path / "v.png", 5)
    with pytest.raises(ValueError, match="empty"):
        visualizations.plot_correlation_heatmap(pd.DataFrame(), tmp_path / "c.png")
    with pytest.raises(ValueError, match="At least one"):
        visualizations.plot_return_kurtosis(
            pd.DataFrame(), pd.DataFrame(), tmp_path / "k.png"
        )

    assert visualizations._standardized(pd.Series([1.0, float("inf"), 1.0])) is None
    assert visualizations._standardized(pd.Series([0.1, 0.1, 0.1])) is None

    # Zero-IQR non-constant series falls back to unit std scale in Silverman's rule.
    zero_iqr = np.array([0.0] * 80 + [-5.0, 5.0])
    zero_iqr = (zero_iqr - zero_iqr.mean()) / zero_iqr.std(ddof=1)
    grid = np.linspace(-5, 5, 801)
    density = visualizations._gaussian_kde(zero_iqr, grid)
    assert np.isfinite(density).all()
    assert abs(np.trapezoid(density, grid) - 1.0) < 0.05
