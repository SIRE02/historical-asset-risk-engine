"""Charts for historical asset volatility, correlation and return-shape outputs."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_rolling_volatility(
    rolling: pd.DataFrame, output_path: Path, window: int
) -> None:
    """Save a labeled annualized rolling-volatility line chart."""
    if rolling.empty:
        raise ValueError("Rolling volatility data is empty.")
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axis = plt.subplots(figsize=(12, 7))
    try:
        dates = pd.to_datetime(rolling.index).to_pydatetime()
        for ticker in rolling.columns:
            axis.plot(dates, rolling[ticker], linewidth=1.35, label=str(ticker))
        axis.set_title(
            f"{window}-Day Rolling Annualized Volatility", pad=14, weight="bold"
        )
        axis.set_xlabel("Date")
        axis.set_ylabel("Annualized volatility")
        axis.yaxis.set_major_formatter(lambda value, _position: f"{value:.0%}")
        axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
        axis.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(axis.xaxis.get_major_locator())
        )
        axis.legend(title="Ticker", frameon=True, ncols=2)
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def plot_correlation_heatmap(correlations: pd.DataFrame, output_path: Path) -> None:
    """Save a labeled Pearson-correlation heatmap."""
    if correlations.empty:
        raise ValueError("Correlation matrix is empty.")
    sns.set_theme(style="white", context="notebook")
    size = max(7, 1.2 * len(correlations))
    figure, axis = plt.subplots(figsize=(size, size - 0.5))
    try:
        sns.heatmap(
            correlations,
            annot=True,
            fmt=".2f",
            cmap="vlag",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.7,
            cbar_kws={"label": "Pearson correlation", "shrink": 0.82},
            ax=axis,
        )
        axis.set_title("Correlation of Daily Log Returns", pad=14, weight="bold")
        axis.set_xlabel("")
        axis.set_ylabel("")
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def _gaussian_kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density of standardized values with a robust bandwidth."""
    spread = float(np.subtract(*np.percentile(values, [75, 25]))) / 1.34
    scale = min(1.0, spread) if spread > 0 else 1.0
    bandwidth = max(0.9 * scale * len(values) ** -0.2, 0.05)
    density = np.zeros_like(grid)
    for chunk in np.array_split(values, max(1, len(values) // 200)):
        scaled = (grid[:, None] - chunk[None, :]) / bandwidth
        density += np.exp(-0.5 * scaled**2).sum(axis=1)
    return density / (len(values) * bandwidth * np.sqrt(2 * np.pi))


def _standardized(returns: pd.Series) -> np.ndarray | None:
    """Return values as standard deviations from the mean, or None if constant."""
    raw = returns.dropna().to_numpy(dtype=float)
    values = raw[np.isfinite(raw)]
    if len(values) <= 1 or float(np.ptp(values)) == 0.0:
        return None
    spread = float(values.std(ddof=1))
    if not np.isfinite(spread) or spread <= 0:
        return None
    return (values - values.mean()) / spread


def _panel_grid(count: int) -> tuple[Figure, list[Axes]]:
    """Create a two-column grid of panels, hiding any that are left unused."""
    if count <= 0:
        raise ValueError("At least one asset series is required for plotting.")
    sns.set_theme(style="white", context="notebook")
    columns = min(2, count)
    rows = -(-count // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(5.8 * columns, 4.2 * rows), squeeze=False
    )
    panels: list[Axes] = list(axes.ravel())
    for axis in panels[count:]:
        axis.set_visible(False)
    return figure, panels[:count]


def plot_return_kurtosis(
    log_returns: pd.DataFrame, return_summary: pd.DataFrame, output_path: Path
) -> None:
    """Save each asset's standardized return density against the normal curve.

    Returns are rescaled to standard deviations, so the two curves share a mean
    and spread and differ only in shape. The excess kurtosis in each panel title
    is the ``return_summary.csv`` value.
    """
    tickers = list(log_returns.columns)
    figure, panels = _panel_grid(len(tickers))
    try:
        grid = np.linspace(-5, 5, 801)
        normal = np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi)
        for axis, ticker in zip(panels, tickers, strict=True):
            axis.plot(grid, normal, color="#2f7fdc", linewidth=2, label="Normal")
            axis.fill_between(grid, normal, color="#2f7fdc", alpha=0.12)
            standardized = _standardized(log_returns[ticker])
            if standardized is not None:
                density = _gaussian_kde(standardized, grid)
                axis.plot(grid, density, color="#f26b38", linewidth=2, label="Actual")
                axis.fill_between(grid, density, color="#f26b38", alpha=0.12)
            kurtosis = return_summary.at[ticker, "sample_excess_kurtosis"]
            axis.set_title(f"{ticker}: excess kurtosis {kurtosis:.1f}", weight="bold")
            axis.set_xlim(-5, 5)
            axis.set_ylim(bottom=0)
            axis.set_yticks([])
            axis.set_xlabel("Daily log return (standard deviations)")
            axis.legend(frameon=False, loc="upper left")
            sns.despine(ax=axis, left=True)
        figure.suptitle("Kurtosis: Return Distribution vs Normal", weight="bold")
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def plot_return_skewness(
    log_returns: pd.DataFrame, return_summary: pd.DataFrame, output_path: Path
) -> None:
    """Save each asset's share of days beyond a move, separately for down and up.

    For a move of ``x`` standard deviations the chart shows the share of days
    that fell by at least ``x`` against the share that rose by at least ``x``.
    A symmetric distribution has equal curves; negative skew puts the down
    curve above the up curve. The skewness in each panel title is the
    ``return_summary.csv`` value.
    """
    tickers = list(log_returns.columns)
    figure, panels = _panel_grid(len(tickers))
    try:
        sizes = np.linspace(0, 5, 101)
        normal = np.array([math.erfc(size / math.sqrt(2)) / 2 for size in sizes])
        for axis, ticker in zip(panels, tickers, strict=True):
            axis.plot(
                sizes,
                normal,
                color="#888888",
                linestyle="--",
                linewidth=1.5,
                label="Normal",
            )
            standardized = _standardized(log_returns[ticker])
            if standardized is not None:
                for sign, color, label in (
                    (-1, "#c0392b", "Down: fell by at least x"),
                    (1, "#2e7d32", "Up: rose by at least x"),
                ):
                    share = np.array(
                        [(sign * standardized >= size).mean() for size in sizes]
                    )
                    axis.plot(
                        sizes,
                        np.where(share > 0, share, np.nan),
                        color=color,
                        linewidth=2,
                        label=label,
                    )
            skew = return_summary.at[ticker, "sample_skewness"]
            axis.set_title(f"{ticker}: skewness {skew:.2f}", weight="bold")
            axis.set_yscale("log")
            axis.set_ylim(1e-4, 1)
            axis.set_xlim(0, 5)
            axis.yaxis.set_major_formatter(lambda value, _position: f"{value:.2%}")
            axis.set_xlabel("Daily move, x (standard deviations)")
            axis.set_ylabel("Share of days")
            axis.legend(frameon=False, loc="lower left", fontsize=9)
            sns.despine(ax=axis)
        figure.suptitle("Skewness: Down Moves vs Up Moves", weight="bold")
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


__all__ = [
    "plot_correlation_heatmap",
    "plot_return_kurtosis",
    "plot_return_skewness",
    "plot_rolling_volatility",
]
