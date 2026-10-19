"""Charts for historical asset volatility, correlation and return-shape outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_rolling_volatility(
    rolling: pd.DataFrame, output_path: Path, window: int
) -> None:
    """Save a labeled annualized rolling-volatility line chart."""
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axis = plt.subplots(figsize=(12, 7))
    dates = pd.to_datetime(rolling.index).to_pydatetime()
    for ticker in rolling.columns:
        axis.plot(dates, rolling[ticker], linewidth=1.35, label=str(ticker))
    axis.set_title(f"{window}-Day Rolling Annualized Volatility", pad=14, weight="bold")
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
    plt.close(figure)


def plot_correlation_heatmap(correlations: pd.DataFrame, output_path: Path) -> None:
    """Save a labeled Pearson-correlation heatmap."""
    sns.set_theme(style="white", context="notebook")
    size = max(7, 1.2 * len(correlations))
    figure, axis = plt.subplots(figsize=(size, size - 0.5))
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
    plt.close(figure)


def _gaussian_kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density of standardized values with a robust bandwidth."""
    spread = float(np.subtract(*np.percentile(values, [75, 25]))) / 1.34
    bandwidth = max(0.9 * min(1.0, spread) * len(values) ** -0.2, 0.05)
    density = np.zeros_like(grid)
    for chunk in np.array_split(values, max(1, len(values) // 200)):
        scaled = (grid[:, None] - chunk[None, :]) / bandwidth
        density += np.exp(-0.5 * scaled**2).sum(axis=1)
    return density / (len(values) * bandwidth * np.sqrt(2 * np.pi))


def plot_return_distribution(
    log_returns: pd.DataFrame, return_summary: pd.DataFrame, output_path: Path
) -> None:
    """Save each asset's standardized return density against the normal curve.

    Returns are rescaled to standard deviations, so the two curves share a mean
    and spread and differ only in shape. Skewness and excess kurtosis in the
    panel titles are the ``return_summary.csv`` values.
    """
    sns.set_theme(style="white", context="notebook")
    tickers = list(log_returns.columns)
    columns = min(2, len(tickers))
    rows = -(-len(tickers) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(5.8 * columns, 4.2 * rows), squeeze=False
    )
    grid = np.linspace(-5, 5, 801)
    normal = np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi)
    for axis, ticker in zip(axes.ravel(), tickers, strict=False):
        values = log_returns[ticker].dropna().to_numpy(dtype=float)
        spread = values.std(ddof=1) if len(values) > 1 else 0.0
        axis.plot(grid, normal, color="#2f7fdc", linewidth=2, label="Normal")
        axis.fill_between(grid, normal, color="#2f7fdc", alpha=0.12)
        if spread > 0:
            density = _gaussian_kde((values - values.mean()) / spread, grid)
            axis.plot(grid, density, color="#f26b38", linewidth=2, label="Actual")
            axis.fill_between(grid, density, color="#f26b38", alpha=0.12)
        skew = return_summary.at[ticker, "sample_skewness"]
        kurtosis = return_summary.at[ticker, "sample_excess_kurtosis"]
        axis.set_title(
            f"{ticker}: skewness {skew:.2f}, excess kurtosis {kurtosis:.1f}",
            weight="bold",
            fontsize=11,
        )
        axis.set_xlim(-5, 5)
        axis.set_ylim(bottom=0)
        axis.set_yticks([])
        axis.set_xlabel("Daily log return (standard deviations)")
        axis.legend(frameon=False, loc="upper left")
        sns.despine(ax=axis, left=True)
    for axis in axes.ravel()[len(tickers) :]:
        axis.set_visible(False)
    figure.suptitle("Return Distribution vs Normal", weight="bold")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


__all__ = [
    "plot_correlation_heatmap",
    "plot_return_distribution",
    "plot_rolling_volatility",
]
