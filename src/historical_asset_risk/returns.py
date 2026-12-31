"""Vectorized simple-return and logarithmic-return calculations."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pandas as pd

from historical_asset_risk.estimation import (
    DEFAULT_DOWNSIDE_TARGET,
    DEFAULT_QUANTILE_METHOD,
    DEFAULT_QUANTILES,
    MINIMUM_RETURN_SUMMARY_OBSERVATIONS,
    validate_finite_number,
    validate_quantile_method,
    validate_quantiles,
)


def _validate_prices(prices: pd.DataFrame) -> None:
    if prices.empty:
        raise ValueError("The price matrix is empty.")
    # Each return divides a row by the row before it, so newest-first input
    # would silently produce inverted returns rather than fail.
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("Price observation dates must be unique and ascending.")
    if (prices <= 0).any(axis=None):
        raise ValueError("All adjusted prices must be strictly positive.")
    if np.isinf(prices.to_numpy(dtype=float)).any():
        raise ValueError("All adjusted prices must be finite.")


def calculate_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate percentage changes and remove invalid observations."""
    _validate_prices(prices)
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if returns.empty:
        raise ValueError("The simple-return matrix is empty after cleaning.")
    return returns


def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate time-additive log returns and remove invalid observations."""
    _validate_prices(prices)
    returns = cast(pd.DataFrame, np.log(prices / prices.shift(1)))
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if returns.empty:
        raise ValueError("The log-return matrix is empty after cleaning.")
    return returns


def _quantile_column(probability: float) -> str:
    return f"quantile_{probability!r}"


def _sample_skewness_and_kurtosis(series: pd.Series) -> tuple[float, float]:
    """Compute scale-invariant bias-corrected Fisher skewness and excess kurtosis."""
    values = series.dropna().to_numpy(dtype=float)
    count = len(values)
    if count < MINIMUM_RETURN_SUMMARY_OBSERVATIONS:
        return float("nan"), float("nan")
    if float(np.ptp(values)) == 0.0:
        return 0.0, 0.0
    centered = values - float(values.mean())
    scale = float(np.max(np.abs(centered)))
    if not np.isfinite(scale) or scale <= 0.0:
        return 0.0, 0.0
    normalized = centered / scale
    normalized = normalized - float(normalized.mean())
    m2 = float(np.mean(normalized**2))
    if m2 <= 0.0:
        return 0.0, 0.0
    m3 = float(np.mean(normalized**3))
    m4 = float(np.mean(normalized**4))
    skewness = (math.sqrt(count * (count - 1)) / (count - 2)) * (m3 / (m2**1.5))
    excess_kurtosis = ((count - 1) / ((count - 2) * (count - 3))) * (
        (count + 1) * (m4 / (m2**2)) - 3.0 * (count - 1)
    )
    return float(skewness), float(excess_kurtosis)


def summarize_returns(
    log_returns: pd.DataFrame,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    quantile_method: str = DEFAULT_QUANTILE_METHOD,
    downside_target: float = DEFAULT_DOWNSIDE_TARGET,
) -> pd.DataFrame:
    """Describe daily log returns using explicit empirical estimators."""
    if log_returns.empty:
        raise ValueError("Log returns are required for distribution statistics.")
    if np.isinf(log_returns.to_numpy(dtype=float)).any():
        raise ValueError("Log returns must be finite.")
    observation_counts = log_returns.count()
    insufficient = observation_counts.loc[
        observation_counts < MINIMUM_RETURN_SUMMARY_OBSERVATIONS
    ]
    if not insufficient.empty:
        details = ", ".join(
            f"{instrument} ({int(count)})" for instrument, count in insufficient.items()
        )
        raise ValueError(
            f"At least {MINIMUM_RETURN_SUMMARY_OBSERVATIONS} non-missing log-return "
            "observations per instrument are required for bias-corrected skewness "
            "and excess kurtosis; received "
            f"{details}."
        )
    probabilities = validate_quantiles(quantiles)
    method = validate_quantile_method(quantile_method)
    target = validate_finite_number(downside_target, "DOWNSIDE_TARGET")

    summary = log_returns.agg(["count", "mean", "std", "min"]).T.rename(
        columns={
            "count": "observation_count",
            "mean": "mean_daily_return",
            "std": "standard_deviation",
            "min": "minimum_return",
        }
    )
    summary["observation_count"] = observation_counts.astype("int64")
    summary.index.name = "ticker"
    empirical_quantiles = log_returns.quantile(
        list(probabilities), axis="index", interpolation=method
    )
    for probability in probabilities:
        summary[_quantile_column(probability)] = empirical_quantiles.loc[probability]

    shortfalls = (log_returns - target).clip(upper=0.0)
    non_missing_count = log_returns.count()
    summary["median_return"] = log_returns.median()
    summary["maximum_return"] = log_returns.max()
    skewness_values: list[float] = []
    kurtosis_values: list[float] = []
    for column in log_returns.columns:
        skew_val, kurt_val = _sample_skewness_and_kurtosis(log_returns[column])
        skewness_values.append(skew_val)
        kurtosis_values.append(kurt_val)
    summary["sample_skewness"] = pd.Series(
        skewness_values, index=log_returns.columns, dtype=float
    )
    summary["sample_excess_kurtosis"] = pd.Series(
        kurtosis_values, index=log_returns.columns, dtype=float
    )
    summary["downside_deviation"] = np.sqrt(shortfalls.pow(2).sum() / non_missing_count)
    return summary


__all__ = [
    "calculate_log_returns",
    "calculate_simple_returns",
    "summarize_returns",
]
