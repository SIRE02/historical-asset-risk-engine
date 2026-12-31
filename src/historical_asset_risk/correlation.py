"""Complete-case covariance and Pearson correlation estimators."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from historical_asset_risk.estimation import (
    DEFAULT_ROLLING_WINDOW,
    MINIMUM_SAMPLE_OBSERVATIONS,
    SAMPLE_DDOF,
    validate_rolling_sample,
)


def align_returns(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Keep dates that contain a valid log return for every selected asset."""
    if log_returns.shape[1] < 2:
        raise ValueError("At least two assets are required for correlation analysis.")
    aligned = log_returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if aligned.empty:
        raise ValueError("The aligned return matrix is empty after cleaning.")
    return aligned


def _window_sample_covariance(
    window_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered sample covariance (ddof=1) without mean-square cancellation."""
    is_constant = np.ptp(window_values, axis=0) == 0.0
    centered = window_values - window_values.mean(axis=0, keepdims=True)
    if np.any(is_constant):
        centered[:, is_constant] = 0.0
    covariance = (centered.T @ centered) / (len(window_values) - SAMPLE_DDOF)
    covariance = 0.5 * (covariance + covariance.T)
    if np.any(is_constant):
        covariance[is_constant, :] = 0.0
        covariance[:, is_constant] = 0.0
    return covariance, is_constant


def _window_pearson_correlation(window_values: np.ndarray) -> np.ndarray:
    """Compute centered Pearson correlation with NaN for constant series."""
    covariance, is_constant = _window_sample_covariance(window_values)
    standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    invalid = is_constant | (standard_deviation <= 0.0)
    correlation = np.full_like(covariance, np.nan, dtype=float)
    valid_pairs = np.outer(~invalid, ~invalid)
    if np.any(valid_pairs):
        denominator = np.outer(standard_deviation, standard_deviation)
        correlation[valid_pairs] = np.clip(
            covariance[valid_pairs] / denominator[valid_pairs], -1.0, 1.0
        )
        valid_diag = np.flatnonzero(~invalid)
        correlation[valid_diag, valid_diag] = 1.0
    return correlation


def correlation_matrix(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate Pearson correlation from complete-case daily log returns."""
    aligned = _dependence_sample(log_returns)
    matrix = _window_pearson_correlation(aligned.to_numpy(dtype=float))
    return pd.DataFrame(matrix, index=aligned.columns, columns=aligned.columns)


def covariance_matrix(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate the sample covariance matrix (ddof=1) of daily log returns."""
    aligned = _dependence_sample(log_returns)
    matrix, _ = _window_sample_covariance(aligned.to_numpy(dtype=float))
    return pd.DataFrame(matrix, index=aligned.columns, columns=aligned.columns)


def _dependence_sample(log_returns: pd.DataFrame) -> pd.DataFrame:
    aligned = align_returns(log_returns)
    if len(aligned) < MINIMUM_SAMPLE_OBSERVATIONS:
        raise ValueError(
            "At least two complete return observations are required for "
            "dependence estimation."
        )
    return aligned


def _require_ascending_unique_index(log_returns: pd.DataFrame) -> None:
    if (
        log_returns.index.has_duplicates
        or not log_returns.index.is_monotonic_increasing
    ):
        raise ValueError("Log-return dates must be unique and ascending.")


def rolling_covariance(
    log_returns: pd.DataFrame,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    rolling_min_observations: int | None = None,
) -> pd.DataFrame:
    """Calculate trailing sample covariance without using future observations."""
    _require_ascending_unique_index(log_returns)
    aligned = align_returns(log_returns)
    minimum = validate_rolling_sample(
        len(aligned), rolling_window, rolling_min_observations
    )
    values = aligned.to_numpy(dtype=float)
    row_count, asset_count = values.shape
    output = np.full((row_count * asset_count, asset_count), np.nan, dtype=float)
    for row in range(minimum - 1, row_count):
        start = max(0, row - rolling_window + 1)
        window_cov, _ = _window_sample_covariance(values[start : row + 1])
        output[row * asset_count : (row + 1) * asset_count, :] = window_cov
    index = pd.MultiIndex.from_product(
        [aligned.index, aligned.columns],
        names=[aligned.index.name or "date", "ticker"],
    )
    return pd.DataFrame(output, index=index, columns=aligned.columns)


def rolling_correlation(
    log_returns: pd.DataFrame,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    rolling_min_observations: int | None = None,
) -> pd.DataFrame:
    """Calculate trailing Pearson correlation without future observations."""
    _require_ascending_unique_index(log_returns)
    aligned = align_returns(log_returns)
    minimum = validate_rolling_sample(
        len(aligned), rolling_window, rolling_min_observations
    )
    values = aligned.to_numpy(dtype=float)
    row_count, asset_count = values.shape
    output = np.full((row_count * asset_count, asset_count), np.nan, dtype=float)
    for row in range(minimum - 1, row_count):
        start = max(0, row - rolling_window + 1)
        window_corr = _window_pearson_correlation(values[start : row + 1])
        output[row * asset_count : (row + 1) * asset_count, :] = window_corr
    index = pd.MultiIndex.from_product(
        [aligned.index, aligned.columns],
        names=[aligned.index.name or "date", "ticker"],
    )
    return pd.DataFrame(output, index=index, columns=aligned.columns)


def extreme_correlation_pairs(
    correlations: pd.DataFrame,
) -> tuple[tuple[str, str, float], tuple[str, str, float]]:
    """Return the highest and lowest unique off-diagonal asset pairs."""
    if correlations.shape[0] < 2 or correlations.shape[0] != correlations.shape[1]:
        raise ValueError(
            "A square correlation matrix with at least two assets is required."
        )
    if (
        correlations.index.has_duplicates
        or correlations.columns.has_duplicates
        or list(correlations.index) != list(correlations.columns)
    ):
        raise ValueError(
            "Correlation matrix row and column labels must be unique and "
            "identically ordered."
        )
    mask = np.triu(np.ones(correlations.shape, dtype=bool), k=1)
    pairs = correlations.where(mask).stack()
    if pairs.empty:
        raise ValueError("No off-diagonal correlation pairs are available.")
    highest_pair = cast(tuple[Any, Any], pairs.idxmax())
    lowest_pair = cast(tuple[Any, Any], pairs.idxmin())
    highest = (
        str(highest_pair[0]),
        str(highest_pair[1]),
        float(cast(float, pairs.loc[highest_pair])),
    )
    lowest = (
        str(lowest_pair[0]),
        str(lowest_pair[1]),
        float(cast(float, pairs.loc[lowest_pair])),
    )
    return highest, lowest


__all__ = [
    "align_returns",
    "correlation_matrix",
    "covariance_matrix",
    "extreme_correlation_pairs",
    "rolling_correlation",
    "rolling_covariance",
]
