"""Robust detection of potential statistical extremes in 2D fields."""

from __future__ import annotations

from typing import Any

import numpy as np


MAD_SCALE = 0.6744897501960817


def _region_summary(field: Any, mask: np.ndarray, values: np.ndarray, high: bool) -> dict[str, Any] | None:
    """Summarize the approximate map region occupied by an extreme mask."""
    rows, columns = np.where(mask)
    if rows.size == 0:
        return None

    latitudes = np.asarray(field.coords["latitude"].values, dtype=float)[rows]
    longitudes = np.asarray(field.coords["longitude"].values, dtype=float)[columns]
    extreme_values = values[mask]
    order = np.argsort(extreme_values)
    if high:
        order = order[::-1]
    sample_indices = order[:5]

    return {
        "latitude_range": [float(latitudes.min()), float(latitudes.max())],
        "longitude_range": [float(longitudes.min()), float(longitudes.max())],
        "approximate_center": {
            "latitude": float(latitudes.mean()),
            "longitude": float(longitudes.mean()),
        },
        "sample_locations": [
            {
                "latitude": float(latitudes[index]),
                "longitude": float(longitudes[index]),
                "value": float(extreme_values[index]),
            }
            for index in sample_indices
        ],
    }


def detect_statistical_extremes(
    field: Any,
    *,
    mad_threshold: float = 3.5,
    iqr_multiplier: float = 1.5,
) -> dict[str, Any]:
    """Flag finite extremes without deleting or modifying original values.

    Modified z-scores based on the median absolute deviation (MAD) are used by
    default. IQR fences are used only when MAD collapses to zero.
    """
    values = np.asarray(field.values, dtype=float)
    finite_mask = np.isfinite(values)
    valid_values = values[finite_mask]
    if valid_values.size == 0:
        raise ValueError("The selected field contains no finite values for outlier analysis.")

    median = float(np.median(valid_values))
    mad = float(np.median(np.abs(valid_values - median)))
    q1, q3 = (float(value) for value in np.percentile(valid_values, [25, 75]))
    iqr = q3 - q1

    if mad > np.finfo(float).eps * max(abs(median), 1.0):
        method = "MAD-based modified z-score"
        threshold = float(mad_threshold)
        robust_z = np.full(values.shape, np.nan, dtype=float)
        robust_z[finite_mask] = MAD_SCALE * (values[finite_mask] - median) / mad
        high_mask = finite_mask & (robust_z > threshold)
        low_mask = finite_mask & (robust_z < -threshold)
        lower_threshold = median - threshold * mad / MAD_SCALE
        upper_threshold = median + threshold * mad / MAD_SCALE
    elif iqr > 0:
        method = "IQR fence fallback"
        threshold = float(iqr_multiplier)
        lower_threshold = q1 - threshold * iqr
        upper_threshold = q3 + threshold * iqr
        high_mask = finite_mask & (values > upper_threshold)
        low_mask = finite_mask & (values < lower_threshold)
    else:
        method = "Constant-field check"
        threshold = 0.0
        lower_threshold = upper_threshold = median
        high_mask = np.zeros(values.shape, dtype=bool)
        low_mask = np.zeros(values.shape, dtype=bool)

    high_count = int(high_mask.sum())
    low_count = int(low_mask.sum())
    extreme_count = high_count + low_count
    high_values = values[high_mask]
    low_values = values[low_mask]

    high_grid = field.copy(data=high_mask.astype(float))
    low_grid = field.copy(data=low_mask.astype(float))
    high_grid.attrs = {}
    low_grid.attrs = {}

    return {
        "method": method,
        "threshold": threshold,
        "median": median,
        "mad": mad,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_value_threshold": float(lower_threshold),
        "upper_value_threshold": float(upper_threshold),
        "extreme_high_count": high_count,
        "extreme_low_count": low_count,
        "extreme_count": extreme_count,
        "extreme_ratio": float(extreme_count / valid_values.size),
        "extreme_high_range": (
            [float(high_values.min()), float(high_values.max())]
            if high_count
            else None
        ),
        "extreme_low_range": (
            [float(low_values.min()), float(low_values.max())]
            if low_count
            else None
        ),
        "high_region": _region_summary(field, high_mask, values, high=True),
        "low_region": _region_summary(field, low_mask, values, high=False),
        "interpretation": (
            "Finite statistical extremes are retained and flagged because they may "
            "represent meaningful geological structure rather than bad data."
        ),
        "invalid_values_removed": False,
        "finite_extremes_preserved": True,
        "high_mask": high_grid,
        "low_mask": low_grid,
    }
