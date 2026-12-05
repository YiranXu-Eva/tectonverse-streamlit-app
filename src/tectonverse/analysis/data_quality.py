"""Deterministic quality checks for selected geoscience fields."""

from __future__ import annotations

from typing import Any

import numpy as np


def _serializable_missing_value(value: Any) -> Any:
    """Convert declared missing-value metadata to JSON-friendly values."""
    array = np.asarray(value)
    if array.ndim == 0:
        scalar = array.item()
        return scalar if isinstance(scalar, (str, int, float, bool)) else str(scalar)
    return [_serializable_missing_value(item) for item in array.ravel()]


def inspect_data_quality(field: Any) -> dict[str, Any]:
    """Inspect invalid values, declared missing values, and map coordinates."""
    values = np.asarray(field.values, dtype=float)
    total_count = int(values.size)
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())
    finite_mask = np.isfinite(values)
    valid_count = int(finite_mask.sum())
    valid_values = values[finite_mask]

    if valid_count:
        data_min = float(valid_values.min())
        data_max = float(valid_values.max())
        data_mean = float(valid_values.mean())
        data_std = float(valid_values.std())
        data_range = data_max - data_min
        scale = max(abs(data_mean), abs(data_min), abs(data_max), 1.0)
        constant_field = bool(data_range == 0.0)
        nearly_constant_field = bool(
            not constant_field and data_range <= max(1e-12, scale * 1e-10)
        )
    else:
        data_min = data_max = data_mean = data_std = None
        constant_field = False
        nearly_constant_field = False

    declared_missing_values = []
    for source in (getattr(field, "attrs", {}), getattr(field, "encoding", {})):
        for key in ("_FillValue", "missing_value"):
            if key in source and source[key] is not None:
                entry = {
                    "attribute": key,
                    "value": _serializable_missing_value(source[key]),
                }
                if entry not in declared_missing_values:
                    declared_missing_values.append(entry)

    coordinate_checks = {}
    coordinate_issue_count = 0
    for name in field.dims:
        if name not in field.coords:
            coordinate_checks[name] = {
                "status": "missing",
                "message": "Dimension has no coordinate values.",
            }
            coordinate_issue_count += 1
            continue

        coordinate = np.asarray(field.coords[name].values)
        numeric = np.issubdtype(coordinate.dtype, np.number)
        if numeric:
            numeric_values = coordinate.astype(float)
            finite_coordinate = numeric_values[np.isfinite(numeric_values)]
            coord_min = float(finite_coordinate.min()) if finite_coordinate.size else None
            coord_max = float(finite_coordinate.max()) if finite_coordinate.size else None
            invalid_count = int((~np.isfinite(numeric_values)).sum())
        else:
            coord_min = str(coordinate.min()) if coordinate.size else None
            coord_max = str(coordinate.max()) if coordinate.size else None
            invalid_count = 0

        duplicate_count = int(coordinate.size - np.unique(coordinate).size)
        differences = np.diff(coordinate) if numeric and coordinate.size > 1 else np.array([])
        if differences.size == 0:
            monotonic = "single_value"
        elif np.all(differences > 0):
            monotonic = "increasing"
        elif np.all(differences < 0):
            monotonic = "decreasing"
        else:
            monotonic = "not_monotonic"

        passed = duplicate_count == 0 and invalid_count == 0 and monotonic != "not_monotonic"
        if not passed:
            coordinate_issue_count += 1
        coordinate_checks[name] = {
            "status": "passed" if passed else "warning",
            "min": coord_min,
            "max": coord_max,
            "count": int(coordinate.size),
            "duplicate_count": duplicate_count,
            "invalid_count": invalid_count,
            "monotonic": monotonic,
        }

    issues = []
    if nan_count:
        issues.append(
            {
                "type": "data_quality",
                "severity": "warning",
                "message": f"{nan_count} missing (NaN) values were excluded from calculations.",
            }
        )
    if inf_count:
        issues.append(
            {
                "type": "data_quality",
                "severity": "warning",
                "message": f"{inf_count} infinite values were excluded from calculations.",
            }
        )
    if constant_field or nearly_constant_field:
        issues.append(
            {
                "type": "data_quality",
                "severity": "warning",
                "message": "The selected field is constant or nearly constant.",
            }
        )
    if coordinate_issue_count:
        issues.append(
            {
                "type": "coordinate_quality",
                "severity": "warning",
                "message": f"{coordinate_issue_count} coordinate checks need attention.",
            }
        )

    return {
        "status": "passed" if not issues else "warning",
        "total_value_count": total_count,
        "valid_value_count": valid_count,
        "nan_count": nan_count,
        "nan_ratio": float(nan_count / total_count) if total_count else 0.0,
        "inf_count": inf_count,
        "invalid_value_count": nan_count + inf_count,
        "min": data_min,
        "max": data_max,
        "mean": data_mean,
        "std": data_std,
        "declared_missing_values": declared_missing_values,
        "constant_field": constant_field,
        "nearly_constant_field": nearly_constant_field,
        "coordinate_checks": coordinate_checks,
        "issues": issues,
        "invalid_handling": "NaN, Inf, and decoded declared missing values are excluded from numerical analysis.",
    }
