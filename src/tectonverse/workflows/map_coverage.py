"""Select a fully observed map extent without filling missing scientific data."""

from __future__ import annotations

from typing import Any

import numpy as np


def _largest_valid_rectangle(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return inclusive row/column bounds of the largest all-valid rectangle."""

    heights = np.zeros(mask.shape[1], dtype=int)
    best_area = 0
    best_bounds = None
    for bottom, row in enumerate(mask):
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for right in range(mask.shape[1] + 1):
            height = int(heights[right]) if right < mask.shape[1] else 0
            left = right
            while stack and stack[-1][1] > height:
                start, previous_height = stack.pop()
                area = previous_height * (right - start)
                if area > best_area:
                    best_area = area
                    best_bounds = (bottom - previous_height + 1, bottom, start, right - 1)
                left = start
            if not stack or stack[-1][1] < height:
                stack.append((left, height))
    return best_bounds


def select_map_coverage(field: Any, mode: str = "full") -> tuple[Any, dict[str, Any]]:
    """Keep the full field or crop to its largest fully observed rectangle.

    Cropping changes the analyzed geographic subset, so callers must show the
    applied extent to the user and re-run analysis. No values or NaNs are filled.
    """

    if mode not in {"full", "complete_coverage"}:
        raise ValueError("Map extent must be 'full' or 'complete_coverage'.")
    if tuple(field.dims) != ("latitude", "longitude"):
        raise ValueError("Map coverage selection requires a latitude-longitude grid.")
    mask = np.isfinite(np.asarray(field.values, dtype=float))
    valid_count = int(mask.sum())
    if not valid_count:
        raise ValueError("The selected map field has no valid values.")
    total_count = int(mask.size)
    latitudes = np.asarray(field.latitude.values, dtype=float)
    longitudes = np.asarray(field.longitude.values, dtype=float)

    def region(array: Any) -> list[float]:
        return [float(array.longitude.min()), float(array.longitude.max()),
                float(array.latitude.min()), float(array.latitude.max())]

    edge_missing = bool(
        (~mask[0]).any() or (~mask[-1]).any()
        or (~mask[:, 0]).any() or (~mask[:, -1]).any()
    )
    bounds = _largest_valid_rectangle(mask) if valid_count < total_count else None
    if bounds is None:
        proposed_region = region(field)
        proposed_valid_fraction = 1.0
    else:
        top, bottom, left, right = bounds
        proposed_region = [float(min(longitudes[left], longitudes[right])),
                           float(max(longitudes[left], longitudes[right])),
                           float(min(latitudes[top], latitudes[bottom])),
                           float(max(latitudes[top], latitudes[bottom]))]
        proposed_valid_fraction = (bottom - top + 1) * (right - left + 1) / valid_count

    applied = mode == "complete_coverage" and bounds is not None
    if applied and proposed_valid_fraction < 0.5:
        raise ValueError(
            "A complete-coverage rectangle would discard more than half of the valid "
            "data. Use the full extent and show the no-data footprint instead."
        )
    if applied:
        top, bottom, left, right = bounds
        selected = field.isel(
            latitude=slice(top, bottom + 1),
            longitude=slice(left, right + 1),
        )
        if not np.isfinite(selected.values).all():
            raise RuntimeError("The selected map rectangle still contains missing values.")
    else:
        selected = field

    report = {
        "mode": mode,
        "applied": applied,
        "source_region": region(field),
        "plot_region": region(selected),
        "proposed_complete_region": proposed_region,
        "applied_index_bounds": list(bounds) if applied else None,
        "source_valid_count": valid_count,
        "source_missing_count": total_count - valid_count,
        "source_missing_fraction": (total_count - valid_count) / total_count,
        "retained_valid_fraction": proposed_valid_fraction if applied else 1.0,
        "edge_missing": edge_missing,
        "surface_type": field.attrs.get("tectonverse_surface_type"),
        "scientific_values_filled": False,
    }
    return selected, report
