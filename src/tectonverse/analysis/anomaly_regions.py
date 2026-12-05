from __future__ import annotations

from collections import deque

import numpy as np
import xarray as xr


# ============================================================
# Coordinate detection
# ============================================================

def _detect_coordinate_names(data: xr.DataArray):
    """
    Detect longitude and latitude coordinate names.
    """

    longitude_candidates = [
        "lon",
        "longitude",
        "x",
    ]

    latitude_candidates = [
        "lat",
        "latitude",
        "y",
    ]

    lon_name = None
    lat_name = None

    for candidate in longitude_candidates:
        if candidate in data.coords:
            lon_name = candidate
            break

    for candidate in latitude_candidates:
        if candidate in data.coords:
            lat_name = candidate
            break

    if lon_name is None:
        raise ValueError(
            "Longitude coordinate not found. "
            f"Available coordinates: {list(data.coords)}"
        )

    if lat_name is None:
        raise ValueError(
            "Latitude coordinate not found. "
            f"Available coordinates: {list(data.coords)}"
        )

    return lon_name, lat_name


# ============================================================
# Prepare 2D field
# ============================================================

def _prepare_2d_field(data: xr.DataArray):
    """
    Convert the input DataArray into latitude x longitude order.
    """

    lon_name, lat_name = _detect_coordinate_names(data)

    lat_dims = data[lat_name].dims
    lon_dims = data[lon_name].dims

    if len(lat_dims) != 1 or len(lon_dims) != 1:
        raise ValueError(
            "Anomaly Region Analyzer v0.1 currently requires "
            "1D latitude and longitude coordinates."
        )

    lat_dim = lat_dims[0]
    lon_dim = lon_dims[0]

    field = data.transpose(
        lat_dim,
        lon_dim,
    )

    if field.ndim != 2:
        raise ValueError(
            "Anomaly Region Analyzer v0.1 requires a 2D field."
        )

    return (
        field,
        lon_name,
        lat_name,
    )


# ============================================================
# Statistical anomaly detection
# ============================================================

def _detect_statistical_anomalies(
    values,
    modified_z_threshold=3.5,
    iqr_multiplier=1.5,
):
    """
    Detect high and low statistical anomalies.

    MAD-based modified z-score is used first.
    IQR is used as a fallback if MAD is zero.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    finite_mask = np.isfinite(values)

    finite_values = values[
        finite_mask
    ]

    if finite_values.size == 0:
        raise ValueError(
            "No finite values found."
        )

    median = float(
        np.median(finite_values)
    )

    absolute_deviation = np.abs(
        finite_values - median
    )

    mad = float(
        np.median(absolute_deviation)
    )

    # --------------------------------------------------------
    # MAD method
    # --------------------------------------------------------

    if mad > 0:

        modified_z = np.full(
            values.shape,
            np.nan,
            dtype=float,
        )

        modified_z[
            finite_mask
        ] = (
            0.67448975
            * (
                values[finite_mask]
                - median
            )
            / mad
        )

        high_mask = (
            finite_mask
            & (
                modified_z
                > modified_z_threshold
            )
        )

        low_mask = (
            finite_mask
            & (
                modified_z
                < -modified_z_threshold
            )
        )

        detection_info = {
            "method": "MAD-based modified z-score",
            "median": median,
            "mad": mad,
            "modified_z_threshold": float(
                modified_z_threshold
            ),
            "iqr_multiplier": None,
            "low_threshold": None,
            "high_threshold": None,
        }

    # --------------------------------------------------------
    # IQR fallback
    # --------------------------------------------------------

    else:

        q25 = float(
            np.percentile(
                finite_values,
                25,
            )
        )

        q75 = float(
            np.percentile(
                finite_values,
                75,
            )
        )

        iqr = q75 - q25

        low_threshold = (
            q25
            - iqr_multiplier * iqr
        )

        high_threshold = (
            q75
            + iqr_multiplier * iqr
        )

        high_mask = (
            finite_mask
            & (
                values
                > high_threshold
            )
        )

        low_mask = (
            finite_mask
            & (
                values
                < low_threshold
            )
        )

        modified_z = None

        detection_info = {
            "method": "IQR",
            "median": median,
            "mad": mad,
            "modified_z_threshold": None,
            "iqr_multiplier": float(
                iqr_multiplier
            ),
            "low_threshold": float(
                low_threshold
            ),
            "high_threshold": float(
                high_threshold
            ),
        }

    return (
        high_mask,
        low_mask,
        modified_z,
        detection_info,
    )


# ============================================================
# Connected components
# ============================================================

def _connected_components(mask):
    """
    Find connected regions using 8-neighbour connectivity.
    """

    mask = np.asarray(
        mask,
        dtype=bool,
    )

    n_rows, n_cols = mask.shape

    visited = np.zeros(
        mask.shape,
        dtype=bool,
    )

    directions = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]

    components = []

    for row in range(n_rows):

        for col in range(n_cols):

            if not mask[row, col]:
                continue

            if visited[row, col]:
                continue

            queue = deque()

            queue.append(
                (row, col)
            )

            visited[
                row,
                col,
            ] = True

            component = []

            while queue:

                current_row, current_col = (
                    queue.popleft()
                )

                component.append(
                    (
                        current_row,
                        current_col,
                    )
                )

                for (
                    delta_row,
                    delta_col,
                ) in directions:

                    neighbour_row = (
                        current_row
                        + delta_row
                    )

                    neighbour_col = (
                        current_col
                        + delta_col
                    )

                    if (
                        neighbour_row < 0
                        or neighbour_row >= n_rows
                        or neighbour_col < 0
                        or neighbour_col >= n_cols
                    ):
                        continue

                    if not mask[
                        neighbour_row,
                        neighbour_col,
                    ]:
                        continue

                    if visited[
                        neighbour_row,
                        neighbour_col,
                    ]:
                        continue

                    visited[
                        neighbour_row,
                        neighbour_col,
                    ] = True

                    queue.append(
                        (
                            neighbour_row,
                            neighbour_col,
                        )
                    )

            components.append(
                component
            )

    return components


# ============================================================
# Region description
# ============================================================

def _describe_spatial_pattern(
    n_cells,
):
    """
    Simple deterministic spatial description.
    """

    if n_cells == 1:
        return "isolated point"

    if n_cells <= 4:
        return "small cluster"

    return "localized continuous anomaly"


# ============================================================
# Summarize one anomaly region
# ============================================================

def _summarize_region(
    component,
    values,
    latitudes,
    longitudes,
    anomaly_type,
):
    """
    Calculate statistics for one connected anomaly region.
    """

    rows = np.array(
        [
            item[0]
            for item in component
        ],
        dtype=int,
    )

    cols = np.array(
        [
            item[1]
            for item in component
        ],
        dtype=int,
    )

    region_values = values[
        rows,
        cols,
    ]

    region_latitudes = latitudes[
        rows
    ]

    region_longitudes = longitudes[
        cols
    ]

    # --------------------------------------------------------
    # Peak location
    # --------------------------------------------------------

    if anomaly_type == "high":

        peak_local_index = int(
            np.argmax(
                region_values
            )
        )

    else:

        peak_local_index = int(
            np.argmin(
                region_values
            )
        )

    peak_row = rows[
        peak_local_index
    ]

    peak_col = cols[
        peak_local_index
    ]

    peak_value = float(
        values[
            peak_row,
            peak_col,
        ]
    )

    peak_latitude = float(
        latitudes[
            peak_row
        ]
    )

    peak_longitude = float(
        longitudes[
            peak_col
        ]
    )

    # --------------------------------------------------------
    # Region statistics
    # --------------------------------------------------------

    result = {
        "type": anomaly_type,

        "n_cells": int(
            len(component)
        ),

        "center_latitude": float(
            np.mean(
                region_latitudes
            )
        ),

        "center_longitude": float(
            np.mean(
                region_longitudes
            )
        ),

        "latitude_min": float(
            np.min(
                region_latitudes
            )
        ),

        "latitude_max": float(
            np.max(
                region_latitudes
            )
        ),

        "longitude_min": float(
            np.min(
                region_longitudes
            )
        ),

        "longitude_max": float(
            np.max(
                region_longitudes
            )
        ),

        "value_min": float(
            np.min(
                region_values
            )
        ),

        "value_max": float(
            np.max(
                region_values
            )
        ),

        "value_mean": float(
            np.mean(
                region_values
            )
        ),

        "peak_value": peak_value,

        "peak_latitude": peak_latitude,

        "peak_longitude": peak_longitude,

        "spatial_pattern":
            _describe_spatial_pattern(
                len(component)
            ),

        "grid_indices": [
            (
                int(row),
                int(col),
            )
            for row, col
            in component
        ],
    }

    return result


# ============================================================
# Public function
# ============================================================

def analyze_anomaly_regions(
    data: xr.DataArray,
    modified_z_threshold=3.5,
    iqr_multiplier=1.5,
    min_cells=1,
):
    """
    Detect and summarize spatial anomaly regions.

    Workflow
    --------
    1. Statistical anomaly detection
    2. High / low anomaly masks
    3. 8-neighbour connected components
    4. Region statistics

    Parameters
    ----------
    data
        2D xarray.DataArray.

    modified_z_threshold
        Threshold for MAD-based modified z-score.

    iqr_multiplier
        Multiplier used by the IQR fallback.

    min_cells
        Minimum number of connected grid cells required
        for a region to be retained.

    Returns
    -------
    dict
        Anomaly analysis result.
    """

    if min_cells < 1:
        raise ValueError(
            "min_cells must be at least 1."
        )

    (
        field,
        lon_name,
        lat_name,
    ) = _prepare_2d_field(
        data
    )

    values = np.asarray(
        field.values,
        dtype=float,
    )

    latitudes = np.asarray(
        field[lat_name].values,
        dtype=float,
    )

    longitudes = np.asarray(
        field[lon_name].values,
        dtype=float,
    )

    (
        high_mask,
        low_mask,
        modified_z,
        detection_info,
    ) = _detect_statistical_anomalies(
        values=values,
        modified_z_threshold=modified_z_threshold,
        iqr_multiplier=iqr_multiplier,
    )

    # --------------------------------------------------------
    # Connected components
    # --------------------------------------------------------

    high_components = (
        _connected_components(
            high_mask
        )
    )

    low_components = (
        _connected_components(
            low_mask
        )
    )

    high_components = [
        component
        for component
        in high_components
        if len(component) >= min_cells
    ]

    low_components = [
        component
        for component
        in low_components
        if len(component) >= min_cells
    ]

    # --------------------------------------------------------
    # Region summaries
    # --------------------------------------------------------

    high_regions = [
        _summarize_region(
            component=component,
            values=values,
            latitudes=latitudes,
            longitudes=longitudes,
            anomaly_type="high",
        )
        for component
        in high_components
    ]

    low_regions = [
        _summarize_region(
            component=component,
            values=values,
            latitudes=latitudes,
            longitudes=longitudes,
            anomaly_type="low",
        )
        for component
        in low_components
    ]

    # Strongest high regions first
    high_regions.sort(
        key=lambda region:
            region["peak_value"],
        reverse=True,
    )

    # Strongest low regions first
    low_regions.sort(
        key=lambda region:
            region["peak_value"],
    )

    for index, region in enumerate(
        high_regions,
        start=1,
    ):
        region["region_id"] = (
            f"H{index}"
        )

    for index, region in enumerate(
        low_regions,
        start=1,
    ):
        region["region_id"] = (
            f"L{index}"
        )

    valid_count = int(
        np.sum(
            np.isfinite(values)
        )
    )

    high_point_count = int(
        np.sum(
            high_mask
        )
    )

    low_point_count = int(
        np.sum(
            low_mask
        )
    )

    anomaly_point_count = (
        high_point_count
        + low_point_count
    )

    if valid_count > 0:

        anomaly_ratio = (
            anomaly_point_count
            / valid_count
        )

    else:

        anomaly_ratio = 0.0

    result = {
        "method":
            detection_info[
                "method"
            ],

        "detection_info":
            detection_info,

        "valid_count":
            valid_count,

        "high_point_count":
            high_point_count,

        "low_point_count":
            low_point_count,

        "anomaly_point_count":
            anomaly_point_count,

        "anomaly_ratio":
            float(
                anomaly_ratio
            ),

        "high_region_count":
            len(
                high_regions
            ),

        "low_region_count":
            len(
                low_regions
            ),

        "high_regions":
            high_regions,

        "low_regions":
            low_regions,

        # Keep masks for later map overlays.
        "high_mask":
            high_mask,

        "low_mask":
            low_mask,

        "modified_z":
            modified_z,

        "longitude_name":
            lon_name,

        "latitude_name":
            lat_name,
    }

    return result