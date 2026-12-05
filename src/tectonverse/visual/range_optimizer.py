from __future__ import annotations

from typing import Optional

import numpy as np


# ============================================================
# Scientific reference value
# ============================================================

def _infer_critical_value(
    variable_name: str,
    critical_value: Optional[float] = None,
):
    """
    Infer a scientifically meaningful reference value.

    Examples
    --------
    topography / elevation -> 0
    anomaly / difference   -> 0
    absolute temperature   -> None
    """

    if critical_value is not None:
        return float(critical_value)

    name = variable_name.lower()

    zero_reference_keywords = [
        "topography",
        "elevation",
        "bathymetry",
        "anomaly",
        "difference",
        "perturbation",
        "delta",
    ]

    if any(
        keyword in name
        for keyword in zero_reference_keywords
    ):
        return 0.0

    return None


# ============================================================
# Robust background range
# ============================================================

def _robust_display_limits(
    values,
    quantiles,
):
    """
    Estimate the main background-data display range.

    Isolated extreme values are prevented from automatically
    stretching the entire colorbar.
    """

    data_min = float(
        np.min(values)
    )

    data_max = float(
        np.max(values)
    )

    q01 = quantiles["q01"]
    q25 = quantiles["q25"]
    q75 = quantiles["q75"]
    q99 = quantiles["q99"]

    iqr = q75 - q25

    if iqr <= 0:
        return (
            data_min,
            data_max,
        )

    # --------------------------------------------------------
    # Lower side
    # --------------------------------------------------------

    if (
        q01 - data_min
    ) <= 1.5 * iqr:

        display_min = data_min

    else:

        display_min = q01

    # --------------------------------------------------------
    # Upper side
    # --------------------------------------------------------

    if (
        data_max - q99
    ) <= 1.5 * iqr:

        display_max = data_max

    else:

        display_max = q99

    return (
        float(display_min),
        float(display_max),
    )


# ============================================================
# Spatial anomaly inspection
# ============================================================

def _inspect_anomaly_side(
    regions,
    anomaly_type,
    min_region_cells,
):
    """
    Inspect one side of spatial anomaly regions.

    A region is treated as scientifically meaningful only if
    it contains at least min_region_cells connected cells.
    """

    coherent_regions = [
        region
        for region in regions
        if region.get(
            "n_cells",
            0,
        ) >= min_region_cells
    ]

    if not coherent_regions:

        return {
            "used": False,

            "type":
                anomaly_type,

            "coherent_region_count":
                0,

            "region_ids":
                [],

            "largest_region_cells":
                0,

            "extreme_value":
                None,

            "reason":
                (
                    "No spatially coherent "
                    f"{anomaly_type} anomaly region "
                    "was detected."
                ),
        }

    largest_region_cells = max(
        region["n_cells"]
        for region in coherent_regions
    )

    if anomaly_type == "high":

        extreme_value = max(
            region["peak_value"]
            for region in coherent_regions
        )

    else:

        extreme_value = min(
            region["peak_value"]
            for region in coherent_regions
        )

    return {
        "used": True,

        "type":
            anomaly_type,

        "coherent_region_count":
            len(coherent_regions),

        "region_ids": [
            region.get(
                "region_id",
                "unknown",
            )
            for region in coherent_regions
        ],

        "largest_region_cells":
            int(
                largest_region_cells
            ),

        "extreme_value":
            float(
                extreme_value
            ),

        "reason":
            (
                "Spatially coherent anomaly "
                "region detected; its extreme "
                "value is preserved."
            ),
    }


def _inspect_all_anomalies(
    anomaly_result,
    min_region_cells,
):
    """
    Inspect both high and low spatial anomaly regions.
    """

    if anomaly_result is None:

        return {
            "high": _inspect_anomaly_side(
                regions=[],
                anomaly_type="high",
                min_region_cells=
                    min_region_cells,
            ),

            "low": _inspect_anomaly_side(
                regions=[],
                anomaly_type="low",
                min_region_cells=
                    min_region_cells,
            ),
        }

    high_regions = anomaly_result.get(
        "high_regions",
        [],
    )

    low_regions = anomaly_result.get(
        "low_regions",
        [],
    )

    return {
        "high": _inspect_anomaly_side(
            regions=high_regions,
            anomaly_type="high",
            min_region_cells=
                min_region_cells,
        ),

        "low": _inspect_anomaly_side(
            regions=low_regions,
            anomaly_type="low",
            min_region_cells=
                min_region_cells,
        ),
    }


# ============================================================
# Mapping cleanup
# ============================================================

def _clean_mapping(
    breakpoints,
    color_positions,
):
    """
    Remove duplicated breakpoints and keep the mapping valid.
    """

    cleaned_breakpoints = []
    cleaned_positions = []

    tolerance = 1e-10

    for breakpoint, position in zip(
        breakpoints,
        color_positions,
    ):

        breakpoint = float(
            breakpoint
        )

        position = float(
            position
        )

        if not cleaned_breakpoints:

            cleaned_breakpoints.append(
                breakpoint
            )

            cleaned_positions.append(
                position
            )

            continue

        if (
            breakpoint
            - cleaned_breakpoints[-1]
        ) > tolerance:

            cleaned_breakpoints.append(
                breakpoint
            )

            cleaned_positions.append(
                position
            )

        else:

            cleaned_positions[-1] = max(
                cleaned_positions[-1],
                position,
            )

    if len(
        cleaned_breakpoints
    ) < 2:

        raise ValueError(
            "Color mapping requires at least "
            "two distinct breakpoints."
        )

    cleaned_positions[0] = 0.0
    cleaned_positions[-1] = 1.0

    return (
        cleaned_breakpoints,
        cleaned_positions,
    )


# ============================================================
# Main optimizer
# ============================================================

def optimize_color_range(
    values,
    variable_name: str = "",
    focus: Optional[str] = None,
    critical_value: Optional[float] = None,
    anomaly_result=None,
    min_anomaly_region_cells: int = 4,
):
    """
    Recommend a scientific anomaly-aware color mapping.

    Core principle
    --------------
    Spatially coherent anomalies are preserved on BOTH sides.

    User focus controls visual emphasis rather than deciding
    which scientific anomalies are removed.

    Parameters
    ----------
    values
        Numerical array.

    variable_name
        Scientific variable name.

    focus
        User / TaskSpec scientific focus.

        Examples
        --------
        high_temperature_anomaly
        low_temperature_anomaly

    critical_value
        Optional explicitly defined scientific reference value.

    anomaly_result
        Output from analyze_anomaly_regions().

    min_anomaly_region_cells
        Minimum connected grid-cell count for treating an
        extreme feature as a coherent spatial anomaly.

    Returns
    -------
    dict
        Scientific color range recommendation.
    """

    array = np.asarray(
        values,
        dtype=float,
    )

    finite = array[
        np.isfinite(array)
    ]

    if finite.size == 0:

        raise ValueError(
            "No finite values found in data."
        )

    # ========================================================
    # 1. Distribution statistics
    # ========================================================

    percentiles = np.percentile(
        finite,
        [
            1,
            5,
            10,
            25,
            50,
            75,
            90,
            95,
            99,
        ],
    )

    quantiles = {
        "q01": float(percentiles[0]),
        "q05": float(percentiles[1]),
        "q10": float(percentiles[2]),
        "q25": float(percentiles[3]),
        "q50": float(percentiles[4]),
        "q75": float(percentiles[5]),
        "q90": float(percentiles[6]),
        "q95": float(percentiles[7]),
        "q99": float(percentiles[8]),
    }

    # ========================================================
    # 2. Robust background range
    # ========================================================

    (
        robust_min,
        robust_max,
    ) = _robust_display_limits(
        finite,
        quantiles,
    )

    # ========================================================
    # 3. Spatial anomaly analysis
    # ========================================================

    anomaly_info = (
        _inspect_all_anomalies(
            anomaly_result=
                anomaly_result,

            min_region_cells=
                min_anomaly_region_cells,
        )
    )

    high_info = (
        anomaly_info["high"]
    )

    low_info = (
        anomaly_info["low"]
    )

    # ========================================================
    # 4. Final display range
    #
    # Preserve coherent anomaly extrema on BOTH sides.
    # ========================================================

    display_min = robust_min
    display_max = robust_max

    if low_info["used"]:

        display_min = min(
            display_min,
            low_info[
                "extreme_value"
            ],
        )

    if high_info["used"]:

        display_max = max(
            display_max,
            high_info[
                "extreme_value"
            ],
        )

    focus_text = (
        focus or ""
    ).lower()

    # ========================================================
    # 5. HIGH focus
    #
    # Low anomaly:
    # preserved but visually compressed.
    #
    # Main distribution:
    # receives most of the color space.
    #
    # High anomaly:
    # preserved and visually emphasized.
    # ========================================================

    if "high" in focus_text:

        if (
            low_info["used"]
            and
            high_info["used"]
        ):

            strategy = (
                "high_focus_"
                "both_spatial_anomalies_preserved"
            )

            breakpoints = [
                display_min,
                robust_min,
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
                display_max,
            ]

            color_positions = [
                0.00,
                0.08,
                0.32,
                0.52,
                0.78,
                1.00,
            ]

        elif high_info["used"]:

            strategy = (
                "high_focus_"
                "high_spatial_anomaly_preserved"
            )

            breakpoints = [
                robust_min,
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
                display_max,
            ]

            color_positions = [
                0.00,
                0.28,
                0.50,
                0.78,
                1.00,
            ]

        elif low_info["used"]:

            strategy = (
                "high_focus_"
                "low_spatial_anomaly_preserved"
            )

            breakpoints = [
                display_min,
                robust_min,
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
            ]

            color_positions = [
                0.00,
                0.08,
                0.32,
                0.58,
                1.00,
            ]

        else:

            strategy = (
                "high_focus_expand"
            )

            breakpoints = [
                robust_min,
                quantiles["q50"],
                quantiles["q75"],
                quantiles["q90"],
                robust_max,
            ]

            color_positions = [
                0.00,
                0.30,
                0.52,
                0.75,
                1.00,
            ]

        focus_interval = [
            quantiles["q75"],
            display_max,
        ]

    # ========================================================
    # 6. LOW focus
    # ========================================================

    elif "low" in focus_text:

        if (
            low_info["used"]
            and
            high_info["used"]
        ):

            strategy = (
                "low_focus_"
                "both_spatial_anomalies_preserved"
            )

            breakpoints = [
                display_min,
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                robust_max,
                display_max,
            ]

            color_positions = [
                0.00,
                0.22,
                0.48,
                0.68,
                0.92,
                1.00,
            ]

        elif low_info["used"]:

            strategy = (
                "low_focus_"
                "low_spatial_anomaly_preserved"
            )

            breakpoints = [
                display_min,
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                robust_max,
            ]

            color_positions = [
                0.00,
                0.22,
                0.48,
                0.70,
                1.00,
            ]

        elif high_info["used"]:

            strategy = (
                "low_focus_"
                "high_spatial_anomaly_preserved"
            )

            breakpoints = [
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                robust_max,
                display_max,
            ]

            color_positions = [
                0.00,
                0.42,
                0.68,
                0.92,
                1.00,
            ]

        else:

            strategy = (
                "low_focus_expand"
            )

            breakpoints = [
                robust_min,
                quantiles["q10"],
                quantiles["q25"],
                quantiles["q50"],
                robust_max,
            ]

            color_positions = [
                0.00,
                0.25,
                0.48,
                0.70,
                1.00,
            ]

        focus_interval = [
            display_min,
            quantiles["q25"],
        ]

    # ========================================================
    # 7. Balanced mode
    # ========================================================

    else:

        if (
            low_info["used"]
            and
            high_info["used"]
        ):

            strategy = (
                "balanced_"
                "both_spatial_anomalies_preserved"
            )

            breakpoints = [
                display_min,
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
                display_max,
            ]

            color_positions = [
                0.00,
                0.10,
                0.30,
                0.50,
                0.70,
                0.90,
                1.00,
            ]

        elif low_info["used"]:

            strategy = (
                "balanced_"
                "low_spatial_anomaly_preserved"
            )

            breakpoints = [
                display_min,
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
            ]

            color_positions = [
                0.00,
                0.10,
                0.30,
                0.52,
                0.75,
                1.00,
            ]

        elif high_info["used"]:

            strategy = (
                "balanced_"
                "high_spatial_anomaly_preserved"
            )

            breakpoints = [
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
                display_max,
            ]

            color_positions = [
                0.00,
                0.25,
                0.48,
                0.70,
                0.90,
                1.00,
            ]

        else:

            strategy = "balanced"

            breakpoints = [
                robust_min,
                quantiles["q25"],
                quantiles["q50"],
                quantiles["q75"],
                robust_max,
            ]

            color_positions = [
                0.00,
                0.25,
                0.50,
                0.75,
                1.00,
            ]

        focus_interval = [
            quantiles["q25"],
            quantiles["q75"],
        ]

    # ========================================================
    # 8. Clean mapping
    # ========================================================

    (
        breakpoints,
        color_positions,
    ) = _clean_mapping(
        breakpoints,
        color_positions,
    )

    # ========================================================
    # 9. Scientific reference value
    # ========================================================

    scientific_reference = (
        _infer_critical_value(
            variable_name=
                variable_name,

            critical_value=
                critical_value,
        )
    )

    # A balanced diverging map must assign its scientific reference to the
    # centre of the palette.  A skewed distribution can put the median away
    # from zero, so median-centred colour positions would mislabel the map.
    if (scientific_reference is not None
            and display_min < scientific_reference < display_max
            and "high" not in focus_text and "low" not in focus_text):
        reference_position = float(np.interp(scientific_reference, breakpoints, color_positions))
        if 0.0 < reference_position < 1.0:
            adjusted = [
                position * 0.5 / reference_position if position <= reference_position
                else 0.5 + (position - reference_position) * 0.5 / (1.0 - reference_position)
                for position in color_positions
            ]
            paired = sorted([*zip(breakpoints, adjusted), (scientific_reference, 0.5)])
            breakpoints, color_positions = _clean_mapping(
                [value for value, _ in paired], [position for _, position in paired]
            )
            strategy += "_reference_centered"

    # ========================================================
    # 10. Anomaly intervals
    # ========================================================

    anomaly_intervals = {
        "low": (
            [
                float(display_min),
                float(robust_min),
            ]
            if low_info["used"]
            else None
        ),

        "high": (
            [
                float(robust_max),
                float(display_max),
            ]
            if high_info["used"]
            else None
        ),
    }

    # Keep old key for compatibility.
    if "high" in focus_text:

        anomaly_interval = (
            anomaly_intervals[
                "high"
            ]
        )

    elif "low" in focus_text:

        anomaly_interval = (
            anomaly_intervals[
                "low"
            ]
        )

    else:

        anomaly_interval = None

    # ========================================================
    # 11. Count clipped values
    # ========================================================

    clipped_low_count = int(
        np.sum(
            finite < display_min
        )
    )

    clipped_high_count = int(
        np.sum(
            finite > display_max
        )
    )

    # ========================================================
    # 12. Focus-side compatibility summary
    # ========================================================

    if "high" in focus_text:

        target_anomaly_info = (
            high_info
        )

    elif "low" in focus_text:

        target_anomaly_info = (
            low_info
        )

    else:

        target_anomaly_info = {
            "used": False,
            "type": None,
            "coherent_region_count": 0,
            "region_ids": [],
            "largest_region_cells": 0,
            "extreme_value": None,
            "reason": (
                "No high/low focus specified."
            ),
        }

    # ========================================================
    # 13. Final result
    # ========================================================

    result = {
        "variable":
            variable_name,

        "focus":
            focus,

        "strategy":
            strategy,

        "data_min":
            float(
                np.min(finite)
            ),

        "data_max":
            float(
                np.max(finite)
            ),

        "robust_min":
            float(
                robust_min
            ),

        "robust_max":
            float(
                robust_max
            ),

        "display_min":
            float(
                display_min
            ),

        "display_max":
            float(
                display_max
            ),

        "focus_interval": [
            float(value)
            for value
            in focus_interval
        ],

        "anomaly_interval":
            anomaly_interval,

        "anomaly_intervals":
            anomaly_intervals,

        "critical_value":
            scientific_reference,

        "breakpoints": [
            float(value)
            for value
            in breakpoints
        ],

        "color_positions": [
            float(value)
            for value
            in color_positions
        ],

        "quantiles":
            quantiles,

        "clipped_low_count":
            clipped_low_count,

        "clipped_high_count":
            clipped_high_count,

        # Compatibility with previous version
        "anomaly_influence":
            target_anomaly_info,

        # New complete information
        "all_anomaly_influence":
            anomaly_info,
    }

    return result
