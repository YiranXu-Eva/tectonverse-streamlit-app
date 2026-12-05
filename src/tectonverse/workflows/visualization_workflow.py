"""End-to-end deterministic analysis and visualization workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

import tectonverse as tecton
from tectonverse.ai.analysis_narrator import narrate_analysis
from tectonverse.visual.candidate_generator import generate_palette_candidates
from .map_coverage import select_map_coverage
from tectonverse.visual.rendering import SCIENTIFIC_PAPER_STYLE_V03
from tectonverse.analysis import (
    inspect_data_quality,
    profile_data,
)


COORDINATE_ALIASES = {
    "depth": ("depth", "depth_km", "z"),
    "latitude": ("latitude", "lat", "y"),
    "longitude": ("longitude", "lon", "x"),
}


def _notify(callback: Callable[[str], None] | None, message: str) -> None:
    if callback:
        callback(message)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _resolve_variable(dataset: Any, requested: str) -> str:
    if requested in dataset.data_vars:
        return requested
    names_by_lowercase = {name.lower(): name for name in dataset.data_vars}
    resolved = names_by_lowercase.get(str(requested).lower())
    if resolved:
        return resolved
    raise ValueError(
        f"Variable '{requested}' not found in dataset. "
        f"Available variables: {list(dataset.data_vars)}"
    )


def _find_coordinate(data_array: Any, role: str) -> str:
    coordinates_by_lowercase = {name.lower(): name for name in data_array.coords}
    for alias in COORDINATE_ALIASES[role]:
        if alias in coordinates_by_lowercase:
            return coordinates_by_lowercase[alias]
    raise ValueError(
        f"Could not find a {role} coordinate. Expected one of: "
        f"{', '.join(COORDINATE_ALIASES[role])}. "
        f"Available coordinates: {list(data_array.coords)}"
    )


def _select_map_field(
    dataset: Any,
    variable: str,
    requested_depth: float,
    requested_time: str | None = None,
) -> tuple[Any, float]:
    source = dataset[variable]
    if "time" in source.dims:
        if requested_time is None:
            source = source.isel(time=0)
        else:
            try:
                source = source.sel(time=requested_time)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Time {requested_time!r} is not available in the dataset.") from exc
    depth_name = _find_coordinate(source, "depth")
    latitude_name = _find_coordinate(source, "latitude")
    longitude_name = _find_coordinate(source, "longitude")
    try:
        selected = source.sel({depth_name: requested_depth}, method="nearest")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Could not select depth {requested_depth:g} km using coordinate "
            f"'{depth_name}'. Check that it is numeric and one-dimensional."
        ) from exc

    actual_depth = float(np.asarray(selected.coords[depth_name].values).squeeze())
    selected = selected.squeeze(drop=True)
    extra_dimensions = [
        dimension
        for dimension in selected.dims
        if dimension not in {latitude_name, longitude_name}
    ]
    if extra_dimensions:
        raise ValueError(
            "The selected variable is not a two-dimensional map after depth "
            f"selection. Unresolved dimensions: {extra_dimensions}"
        )

    rename_map = {}
    if latitude_name != "latitude":
        rename_map[latitude_name] = "latitude"
    if longitude_name != "longitude":
        rename_map[longitude_name] = "longitude"
    if rename_map:
        selected = selected.rename(rename_map)
    return selected.transpose("latitude", "longitude"), actual_depth


def _focus_range(field: Any, focus: str) -> dict[str, Any]:
    valid_values = np.asarray(field.values, dtype=float)
    valid_values = valid_values[np.isfinite(valid_values)]
    if valid_values.size == 0:
        raise ValueError("The selected field contains no valid numeric values.")

    q1, q25, q50, q75, q90, q99 = (
        float(value) for value in np.percentile(valid_values, [1, 25, 50, 75, 90, 99])
    )
    data_min = float(valid_values.min())
    data_max = float(valid_values.max())
    cpt_min, cpt_max = data_min, data_max
    decision = "No special focus adjustment applied."
    if focus in {"high_temperature_anomaly", "high_values", "positive_anomaly"}:
        cpt_min = q25
        cpt_max = q99
        decision = (
            "Upper values emphasized from Q25 to P99. Finite values beyond P99 are "
            "preserved and smoothly emphasized at the palette endpoint."
        )
    elif focus in {"low_temperature_anomaly", "low_values", "negative_anomaly"}:
        cpt_min = q1
        cpt_max = q75
        decision = (
            "Lower values emphasized from P1 to Q75. Finite values below P1 are "
            "preserved and smoothly emphasized at the palette endpoint."
        )
    if np.isclose(cpt_min, cpt_max):
        padding = max(abs(cpt_min) * 0.01, 1e-9)
        cpt_min -= padding
        cpt_max += padding
    return {
        "focus": focus,
        "p1": q1,
        "q25": q25,
        "median": q50,
        "q75": q75,
        "q90": q90,
        "p99": q99,
        "cpt_min": cpt_min,
        "cpt_max": cpt_max,
        "decision": decision,
    }


def _score_label(score: int) -> str:
    return {5: "Excellent", 4: "Strong", 3: "Moderate", 2: "Limited", 1: "Poor"}.get(
        int(score), "Moderate"
    )


def _compare_candidates(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparison = []
    for candidate in candidates:
        analysis = candidate["palette_analysis"]
        comparison.append(
            {
                "candidate": f"{candidate['version']} — {candidate['display_name']}",
                "scientific_score": candidate["scientific_score"],
                "quality_score": candidate["quality_score"],
                "combined_score": candidate["combined_score"],
                "diversity_adjusted_score": analysis["overall_score"],
            }
        )

    selected = max(candidates, key=lambda item: item["palette_analysis"]["overall_score"])
    selected_analysis = selected["palette_analysis"]
    recommendation = {
        "version": selected["version"],
        "name": selected["name"],
        "display_name": selected["display_name"],
        "gmt_palette": selected["gmt_palette"],
        "output_path": selected["output_path"],
        "score": int(selected_analysis["overall_score"]),
        "reason": (
            f"Candidate {selected['version']} has the highest palette quality and diversity adjusted score "
            "from the Palette Registry selection pipeline."
        ),
        "rule": selected_analysis["scoring_rule"],
    }
    return comparison, recommendation


def execute_visualization_workflow(
    *,
    task_spec: dict[str, Any],
    data_path: str | Path,
    data_label: str,
    user_request: str,
    output_dir: str | Path,
    progress_callback: Callable[[str], None] | None = None,
    narrator_client_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run the complete inspect–analyze–visualize–explain workflow."""
    if task_spec.get("plot_type") not in {"map", "auto", None}:
        raise ValueError(
            "Current Streamlit demo only supports map plots in v1. "
            f"The planner selected: {task_spec.get('plot_type')!r}."
        )
    if not task_spec.get("variable"):
        raise ValueError("The planner did not return a variable.")
    if task_spec.get("depth_km") is None:
        raise ValueError("Please include a depth in the request, for example 100 km.")

    _notify(progress_callback, "Inspecting dataset...")
    data = tecton.read(str(data_path))
    dataset = data.data
    try:
        dataset_summary = {
            "source": data_label,
            "format": data.format,
            "data_type": data.data_type,
            "dimensions": _json_safe(data.dimensions),
            "variables": list(data.variables),
            "coordinates": list(data.coordinates),
            "units": _json_safe(data.units),
            "metadata": _json_safe(data.metadata),
        }

        variable = _resolve_variable(dataset, task_spec["variable"])
        requested_depth = float(task_spec["depth_km"])
        field, actual_depth = _select_map_field(
            dataset, variable, requested_depth, task_spec.get("time")
        )
        field, coverage = select_map_coverage(
            field, task_spec.get("map_extent", "full")
        )
        unit = field.attrs.get("units")
        focus = task_spec.get("focus") or "none"
        style = task_spec.get("style") or "auto"

        _notify(progress_callback, "Checking data quality...")
        data_quality = inspect_data_quality(field)

        _notify(progress_callback, "Profiling selected variable...")
        profile = profile_data(field, variable_name=variable, unit=unit)

        _notify(progress_callback, "Detecting anomaly regions and selecting shared color mapping...")
        import uuid
        run_dir = Path(output_dir) / uuid.uuid4().hex
        manifest = generate_palette_candidates(
            field, variable_name=variable, focus=focus, output_dir=run_dir,
            unit=unit, profile=profile, top_k=3,
            rendering_config=SCIENTIFIC_PAPER_STYLE_V03,
            figure_title=f"{variable.replace('_', ' ').title()} at {actual_depth:g} km",
            colorbar_label=f"{variable} ({unit})" if unit else variable,
        )
        shared = manifest["shared_range"]
        anomaly = manifest["anomaly_result"]
        detection = anomaly.get("detection_info") or {}
        high_regions = anomaly.get("high_regions") or []
        low_regions = anomaly.get("low_regions") or []
        outlier_analysis = {
            "method": anomaly["method"],
            "threshold": detection.get("modified_z_threshold") or detection.get("iqr_multiplier") or 3.5,
            "extreme_high_count": anomaly["high_point_count"],
            "extreme_low_count": anomaly["low_point_count"],
            "extreme_ratio": anomaly["anomaly_ratio"],
            "lower_value_threshold": detection.get("low_threshold"),
            "upper_value_threshold": detection.get("high_threshold"),
            "extreme_high_range": (
                [min(region["value_min"] for region in high_regions),
                 max(region["value_max"] for region in high_regions)] if high_regions else None
            ),
            "extreme_low_range": (
                [min(region["value_min"] for region in low_regions),
                 max(region["value_max"] for region in low_regions)] if low_regions else None
            ),
            "high_region": high_regions,
            "low_region": low_regions,
        }
        focus_analysis = {"cpt_min": shared["display_min"],
                          "cpt_max": shared["display_max"],
                          "decision": shared["range_strategy"]}
        palette_type = "diverging" if profile.get("crosses_zero") else "sequential"
        style_recommendation = {
            "palette_type": palette_type,
            "candidates": [item["palette_id"] for item in manifest["candidates"]],
            "reason": "Palette Registry, quality control and diversity ranking selected these candidates.",
            "educational_note": "All candidates share the same anomaly analysis, numeric range, breakpoints and map geometry.",
        }
        candidates = []
        for index, item in enumerate(manifest["candidates"]):
            score = int(round(item["palette_diversity_adjusted_score"]))
            rating = max(1, min(5, int(round(score / 20))))
            analysis = {
                "readability_score": rating, "focus_alignment_score": rating,
                "publication_score": rating, "data_type_fit_score": 5,
                "overall_score": score, "palette_category": palette_type,
                "scoring_rule": "Palette Registry scientific score + v0.2 quality/diversity ranking",
                "why_suitable": item["palette_selection_reason"],
                "value_representation": "Shared numeric range and nonuniform CPT.",
                "strengths": ["Passed palette quality control", "Shares the scientific mapping"],
                "limitations": item.get("palette_quality_warnings") or ["Interpret color with the common bar"],
                "best_use_case": "Scientific comparison and publication review",
            }
            candidates.append({
                "version": "ABC"[index], "name": item["palette_id"],
                "display_name": item["palette_name"], "gmt_palette": item["palette_id"],
                "palette_type": palette_type, "output_path": item["figure_path"],
                "palette_analysis": analysis, "candidate_id": item["candidate_id"],
                "scientific_score": item["palette_score"],
                "quality_score": item["palette_quality_score"],
                "combined_score": item["palette_combined_score"],
            })

        _notify(progress_callback, "Comparing visualization options...")
        comparison, figure_recommendation = _compare_candidates(candidates)
        selection = {
            "data_source": data_label,
            "variable": variable,
            "requested_depth_km": requested_depth,
            "actual_depth_km": actual_depth,
            "focus": focus,
            "style": style,
            "time": task_spec.get("time"),
            "candidate_count": len(candidates),
            "map_extent": coverage["mode"],
            "plot_region": coverage["plot_region"],
            "palettes": {
                candidate["name"]: candidate["gmt_palette"] for candidate in candidates
            },
        }

        narrator_payload = {
            "user_request": user_request,
            "task_spec": task_spec,
            "selection": selection,
            "map_coverage": coverage,
            "dataset_summary": dataset_summary,
            "data_quality": data_quality,
            "data_profile": profile,
            "outlier_analysis": outlier_analysis,
            "style_recommendation": style_recommendation,
            "candidates": candidates,
            "figure_comparison": comparison,
            "figure_recommendation": figure_recommendation,
        }
        _notify(progress_callback, "Preparing scientific explanation and learning guidance...")
        narrative = narrate_analysis(
            narrator_payload,
            client_factory=narrator_client_factory,
        )

        reproducibility = {
            "selected_variable": variable,
            "requested_depth_km": requested_depth,
            "actual_depth_km": actual_depth,
            "outlier_method": outlier_analysis["method"],
            "outlier_threshold": outlier_analysis["threshold"],
            "finite_extremes_preserved": True,
            "invalid_values_excluded_from_statistics": True,
            "anomaly_display": "Rendering-only linear interpolation; no geometric anomaly outlines.",
            "palette_type": style_recommendation["palette_type"],
            "candidate_palettes": selection["palettes"],
            "cpt_range": [focus_analysis["cpt_min"], focus_analysis["cpt_max"]],
            "style": style,
            "map_coverage": coverage,
            "output_paths": [candidate["output_path"] for candidate in candidates],
            "candidate_manifest_path": manifest["manifest_path"],
        }

        return {
            "workflow": [
                "Understand",
                "Inspect",
                "Analyze",
                "Diagnose",
                "Plan",
                "Visualize",
                "Explain",
                "Compare",
                "Recommend",
                "Teach",
            ],
            "user_request": user_request,
            "task_spec": task_spec,
            "selection": selection,
            "map_coverage": coverage,
            "dataset_summary": dataset_summary,
            "data_quality": data_quality,
            "profile": profile,
            "outlier_analysis": outlier_analysis,
            "style_recommendation": style_recommendation,
            "focus_analysis": focus_analysis,
            "candidates": candidates,
            "candidate_figures": candidates,
            "figure_comparison": comparison,
            "figure_recommendation": figure_recommendation,
            "narrative": narrative,
            "reproducibility": reproducibility,
            "image_path": candidates[0]["output_path"],
            "candidate_manifest": manifest,
        }
    finally:
        close_dataset = getattr(dataset, "close", None)
        if callable(close_dataset):
            close_dataset()
