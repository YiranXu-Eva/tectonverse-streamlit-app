"""Generate fair palette candidates with one shared range strategy.

This orchestration layer composes existing analysis components without moving
their responsibilities:

* PaletteSelector decides which palettes are scientifically suitable.
* optimize_color_range decides the shared numeric mapping.
* build_nonuniform_cpt turns each palette into a GMT CPT.
* plot_map renders each candidate without anomaly outlines.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from tectonverse.analysis.anomaly_regions import (
    analyze_anomaly_regions,
)
from tectonverse.analysis.profiler import (
    profile_data,
)
from tectonverse.visual.palette import (
    PaletteDiversityReranker,
    PaletteQualityEvaluator,
    PaletteRegistry,
    PaletteSelector,
)
from tectonverse.visual.range_optimizer import (
    optimize_color_range,
)


def _detect_coordinate(
    data,
    candidates,
):
    for candidate in candidates:
        if candidate in data.coords:
            return candidate
    raise ValueError(
        "Coordinate not found. "
        f"Candidates: {candidates}. "
        f"Available: {list(data.coords)}"
    )


def _standardize_map_coordinates(data):
    """Return a view with longitude/latitude coordinate names for plotting."""

    longitude_name = _detect_coordinate(
        data,
        [
            "longitude",
            "lon",
            "x",
        ],
    )
    latitude_name = _detect_coordinate(
        data,
        [
            "latitude",
            "lat",
            "y",
        ],
    )

    rename = {}
    if longitude_name != "longitude":
        rename[longitude_name] = "longitude"
    if latitude_name != "latitude":
        rename[latitude_name] = "latitude"

    return data.rename(rename) if rename else data


def _selector_profile(
    data,
    variable_name,
    variable_type,
    unit,
    supplied_profile,
):
    """Adapt the existing profiler result to PaletteSelector's schema."""

    if supplied_profile is None:
        profile = profile_data(
            data,
            variable_name=variable_name,
            unit=unit,
        )
    else:
        profile = dict(supplied_profile)

    data_kind = profile.get(
        "data_kind",
        "continuous",
    )

    profile.update(
        {
            "variable_name": variable_name,
            "variable_type": (
                variable_type
                or data_kind
            ),
            "continuous": (
                data_kind
                == "continuous"
            ),
            "categorical": (
                data_kind
                == "categorical"
            ),
        }
    )

    return profile


def _summarize_anomalies(
    anomaly_result,
    min_coherent_cells,
):
    """Build the compact selector/narrator anomaly summary."""

    high_regions = anomaly_result.get(
        "high_regions",
        [],
    )
    low_regions = anomaly_result.get(
        "low_regions",
        [],
    )

    coherent_high = [
        region
        for region in high_regions
        if region.get("n_cells", 0)
        >= min_coherent_cells
    ]
    coherent_low = [
        region
        for region in low_regions
        if region.get("n_cells", 0)
        >= min_coherent_cells
    ]

    return {
        "has_high_anomaly": bool(high_regions),
        "has_low_anomaly": bool(low_regions),
        "high_spatially_coherent": bool(coherent_high),
        "low_spatially_coherent": bool(coherent_low),
        "high_region_count": len(high_regions),
        "low_region_count": len(low_regions),
        "coherent_high_region_count": len(coherent_high),
        "coherent_low_region_count": len(coherent_low),
        "largest_high_region_cells": max(
            (
                region.get("n_cells", 0)
                for region in high_regions
            ),
            default=0,
        ),
        "largest_low_region_cells": max(
            (
                region.get("n_cells", 0)
                for region in low_regions
            ),
            default=0,
        ),
        "strongest_high_value": (
            high_regions[0].get("peak_value")
            if high_regions
            else None
        ),
        "strongest_low_value": (
            low_regions[0].get("peak_value")
            if low_regions
            else None
        ),
        "anomaly_ratio": anomaly_result.get(
            "anomaly_ratio",
            0.0,
        ),
    }


def _serializable_anomaly_result(
    anomaly_result,
):
    """Keep detailed region evidence without large masks/grid-index arrays."""

    def clean_region(region):
        return {
            key: value
            for key, value in region.items()
            if key != "grid_indices"
        }

    return {
        "method": anomaly_result.get("method"),
        "detection_info": anomaly_result.get(
            "detection_info"
        ),
        "valid_count": anomaly_result.get(
            "valid_count"
        ),
        "high_point_count": anomaly_result.get(
            "high_point_count"
        ),
        "low_point_count": anomaly_result.get(
            "low_point_count"
        ),
        "anomaly_point_count": anomaly_result.get(
            "anomaly_point_count"
        ),
        "anomaly_ratio": anomaly_result.get(
            "anomaly_ratio"
        ),
        "high_region_count": anomaly_result.get(
            "high_region_count"
        ),
        "low_region_count": anomaly_result.get(
            "low_region_count"
        ),
        "high_regions": [
            clean_region(region)
            for region in anomaly_result.get(
                "high_regions",
                [],
            )
        ],
        "low_regions": [
            clean_region(region)
            for region in anomaly_result.get(
                "low_regions",
                [],
            )
        ],
    }


def _safe_filename(value):
    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(value),
    ).strip("_")


def _candidate_label(index):
    if index >= 26:
        return str(index + 1)
    return chr(ord("A") + index)


def _assert_fair_range(candidates):
    """Fail if a future refactor gives candidates different range mappings."""

    if not candidates:
        return

    expected = {
        key: candidates[0][key]
        for key in (
            "range_strategy",
            "display_min",
            "display_max",
            "breakpoints",
            "color_positions",
        )
    }

    for candidate in candidates[1:]:
        actual = {
            key: candidate[key]
            for key in expected
        }
        if actual != expected:
            raise RuntimeError(
                "Candidate range mismatch. Palette candidates must share "
                "one display range, breakpoint list, and color-position list."
            )


def _assert_fair_rendering(candidates):
    """Fail if candidate figures use different non-palette presentation."""

    rendered = [
        candidate
        for candidate in candidates
        if candidate.get("rendering_signature") is not None
    ]
    if not rendered:
        return
    expected = rendered[0]["rendering_signature"]
    for candidate in rendered[1:]:
        if candidate["rendering_signature"] != expected:
            raise RuntimeError(
                "Candidate rendering mismatch. Region, projection, figure size, "
                "fonts, coastlines, and colorbar geometry must be shared."
            )


def generate_palette_candidates(
    data,
    *,
    variable_name,
    focus,
    output_dir,
    variable_type=None,
    unit=None,
    critical_value=None,
    profile=None,
    anomaly_result=None,
    top_k=3,
    min_anomaly_region_cells=4,
    style="cns_like",
    registry=None,
    selector=None,
    quality_evaluator=None,
    diversity_reranker=None,
    selector_pool_size=None,
    rendering_config=None,
    figure_title=None,
    colorbar_label=None,
    manual_range=None,
    range_result_override=None,
    palette_intent=None,
    palette_candidates_override=None,
    quality_report_override=None,
):
    """Generate quality-controlled palette candidates with one shared range.

    ``PaletteSelector`` first creates a scientifically suitable pool.  The
    quality/diversity layer then removes perceptually weak or redundant
    palettes before any figure is rendered.  It never changes the numeric
    range, palette orientation, or source registry records.
    """

    output_dir = Path(
        output_dir
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    gmt_userdir = output_dir / ".gmt"
    gmt_userdir.mkdir(
        parents=True,
        exist_ok=True,
    )
    os.environ.setdefault(
        "GMT_USERDIR",
        str(gmt_userdir),
    )
    matplotlib_dir = (
        output_dir
        / ".matplotlib"
    )
    matplotlib_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(matplotlib_dir),
    )

    grid = _standardize_map_coordinates(
        data
    )

    if grid.ndim != 2:
        raise ValueError(
            "Candidate generation requires a 2D DataArray. "
            "Select depth/time before calling it."
        )

    values = np.asarray(
        grid.values,
        dtype=float,
    )

    selector_profile = _selector_profile(
        data=grid,
        variable_name=variable_name,
        variable_type=variable_type,
        unit=unit,
        supplied_profile=profile,
    )

    if anomaly_result is None:
        anomaly_result = (
            analyze_anomaly_regions(
                data=grid,
                modified_z_threshold=3.5,
                min_cells=1,
            )
        )

    anomaly_summary = _summarize_anomalies(
        anomaly_result=anomaly_result,
        min_coherent_cells=(
            min_anomaly_region_cells
        ),
    )

    registry = registry or PaletteRegistry()
    selector = selector or PaletteSelector(
        registry
    )

    if selector_pool_size is None:
        selector_pool_size = max(top_k * 8, 24) if "temperature" in variable_name.lower() else max(top_k * 4, 12)

    if palette_candidates_override is not None:
        palette_candidates = deepcopy(palette_candidates_override)
        quality_report = deepcopy(quality_report_override or {})
        palette_records = {item["palette_id"]: registry.get(item["palette_id"])
                           for item in palette_candidates}
    else:
        palette_pool = selector.select(
            profile=selector_profile,
            focus=focus,
            anomaly_summary=anomaly_summary,
            top_k=selector_pool_size,
        )

        palette_records = {
            candidate["palette_id"]: registry.get(candidate["palette_id"])
            for candidate in palette_pool
        }
        quality_evaluator = quality_evaluator or PaletteQualityEvaluator()
        diversity_reranker = diversity_reranker or PaletteDiversityReranker(
            evaluator=quality_evaluator,
        )
        temperature_comparison = ("temperature" in variable_name.lower()
                                  and not selector_profile["crosses_zero"] and top_k >= 3)
        palette_candidates, quality_report = diversity_reranker.rerank(
            palette_pool, palette_records=palette_records,
            focus=focus, top_k=min(len(palette_pool), max(top_k, 8)) if temperature_comparison else top_k,
        )
        if temperature_comparison:
            def is_primary(item):
                return palette_records[item["palette_id"]].get("temperature_evidence") == "name_explicit"
            primary = [item for item in palette_candidates if is_primary(item)]
            exploratory = [item for item in palette_candidates
                           if palette_records[item["palette_id"]].get("source", {}).get("type") == "cpt_city"
                           and not is_primary(item)]
            chosen = [*primary[:top_k - 1], *exploratory[:1]]
            chosen_ids = {item["palette_id"] for item in chosen}
            chosen.extend(item for item in palette_candidates if item["palette_id"] not in chosen_ids)
            palette_candidates = chosen[:top_k]
            quality_report["selected_palette_ids"] = [item["palette_id"] for item in palette_candidates]
            quality_report["category_policy"] = {
                "primary_prior": 0.8, "exploration_prior": 0.2,
                "note": "Ranking priors; explicit-name temperature CPTs are preferred only after quality control, with a compatible CPT comparison when available.",
            }

    if len(palette_candidates) < top_k:
        raise RuntimeError(
            "Palette quality/diversity filtering did not leave enough "
            f"candidates: requested {top_k}, got {len(palette_candidates)}."
        )

    if palette_intent in {"warmer", "cooler"}:
        def warmth(item):
            colors = palette_records[item["palette_id"]]["colors"]
            color = colors[-1].lstrip("#")
            return (int(color[0:2], 16) - int(color[4:6], 16)) / 255
        palette_candidates.sort(
            key=lambda item: (-warmth(item) if palette_intent == "warmer" else warmth(item),
                              -item["diversity_adjusted_score"], item["palette_id"])
        )
        quality_report["selected_palette_ids"] = [item["palette_id"] for item in palette_candidates]
        quality_report["palette_intent"] = palette_intent

    range_result = deepcopy(range_result_override) if range_result_override is not None else optimize_color_range(
        values=values,
        variable_name=variable_name,
        focus=focus,
        critical_value=critical_value,
        anomaly_result=anomaly_result,
        min_anomaly_region_cells=(
            min_anomaly_region_cells
        ),
    )

    if manual_range is not None:
        bounds = manual_range.get("bounds")
        breakpoints = manual_range.get("breakpoints")
        positions = manual_range.get("color_positions")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not isinstance(breakpoints, (list, tuple))
                or not isinstance(positions, (list, tuple))
                or len(breakpoints) != len(positions) or len(breakpoints) < 2
                or not np.all(np.isfinite(breakpoints))
                or not np.all(np.diff(breakpoints) > 0)
                or not np.all(np.diff(positions) > 0)
                or abs(float(breakpoints[0]) - float(bounds[0])) > 1e-8
                or abs(float(breakpoints[-1]) - float(bounds[1])) > 1e-8
                or abs(float(positions[0])) > 1e-8
                or abs(float(positions[-1]) - 1.0) > 1e-8):
            raise ValueError("Invalid manual color mapping.")
        range_result.update(
            strategy="user_selected_display_range",
            display_min=float(bounds[0]), display_max=float(bounds[1]),
            breakpoints=[float(value) for value in breakpoints],
            color_positions=[float(value) for value in positions],
            clipped_low_count=int(np.sum(values[np.isfinite(values)] < bounds[0])),
            clipped_high_count=int(np.sum(values[np.isfinite(values)] > bounds[1])),
        )

    shared_breakpoints = tuple(
        range_result["breakpoints"]
    )
    shared_color_positions = tuple(
        range_result["color_positions"]
    )

    render_optimizer = None
    render_grid_result = None
    rendering_payload = None
    rendering_config_path = None
    render_grid = grid
    shared_region = [
        float(grid.longitude.min()),
        float(grid.longitude.max()),
        float(grid.latitude.min()),
        float(grid.latitude.max()),
    ]

    if rendering_config is not None:
        from tectonverse.visual.rendering import RenderOptimizer

        render_optimizer = RenderOptimizer(rendering_config)
        render_grid_result = render_optimizer.prepare_render_grid(grid)
        render_grid = render_grid_result.grid
        rendering_payload = render_optimizer.configuration_payload(
            render_grid_result, analysis_grid=grid
        )
        rendering_payload["shared_region"] = list(shared_region)
        rendering_config_path = render_optimizer.write_configuration(
            render_grid_result,
            output_dir / "rendering_config.json",
            analysis_grid=grid,
        )

    if figure_title is None and rendering_config is not None:
        figure_title = str(variable_name).replace("_", " ").title()

    if colorbar_label is None:
        colorbar_label = str(variable_name).replace("_", " ").title()
        if unit:
            colorbar_label += f" ({unit})"

    # Import backend adapters only after their writable cache directories are
    # configured.
    from tectonverse.visual.nonuniform_cpt import build_nonuniform_cpt
    from tectonverse.visual.palette_compatibility import resolve_cpt_palette
    from tectonverse.visual.map import plot_map

    candidates = []

    for index, selected in enumerate(
        palette_candidates
    ):
        label = _candidate_label(index)
        palette_record = registry.get(
            selected["palette_id"]
        )

        if (
            selector_profile["continuous"]
            and palette_record["palette_type"]
            == "categorical"
        ):
            raise ValueError(
                "A categorical palette cannot be used for a continuous "
                f"candidate field: {selected['palette_id']}"
            )

        cpt_palette = resolve_cpt_palette(
            palette_record
        )

        stem = (
            f"candidate_{label}_"
            f"{_safe_filename(selected['palette_id'])}"
        )
        cpt_path = output_dir / f"{stem}.cpt"
        figure_path = output_dir / f"{stem}.png"

        build_nonuniform_cpt(
            breakpoints=shared_breakpoints,
            color_positions=(
                shared_color_positions
            ),
            output_path=cpt_path,
            palette=cpt_palette.value,
            preserve_palette_detail=(palette_record.get("source", {}).get("type") == "cpt_city"),
            source_segments=(palette_record.get("cpt_segments") if palette_record.get("cpt_city_discrete") else None),
        )

        palette_name = palette_record.get(
            "palette_name",
            selected["palette_id"],
        )

        render_cpt_path = None
        if render_optimizer is not None:
            render_cpt_path = output_dir / f"{stem}_render.cpt"
            render_optimizer.prepare_colorbar_cpt(
                source_path=cpt_path,
                output_path=render_cpt_path,
                annotation_values=shared_breakpoints,
            )
            render_optimizer.render_map(
                render_grid=render_grid,
                analysis_grid=grid,
                cmap=render_cpt_path,
                output_path=figure_path,
                title=figure_title or "",
                colorbar_label=colorbar_label,
                region=shared_region,
            )
        else:
            plot_map(
                grid=grid,
                cmap=cpt_path,
                output_path=figure_path,
                title=(
                    f"Candidate {label} | "
                    f"{palette_name}"
                ),
                colorbar_label=(
                    f"{variable_name}"
                    + (
                        f" ({unit})"
                        if unit
                        else ""
                    )
                ),
                style=style,
                high_anomaly_mask=None,
                low_anomaly_mask=None,
            )

        candidates.append(
            {
                "candidate_id": (
                    f"Candidate {label}"
                ),
                "palette_id": selected[
                    "palette_id"
                ],
                "palette_name": palette_name,
                "palette_score": selected[
                    "scientific_score"
                ],
                "palette_quality_score": selected[
                    "quality_score"
                ],
                "palette_combined_score": selected[
                    "combined_score"
                ],
                "palette_diversity_adjusted_score": selected[
                    "diversity_adjusted_score"
                ],
                "palette_max_similarity_to_selected": selected[
                    "max_similarity_to_selected"
                ],
                "palette_quality_metrics": deepcopy(
                    selected["quality_metrics"]
                ),
                "palette_quality_warnings": deepcopy(
                    selected["quality_warnings"]
                ),
                "palette_selection_reason": (
                    selected[
                        "selection_reason"
                    ]
                ),
                "palette_evidence": deepcopy(
                    selected.get(
                        "evidence",
                        [],
                    )
                ),
                "palette_input_type": (
                    cpt_palette.kind
                ),
                "range_strategy": range_result[
                    "strategy"
                ],
                "display_min": range_result[
                    "display_min"
                ],
                "display_max": range_result[
                    "display_max"
                ],
                "breakpoints": list(
                    shared_breakpoints
                ),
                "color_positions": list(
                    shared_color_positions
                ),
                "figure_path": str(
                    figure_path.resolve()
                ),
                "cpt_path": str(
                    cpt_path.resolve()
                ),
                "render_cpt_path": (
                    str(render_cpt_path.resolve())
                    if render_cpt_path is not None
                    else None
                ),
                "rendering_signature": (
                    deepcopy(rendering_payload)
                    if rendering_payload is not None
                    else None
                ),
            }
        )

    _assert_fair_range(
        candidates
    )
    _assert_fair_rendering(
        candidates
    )

    result = {
        "schema_version": (
            "0.3"
            if rendering_payload is not None
            else "0.2"
        ),
        "profile": selector_profile,
        "focus": focus,
        "anomaly_summary": anomaly_summary,
        "anomaly_result": (
            _serializable_anomaly_result(
                anomaly_result
            )
        ),
        "palette_quality_control": quality_report,
        "rendering_quality": rendering_payload,
        "shared_range": {
            "range_strategy": (
                range_result["strategy"]
            ),
            "display_min": range_result[
                "display_min"
            ],
            "display_max": range_result[
                "display_max"
            ],
            "breakpoints": list(
                shared_breakpoints
            ),
            "color_positions": list(
                shared_color_positions
            ),
            "quantiles": range_result[
                "quantiles"
            ],
            "data_min": range_result.get("data_min"),
            "data_max": range_result.get("data_max"),
            "robust_min": range_result.get("robust_min"),
            "robust_max": range_result.get("robust_max"),
            "focus_interval": range_result.get("focus_interval"),
            "clipped_low_count": range_result.get("clipped_low_count"),
            "clipped_high_count": range_result.get("clipped_high_count"),
            "critical_value": range_result[
                "critical_value"
            ],
            "all_anomaly_influence": (
                range_result[
                    "all_anomaly_influence"
                ]
            ),
        },
        "candidates": candidates,
    }

    quality_report_path = (
        output_dir
        / "palette_quality_report.json"
    )
    quality_report_path.write_text(
        json.dumps(
            quality_report,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    from tectonverse.visual.palette.palette_preview import build_palette_preview

    preview_path = build_palette_preview(
        palette_candidates,
        palette_records=palette_records,
        output_path=(
            output_dir
            / "palette_comparison.png"
        ),
    )
    result["palette_quality_report_path"] = str(
        quality_report_path.resolve()
    )
    result["palette_preview_path"] = preview_path
    result["rendering_config_path"] = rendering_config_path

    manifest_path = (
        output_dir
        / "candidate_manifest.json"
    )
    manifest_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    result["manifest_path"] = str(
        manifest_path.resolve()
    )

    return result

