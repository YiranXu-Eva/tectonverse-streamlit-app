"""Bridge candidate generation and selected-palette revisions to Streamlit."""

from pathlib import Path
from uuid import uuid4
from copy import deepcopy

import numpy as np

import tectonverse as tecton
from tectonverse.visual.candidate_generator import generate_palette_candidates
from tectonverse.visual.nonuniform_cpt import build_nonuniform_cpt
from tectonverse.visual.palette import PaletteRegistry
from tectonverse.visual.palette_compatibility import resolve_cpt_palette
from tectonverse.visual.rendering import RenderOptimizer
from .visualization_workflow import _resolve_variable, _select_map_field


def load_analysis_field(data_path, variable, depth_km, time=None, coverage=None):
    source = tecton.read(str(data_path))
    dataset = source.data
    try:
        resolved = _resolve_variable(dataset, variable)
        field, actual_depth = _select_map_field(dataset, resolved, float(depth_km), time)
        if coverage and coverage.get("applied_index_bounds") is not None:
            top, bottom, left, right = coverage["applied_index_bounds"]
            field = field.isel(
                latitude=slice(top, bottom + 1),
                longitude=slice(left, right + 1),
            )
        return field.load(), actual_depth
    finally:
        dataset.close()


def render_selected_revision(state, config, title, patch):
    context = state["analysis_context"]
    candidate = next(item for item in state["candidate_manifest"]["candidates"]
                     if item["candidate_id"] == state["selected_candidate_id"])
    optimizer = RenderOptimizer(config)
    grid = optimizer.prepare_render_grid(context["field"]).grid
    output = Path(context["output_dir"]) / f"revision_{uuid4().hex}.png"
    optimizer.render_map(
        render_grid=grid, analysis_grid=context["field"],
        cmap=candidate["render_cpt_path"], output_path=output,
        title=title, colorbar_label=context["colorbar_label"],
        region=state["candidate_manifest"]["rendering_quality"]["shared_region"],
    )
    version = len(state["revision_history"]) + 1
    record = {"version": version, "patch": patch, "config": config.to_dict(),
              "title": title, "figure_path": str(output.resolve())}
    state["revision_history"].append(record)
    state["rendering_config"] = config.to_dict()
    state["current_figure_path"] = record["figure_path"]
    return record


def manual_color_mapping(shared_range, bounds, field):
    """Retain existing interior scientific anchors and stretch selected ends."""
    values = np.asarray(field.values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("The selected field has no finite values.")
    low, high = map(float, bounds)
    if not np.isfinite([low, high]).all() or not float(finite.min()) <= low < high <= float(finite.max()):
        raise ValueError("Choose an increasing color range within the data range.")
    old_values = np.asarray(shared_range["breakpoints"], dtype=float)
    old_positions = np.asarray(shared_range["color_positions"], dtype=float)
    if len(old_values) != len(old_positions) or len(old_values) < 2:
        raise ValueError("The saved color mapping is incomplete.")
    new_values = np.asarray([low, *[float(x) for x in old_values[1:-1] if low < x < high], high])

    def position_at(value):
        if value < old_values[0]:
            return old_positions[0] + (value - old_values[0]) * (old_positions[1] - old_positions[0]) / (old_values[1] - old_values[0])
        if value > old_values[-1]:
            return old_positions[-1] + (value - old_values[-1]) * (old_positions[-1] - old_positions[-2]) / (old_values[-1] - old_values[-2])
        return float(np.interp(value, old_values, old_positions))

    raw = np.asarray([position_at(x) for x in new_values])
    positions = (raw - raw[0]) / (raw[-1] - raw[0])
    return {"bounds": [low, high], "breakpoints": new_values.tolist(),
            "color_positions": positions.tolist()}


def summarize_color_range(field, bounds):
    """Count finite values displayed at the palette's endpoint colors."""
    values = np.asarray(field.values, dtype=float)
    finite = values[np.isfinite(values)]
    low, high = map(float, bounds)
    if not finite.size or not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("A valid color range and finite data are required.")
    below = int(np.sum(finite < low))
    above = int(np.sum(finite > high))
    return {"valid_count": int(finite.size), "below_min": below,
            "above_max": above, "endpoint_ratio": (below + above) / finite.size}


def preview_selected_range(state, mapping):
    context = state["analysis_context"]
    candidate = next(item for item in state["candidate_manifest"]["candidates"]
                     if item["candidate_id"] == state["selected_candidate_id"])
    registry = PaletteRegistry()
    palette = resolve_cpt_palette(registry.get(candidate["palette_id"]))
    output_dir = Path(context["output_dir"])
    stem = f"preview_{uuid4().hex}"
    cpt = output_dir / f"{stem}.cpt"
    record = registry.get(candidate["palette_id"])
    build_nonuniform_cpt(mapping["breakpoints"], mapping["color_positions"], cpt, palette.value,
                         preserve_palette_detail=(palette.kind == "cpt_city_samples"),
                         source_segments=(record.get("cpt_segments") if record.get("cpt_city_discrete") else None))
    config = state["rendering_config"]
    from tectonverse.visual.rendering import RenderingConfig
    optimizer = RenderOptimizer(RenderingConfig(**config))
    render_cpt = output_dir / f"{stem}_render.cpt"
    optimizer.prepare_colorbar_cpt(cpt, render_cpt, annotation_values=mapping["breakpoints"])
    figure = output_dir / f"{stem}.png"
    render_grid = optimizer.prepare_render_grid(context["field"]).grid
    title = state["revision_history"][-1]["title"] if state["revision_history"] else context["title"]
    optimizer.render_map(render_grid=render_grid, analysis_grid=context["field"],
                         cmap=render_cpt, output_path=figure,
                         title=title, colorbar_label=context["colorbar_label"],
                         region=state["candidate_manifest"]["rendering_quality"]["shared_region"])
    return str(figure.resolve())


def commit_manual_range(state, result, mapping):
    """Regenerate all three candidates using one explicit numeric mapping."""
    context = state["analysis_context"]
    old_candidates = {item["palette_id"]: item for item in state["candidate_manifest"]["candidates"]}
    output_dir = Path(context["output_dir"]).parent / uuid4().hex
    from tectonverse.visual.rendering import RenderingConfig
    current_title = (state["revision_history"][-1]["title"]
                     if state["revision_history"] else context["title"])
    current_config = deepcopy(state["rendering_config"])
    manifest = generate_palette_candidates(
        context["field"], variable_name=result["selection"]["variable"],
        focus=result["selection"]["focus"], output_dir=output_dir,
        unit=context["field"].attrs.get("units"), profile=result["profile"], top_k=3,
        rendering_config=RenderingConfig(**current_config),
        figure_title=current_title, colorbar_label=context["colorbar_label"],
        manual_range=mapping,
    )
    if set(old_candidates) != {item["palette_id"] for item in manifest["candidates"]}:
        raise RuntimeError("Palette ranking changed; keep the original figures and restart the analysis.")
    updated = deepcopy(result)
    for index, item in enumerate(manifest["candidates"]):
        candidate = next(old for old in updated["candidates"] if old["name"] == item["palette_id"])
        candidate["version"] = "ABC"[index]
        candidate["candidate_id"] = item["candidate_id"]
        candidate["output_path"] = item["figure_path"]
    updated["candidates"].sort(key=lambda item: item["version"])
    updated["candidate_figures"] = updated["candidates"]
    updated["candidate_manifest"] = manifest
    updated["focus_analysis"].update(cpt_min=mapping["bounds"][0], cpt_max=mapping["bounds"][1],
                                      decision="User-adjusted color range")
    updated["reproducibility"].update(
        cpt_range=list(mapping["bounds"]),
        manual_color_mapping=mapping,
        candidate_manifest_path=manifest["manifest_path"],
        output_paths=[item["figure_path"] for item in manifest["candidates"]],
    )
    recommended_id = updated["figure_recommendation"]["name"]
    recommended = next(item for item in manifest["candidates"] if item["palette_id"] == recommended_id)
    updated["figure_recommendation"].update(version=recommended["candidate_id"].split()[-1],
                                            output_path=recommended["figure_path"])
    updated["image_path"] = manifest["candidates"][0]["figure_path"]
    state["candidate_manifest"] = manifest
    state["shared_range"] = manifest["shared_range"]
    context["output_dir"] = str(output_dir)
    context["title"] = current_title
    context["base_rendering_config"] = current_config
    state["analysis_context"] = context
    return updated
