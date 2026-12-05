"""Apply scientific revisions using cached field, profile and anomaly result."""

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import numpy as np

from tectonverse.visual.candidate_generator import generate_palette_candidates
from tectonverse.visual.range_optimizer import optimize_color_range
from tectonverse.visual.rendering import RenderingConfig
from .scientific_refinement import DEPENDENCIES, parse_scientific_refinement


def _range_override(shared):
    return {
        "strategy": shared["range_strategy"], "display_min": shared["display_min"],
        "display_max": shared["display_max"], "breakpoints": shared["breakpoints"],
        "color_positions": shared["color_positions"], "quantiles": shared["quantiles"],
        "critical_value": shared["critical_value"],
        "all_anomaly_influence": shared["all_anomaly_influence"],
        **{key: shared.get(key) for key in ("data_min", "data_max", "robust_min", "robust_max",
                                            "focus_interval", "clipped_low_count", "clipped_high_count")},
    }


def _cached_palette_candidates(manifest):
    return [{
        "palette_id": item["palette_id"],
        "scientific_score": item["palette_score"],
        "quality_score": item["palette_quality_score"],
        "combined_score": item["palette_combined_score"],
        "diversity_adjusted_score": item["palette_diversity_adjusted_score"],
        "max_similarity_to_selected": item["palette_max_similarity_to_selected"],
        "quality_metrics": item["palette_quality_metrics"],
        "quality_warnings": item["palette_quality_warnings"],
        "selection_reason": item["palette_selection_reason"],
        "evidence": item.get("palette_evidence", []),
    } for item in manifest["candidates"]]


def _coherent_clip_warning(mapping, anomaly):
    low, high = mapping["display_min"], mapping["display_max"]
    regions = (anomaly.get("high_regions") or []) + (anomaly.get("low_regions") or [])
    clipped = [r.get("region_id", "unknown") for r in regions
               if r.get("n_cells", 0) >= 4 and (r.get("value_min", low) < low or r.get("value_max", high) > high)]
    return clipped


def apply_scientific_refinement(state, result, request):
    """Return updated result and audit record. No planner, profiler or detector call."""
    variable = result["selection"]["variable"]
    kind, spec = parse_scientific_refinement(request, variable)
    if kind == "data_selection_refinement":
        raise ValueError("Changing variable or depth requires new data selection. Change the controls above and rerun the analysis.")
    old_focus = result["selection"]["focus"]
    old_side = "low" if "low" in old_focus else "high" if "high" in old_focus else "neutral"
    new_focus = old_focus if spec.focus == "unchanged" else (
        "high_temperature_anomaly" if spec.focus == "high" else
        "low_temperature_anomaly" if spec.focus == "low" else "none")
    if kind == "focus_refinement" and spec.focus == old_side:
        kind = "range_refinement" if spec.anomaly_emphasis != "unchanged" else "palette_refinement"
    context = state["analysis_context"]
    shared_before = deepcopy(state["shared_range"])
    anomaly = state["anomaly_result"]
    mapping = None
    if kind == "palette_refinement":
        mapping = _range_override(shared_before)
    elif kind in {"range_refinement", "focus_refinement"}:
        mapping = optimize_color_range(
            context["field"].values, variable_name=variable, focus=new_focus,
            critical_value=spec.critical_value, anomaly_result=anomaly,
        )
        if spec.anomaly_emphasis == "stronger":
            positions = np.asarray(mapping["color_positions"], dtype=float)
            mapping["color_positions"] = (positions ** (1.3 if "high" in new_focus else 0.77)).tolist()
        if spec.range_intent in {"narrow", "widen"}:
            values = context["field"].values
            finite = values[np.isfinite(values)]
            span = mapping["display_max"] - mapping["display_min"]
            delta = span * 0.05 * (1 if spec.range_intent == "narrow" else -1)
            low = max(float(finite.min()), mapping["display_min"] + delta)
            high = min(float(finite.max()), mapping["display_max"] - delta)
            if low >= high:
                raise ValueError("The narrowed color range contains no valid values.")
            old_breaks = mapping["breakpoints"]
            old_positions = mapping["color_positions"]
            inner = [v for v in old_breaks[1:-1] if low < v < high]
            breaks = [low, *inner, high]
            raw = np.interp(breaks, old_breaks, old_positions)
            mapping["breakpoints"] = breaks
            mapping["color_positions"] = ((raw - raw[0]) / (raw[-1] - raw[0])).tolist()
            mapping["display_min"], mapping["display_max"] = low, high
        mapping["clipped_low_count"] = int(np.sum(context["field"].values < mapping["display_min"]))
        mapping["clipped_high_count"] = int(np.sum(context["field"].values > mapping["display_max"]))
        clipped = _coherent_clip_warning(mapping, anomaly)
        if clipped:
            raise ValueError(f"This range would clip a spatially coherent anomaly region: {', '.join(clipped)}. No change was applied.")
    output_dir = Path(context["output_dir"]).parent / uuid4().hex
    manifest = generate_palette_candidates(
        context["field"], variable_name=variable, focus=new_focus, output_dir=output_dir,
        unit=context["field"].attrs.get("units"), profile=result["profile"],
        anomaly_result=anomaly, top_k=3,
        rendering_config=RenderingConfig(**state["rendering_config"]),
        figure_title=state["revision_history"][-1]["title"] if state["revision_history"] else context["title"],
        colorbar_label=context["colorbar_label"], range_result_override=mapping,
        palette_intent=spec.palette_intent if spec.palette_intent != "unchanged" else None,
        palette_candidates_override=(_cached_palette_candidates(state["candidate_manifest"])
                                     if kind == "range_refinement" else None),
        quality_report_override=(state["candidate_manifest"].get("palette_quality_control")
                                 if kind == "range_refinement" else None),
    )
    updated = deepcopy(result)
    updated["candidate_manifest"] = manifest
    updated["selection"]["focus"] = new_focus
    updated["task_spec"]["focus"] = new_focus
    updated["style_recommendation"]["candidates"] = [c["palette_id"] for c in manifest["candidates"]]
    updated["focus_analysis"].update(cpt_min=manifest["shared_range"]["display_min"],
                                      cpt_max=manifest["shared_range"]["display_max"],
                                      decision=manifest["shared_range"]["range_strategy"])
    old_by_palette = {c["name"]: c for c in result["candidates"]}
    candidates = []
    for index, item in enumerate(manifest["candidates"]):
        candidate = deepcopy(old_by_palette.get(item["palette_id"], result["candidates"][0]))
        candidate.update(version="ABC"[index], name=item["palette_id"], display_name=item["palette_name"],
                         gmt_palette=item["palette_id"], output_path=item["figure_path"],
                         candidate_id=item["candidate_id"], scientific_score=item["palette_score"],
                         quality_score=item["palette_quality_score"], combined_score=item["palette_combined_score"])
        candidate["palette_analysis"]["why_suitable"] = item["palette_selection_reason"]
        candidates.append(candidate)
    updated["candidates"] = updated["candidate_figures"] = candidates
    updated["narrative"] = deepcopy(result.get("narrative", {}))
    updated["narrative"]["style_explanation"] = (
        f"Scientific focus: {new_focus}. Candidate palettes were chosen from the registry "
        "and rendered with one shared, deterministic numeric mapping."
    )
    updated["narrative"]["candidate_explanations"] = {
        item["palette_id"]: item["palette_selection_reason"] for item in manifest["candidates"]
    }
    winner = max(manifest["candidates"], key=lambda c: c["palette_diversity_adjusted_score"])
    updated["figure_recommendation"].update(
        version=winner["candidate_id"].split()[-1], name=winner["palette_id"],
        display_name=winner["palette_name"], gmt_palette=winner["palette_id"],
        score=winner["palette_diversity_adjusted_score"], output_path=winner["figure_path"],
    )
    updated["reproducibility"].update(candidate_manifest_path=manifest["manifest_path"],
                                      cpt_range=[manifest["shared_range"]["display_min"], manifest["shared_range"]["display_max"]],
                                      output_paths=[c["figure_path"] for c in manifest["candidates"]])
    updated["image_path"] = manifest["candidates"][0]["figure_path"]
    previous = {key: deepcopy(state.get(key)) for key in
                ("candidate_manifest", "shared_range", "selected_candidate_id", "selected_palette_id",
                 "current_figure_path", "rendering_config", "revision_history")}
    previous["result"] = result
    previous["context_output_dir"] = context["output_dir"]
    selected = (manifest["candidates"][0] if spec.palette_intent != "unchanged" else
                next((c for c in manifest["candidates"] if c["palette_id"] == state["selected_palette_id"]), manifest["candidates"][0]))
    state["candidate_manifest"], state["shared_range"] = manifest, manifest["shared_range"]
    state["selected_candidate_id"], state["selected_palette_id"] = selected["candidate_id"], selected["palette_id"]
    state["current_figure_path"] = selected["figure_path"]
    state["revision_history"] = []
    context["output_dir"] = str(output_dir)
    record = {"request": request, "refinement_type": kind, "spec": spec.to_dict(),
              "recomputed_modules": (["range_optimizer", "cpt", "candidate_renderer"]
                                     if kind == "range_refinement" else list(DEPENDENCIES[kind])),
              "range_before": [shared_before["display_min"], shared_before["display_max"]],
              "range_after": [manifest["shared_range"]["display_min"], manifest["shared_range"]["display_max"]],
              "palette_before": previous["selected_palette_id"], "palette_after": selected["palette_id"],
              "candidate": selected["candidate_id"], "previous_state": previous}
    state.setdefault("scientific_revision_history", []).append(record)
    return updated, record


def rollback_scientific_refinement(state):
    record = state["scientific_revision_history"].pop()
    previous = record["previous_state"]
    for key in ("candidate_manifest", "shared_range", "selected_candidate_id", "selected_palette_id",
                "current_figure_path", "rendering_config", "revision_history"):
        state[key] = deepcopy(previous[key])
    state["analysis_context"]["output_dir"] = previous["context_output_dir"]
    return previous["result"]
