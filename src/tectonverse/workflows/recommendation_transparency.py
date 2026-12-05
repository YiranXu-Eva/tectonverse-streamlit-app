"""Deterministic explanation of the existing candidate and range decisions."""

from tectonverse.visual.range_optimizer import optimize_color_range


def build_recommendation(manifest, field, variable, focus):
    candidates = manifest["candidates"]
    shared = manifest["shared_range"]
    range_details = shared
    if shared.get("robust_min") is None:
        range_details = optimize_color_range(
            field.values, variable_name=variable, focus=focus,
            anomaly_result=manifest["anomaly_result"],
        )
    # The manifest is authoritative after a manual range adjustment.
    bounds = (shared["display_min"], shared["display_max"])
    influence = shared.get("all_anomaly_influence") or {}
    reasoning = {
        "data_min": range_details["data_min"], "data_max": range_details["data_max"],
        "robust_min": range_details["robust_min"], "robust_max": range_details["robust_max"],
        "display_min": bounds[0], "display_max": bounds[1],
        "focus_interval": range_details["focus_interval"],
        "low_anomaly_preserved": bool(influence.get("low", {}).get("used")),
        "high_anomaly_preserved": bool(influence.get("high", {}).get("used")),
        "breakpoints": shared["breakpoints"], "color_positions": shared["color_positions"],
    }
    ordered = sorted(candidates, key=lambda c: (-c["palette_diversity_adjusted_score"], c["palette_id"]))
    winner = ordered[0]
    quality = winner.get("palette_quality_metrics") or {}
    reasons = [winner["palette_selection_reason"],
               f"Scientific compatibility score {winner['palette_score']:.1f}; visual quality score {winner['palette_quality_score']:.1f}."]
    if quality.get("lightness_monotonicity") is not None:
        reasons.append(f"Lightness monotonicity {quality['lightness_monotonicity']:.2f}; transition smoothness {quality.get('step_smoothness', 0):.2f}.")
    if influence.get("high", {}).get("used") or influence.get("low", {}).get("used"):
        reasons.append("Spatially coherent anomaly extrema were included in the shared range decision.")
    allocation = []
    for start, end, left, right in zip(shared["breakpoints"], shared["breakpoints"][1:],
                                       shared["color_positions"], shared["color_positions"][1:]):
        allocation.append({"value_interval": [start, end],
                           "color_fraction": round(right - left, 4)})
    comparisons = []
    for item in candidates:
        metrics = item.get("palette_quality_metrics") or {}
        comparisons.append({
            "candidate": item["candidate_id"], "palette_id": item["palette_id"],
            "palette_name": item["palette_name"],
            "science_score": item["palette_score"],
            "quality_score": item["palette_quality_score"],
            "final_score": item["palette_diversity_adjusted_score"],
            "quality_metrics": metrics,
            "selection_reason": item["palette_selection_reason"],
            "evidence": item.get("palette_evidence", []),
            "warnings": item.get("palette_quality_warnings", []),
            "difference_from_recommended": round(
                winner["palette_diversity_adjusted_score"] - item["palette_diversity_adjusted_score"], 4),
        })
    return {
        "recommended_candidate": winner["candidate_id"],
        "palette_id": winner["palette_id"], "palette_name": winner["palette_name"],
        "science_score": winner["palette_score"],
        "quality_score": winner["palette_quality_score"],
        "final_score": winner["palette_diversity_adjusted_score"],
        "score_components": {
            "science_compatibility": winner["palette_score"],
            "quality_control": winner["palette_quality_score"],
            "combined_before_diversity": winner["palette_combined_score"],
            "diversity_adjustment": round(winner["palette_diversity_adjusted_score"] - winner["palette_combined_score"], 4),
            "quality_metrics": winner.get("palette_quality_metrics") or {},
        },
        "score_rule": "Existing Palette Selector science score, quality control and diversity reranking; no additional score is invented.",
        "range_strategy": shared["range_strategy"], "range_reasoning": reasoning,
        "summary_reason": winner["palette_selection_reason"],
        "reasons": reasons,
        "comparison_with_other_candidates": comparisons,
        "anomaly_influence": influence,
        "color_allocation": allocation,
    }
