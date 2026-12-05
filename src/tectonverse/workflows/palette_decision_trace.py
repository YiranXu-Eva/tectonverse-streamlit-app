"""Explain the existing palette pipeline from its recorded decisions."""

from __future__ import annotations

from collections import Counter
import re

from tectonverse.visual.palette.palette_registry import PaletteRegistry


def _readable_reasons(raw: str) -> str:
    phrases = []
    for part in re.split(r"[；;]", raw):
        if "temperature relevance supported" in part:
            phrases.append("The source name explicitly refers to temperature")
        elif "compatible general sequential" in part:
            phrases.append("A compatible general sequential palette remains for comparison")
        elif "palette_type=sequential" in part:
            phrases.append("A sequential ramp suits a continuous field")
        elif "palette_type=diverging" in part:
            phrases.append("A diverging ramp suits signed departures")
        elif "supports continuous" in part:
            phrases.append("Suitable for a continuous field")
        elif "matches variable tag(s):" in part:
            phrases.append("Matches variable tags: " + part.split(":", 1)[1].strip())
        elif "supports high-focus" in part:
            phrases.append("Emphasizes high values")
        elif "supports low-focus" in part:
            phrases.append("Emphasizes low values")
        elif "supports both-focus" in part:
            phrases.append("Shows both high and low values")
        elif "supports neutral-focus" in part:
            phrases.append("Supports a balanced overview")
        elif "high anomaly is spatially coherent" in part:
            phrases.append("A spatially coherent high anomaly was detected")
        elif "preserves the scientific zero/reference center" in part:
            phrases.append("Zero lies at the palette midpoint")
        elif "recommended by rule" in part:
            phrases.append("Matches an existing scientific palette rule")
        elif part.strip():
            phrases.append(part.strip())
    return "; ".join(phrases)


def build_palette_decision_trace(manifest: dict, registry: PaletteRegistry | None = None) -> dict:
    """Describe actual gates and candidates without changing their ranking."""
    registry = registry or PaletteRegistry()
    profile = manifest["profile"]
    kind = profile.get("data_kind", "continuous")
    crosses_zero = bool(profile.get("crosses_zero"))
    expected = "categorical" if kind == "categorical" else "diverging" if crosses_zero else "sequential"
    catalogued, incompatible = [], []
    records = registry.list_all()
    for record in records:
        palette_id = record["palette_id"]
        palette_type = record.get("palette_type")
        if record.get("status") == "catalogued":
            catalogued.append(palette_id)
        elif ((kind == "continuous" and palette_type == "categorical")
              or (kind == "categorical" and palette_type != "categorical")
              or (kind == "continuous" and crosses_zero and palette_type != "diverging")
              or (record.get("source", {}).get("type") == "cpt_city" and palette_type != expected)):
            incompatible.append(palette_id)

    quality = manifest["palette_quality_control"]
    rejected = quality.get("rejected", [])
    rejection_counts = Counter(item.get("stage", "unknown") for item in rejected)
    candidates = []
    for candidate in manifest["candidates"]:
        record = registry.get(candidate["palette_id"])
        candidates.append({
            "candidate": candidate["candidate_id"],
            "palette_id": candidate["palette_id"],
            "palette_name": candidate["palette_name"],
            "palette_type": record["palette_type"],
            "reason": candidate["palette_selection_reason"],
            "reason_summary": _readable_reasons(candidate["palette_selection_reason"]),
            "quality_score": candidate["palette_quality_score"],
            "ranking_score": candidate["palette_diversity_adjusted_score"],
            "limitations": candidate.get("palette_quality_warnings") or [
                "Automated checks found no blocking issue; clarity and suitability still need expert comparison."
            ],
        })
    return {
        "variable": profile.get("variable_name") or profile.get("variable"),
        "data_kind": kind,
        "crosses_zero": crosses_zero,
        "expected_palette_type": expected,
        "focus": manifest.get("focus"),
        "registry_total": len(records),
        "catalogued_count": len(catalogued),
        "catalogued_examples": catalogued[:5],
        "incompatible_count": len(incompatible),
        "incompatible_examples": incompatible[:5],
        "selector_pool_size": quality.get("candidate_pool_size"),
        "quality_reject_count": rejection_counts["quality_gate"],
        "diversity_reject_count": rejection_counts["diversity_gate"],
        "rejected_examples": rejected[:8],
        "candidates": candidates,
    }
