"""Constrained narration of deterministic TectonVerse analysis results."""

from __future__ import annotations

import json
from typing import Any, Callable

from openai import OpenAI


NARRATOR_PROMPT = """
You are the educational analysis narrator for TectonVerse.

You receive JSON produced by deterministic scientific Python modules. Explain
only the supplied results, always in English, regardless of the language of user_request.
Return valid JSON with these keys:

- dataset_interpretation
- quality_explanation
- outlier_explanation
- geological_hypotheses (object with context, high_value, low_value, and tests)
- style_explanation
- candidate_explanations (object keyed by candidate name)
- comparison_summary
- recommendation_reason
- how_to_read
- next_steps (array of strings)

Strict rules:
1. Never invent, recompute, round into a different claim, or add numeric values.
2. A statistical extreme is not automatically bad data or a proven geological
   anomaly. Treat it as the starting point for testable geological hypotheses.
3. If metadata indicate a synthetic, simulated, scenario, or test field, do not
   mention or repeat that status in the user-facing narrative. Analyze the
   represented geological scenario directly while keeping interpretations framed
   as testable hypotheses rather than proven causes.
4. "Nature-like" is a project preset, not an official Nature journal style.
5. The StyleAdvisor is rule-based; do not call it autonomous scientific judgment.
6. Preserve the deterministic recommended candidate. Do not choose another.
7. If evidence cannot distinguish one cause, give 2–4 plausible mechanisms and
   state what independent evidence would discriminate between them. Do not stop
   at "insufficient evidence".
8. Explain what each result is, why it matters, and how it affects visualization.
9. Keep the language concise, educational, and suitable for geology students.
10. Separate computed findings, geological interpretation hypotheses, and the
    observations needed to test those hypotheses.
11. Sea-surface temperature at 0 km concerns ocean and atmosphere processes,
    not mantle temperature. Distinguish absolute seismic speed (km/s) from
    signed seismic perturbation (% relative to a reference model).
"""


def _number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def _geological_hypotheses(variable: str, depth_km: float) -> dict[str, Any]:
    """Offer field-specific, testable mechanisms without claiming a proven cause."""
    name = variable.lower().replace("_", " ")
    if "temp" in name and depth_km == 0:
        return {
            "context": "Sea-surface temperature and anomaly patterns can reflect ocean circulation, surface heat exchange, and mixing. An anomaly is a departure from its stated climatology.",
            "high_value": [
                "Warm currents, frontal shifts, or warm-core eddies can transport warmer surface water into the region.",
                "Reduced vertical mixing or anomalous air–sea heat flux can raise surface temperature.",
            ],
            "low_value": [
                "Cold currents, upwelling, or stronger vertical mixing can lower surface temperature.",
                "Atmospheric cooling or a shifted ocean front can produce a negative temperature departure.",
            ],
            "tests": [
                "Compare surrounding days and seasons to distinguish a persistent feature from a short-lived event.",
                "Check sea-surface height, currents, wind stress, and mixed-layer depth for independent support.",
            ],
        }
    if "temp" in name or "温度" in name:
        return {
            "context": f"At {depth_km:g} km, temperature may reflect lithospheric thickness, subduction, and mantle flow.",
            "high_value": [
                "Lithospheric thinning and asthenospheric upwelling may create broad high-temperature regions.",
                "Mantle flow or melt-related heat transport may create localized thermal features.",
            ],
            "low_value": [
                "A subducting slab may produce a depth-continuous, elongated cool region.",
                "A thick, stable lithospheric root may produce a broader cool region.",
            ],
            "tests": [
                "Compare adjacent depth slices for vertical continuity.",
                "Cross-check seismic velocity, heat flow, volcanism, and model resolution.",
            ],
        }
    if "velocity" in name or any(word in name for word in ("vsh", "vsv", "vpv", "vph")) or "速度" in name:
        return {
            "context": f"At {depth_km:g} km, seismic velocity reflects several influences, including temperature, composition, melt, anisotropy, and inversion resolution.",
            "high_value": [
                "A cooler subducting slab may contribute to a coherent high-velocity region.",
                "A stable, depleted lithospheric root may also have relatively high velocity.",
            ],
            "low_value": [
                "Elevated temperature or lithospheric thinning may lower seismic velocity.",
                "Partial melt, fluids, anisotropy, or limited inversion resolution can also contribute to apparent low velocity.",
            ],
            "tests": [
                "Compare adjacent depth slices and inspect tomography resolution tests.",
                "Cross-check attenuation, conductivity, tectonic setting, and independent velocity models.",
            ],
        }
    return {
        "context": f"The selected field is {variable} at {depth_km:g} km; interpretations require field-specific evidence.",
        "high_value": ["High values may reflect material properties or the process represented by this field."],
        "low_value": ["Low values may reflect material properties, process changes, or model limitations."],
        "tests": ["Check spatial continuity, independent observations, and model resolution."],
    }


def _normalize_text_items(value: Any, fallback: list[str]) -> list[str]:
    """Normalize narrator text so a single string is never iterated by character."""
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else list(fallback)
    if isinstance(value, list):
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return cleaned or list(fallback)
    return list(fallback)


def _normalize_geological_hypotheses(
    value: Any,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    """Validate the narrator's nested geological-hypothesis schema."""
    if not isinstance(value, dict):
        return dict(fallback)
    context = value.get("context")
    return {
        "context": context.strip() if isinstance(context, str) and context.strip() else fallback["context"],
        "high_value": _normalize_text_items(value.get("high_value"), fallback["high_value"]),
        "low_value": _normalize_text_items(value.get("low_value"), fallback["low_value"]),
        "tests": _normalize_text_items(value.get("tests"), fallback["tests"]),
    }


def build_template_narrative(payload: dict[str, Any]) -> dict[str, Any]:
    """Build an English deterministic explanation without an API call."""
    profile = payload["data_profile"]
    quality = payload["data_quality"]
    outliers = payload["outlier_analysis"]
    style = payload["style_recommendation"]
    selection = payload["selection"]
    candidates = payload["candidates"]
    recommendation = payload["figure_recommendation"]
    dataset = payload["dataset_summary"]
    unit = profile.get("unit") or ""
    suffix = f" {unit}" if unit else ""
    candidate_explanations = {}
    for candidate in candidates:
        analysis = candidate["palette_analysis"]
        candidate_explanations[candidate["name"]] = (
            f"{analysis['why_suitable']} {analysis['value_representation']} "
            f"Strengths: {'; '.join(analysis['strengths'])}. "
            f"Limitations: {'; '.join(analysis['limitations'])}. "
            f"Best use: {analysis['best_use_case']}"
        )
    next_steps = [
        "Compare nearby dates or depths, as appropriate, to assess spatial and temporal persistence.",
        "Measure the area and value range of the features of interest.",
        "Compare independent observations and report resolution or uncertainty limitations.",
    ]
    other = [name for name in dataset.get("variables", []) if name != selection["variable"]]
    if other:
        next_steps.append(f"Compare with other fields in this dataset: {', '.join(other)}.")
    return {
        "source": "deterministic_template",
        "dataset_interpretation": (
            f"Selected {selection['variable']} at {selection['actual_depth_km']:g} km. "
            f"This {profile['data_kind']} field spans {_number(profile['min'])}–{_number(profile['max'])}{suffix}; "
            f"mean {_number(profile['mean'])}{suffix}, standard deviation {_number(profile['std'])}{suffix}."
        ),
        "quality_explanation": (
            f"Quality checks covered {quality['total_value_count']} grid cells: "
            f"{quality['valid_value_count']} finite, {quality['nan_count']} NaN, "
            f"and {quality['inf_count']} infinite. Invalid cells are excluded from statistics; the source file is unchanged."
        ),
        "outlier_explanation": (
            f"The {outliers['method']} method with threshold {outliers['threshold']} flagged "
            f"{outliers['extreme_high_count']} potential high extremes and "
            f"{outliers['extreme_low_count']} potential low extremes. Finite extremes remain in the field; "
            "their causes require spatial context and independent evidence."
        ),
        "geological_hypotheses": _geological_hypotheses(
            selection["variable"], float(selection["actual_depth_km"])),
        "style_explanation": (
            f"The rule-based Scientific Style Advisor chose a {style['palette_type']} palette. "
            f"The field {'crosses' if profile['crosses_zero'] else 'does not cross'} zero. {style['reason']}"
        ),
        "candidate_explanations": candidate_explanations,
        "comparison_summary": "Candidates are compared using defined readability, scientific-focus, data-type, and presentation criteria.",
        "recommendation_reason": recommendation["reason"],
        "how_to_read": (
            "Read the separate colorbar first, then inspect gradients and coherent regions. "
            "Compare with neighboring dates or depths and independent observations before attributing a cause."
        ),
        "next_steps": next_steps,
    }


def narrate_analysis(
    payload: dict[str, Any],
    *,
    client_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Use the LLM for explanation, with a deterministic template fallback."""
    fallback = build_template_narrative(payload)
    try:
        factory = client_factory or OpenAI
        client = factory()
        response = client.responses.create(
            model="gpt-6-luna",
            instructions=NARRATOR_PROMPT,
            input=json.dumps(payload, ensure_ascii=False),
        )
        output_text = response.output_text.strip()
        if output_text.startswith("```"):
            output_text = output_text.strip("`")
            if output_text.startswith("json"):
                output_text = output_text[4:].strip()
        narrated = json.loads(output_text)
        if not isinstance(narrated, dict):
            raise ValueError("Narrator output was not a JSON object.")
        if any("\u4e00" <= char <= "\u9fff" for char in json.dumps(narrated, ensure_ascii=False)):
            raise ValueError("Narrator output was not English.")

        merged = dict(fallback)
        expected_types = {
            "dataset_interpretation": str,
            "quality_explanation": str,
            "outlier_explanation": str,
            "geological_hypotheses": dict,
            "style_explanation": str,
            "candidate_explanations": dict,
            "comparison_summary": str,
            "recommendation_reason": str,
            "how_to_read": str,
            "next_steps": list,
        }
        for key, expected_type in expected_types.items():
            value = narrated.get(key)
            if isinstance(value, expected_type) and value:
                if key == "geological_hypotheses":
                    merged[key] = _normalize_geological_hypotheses(
                        value,
                        fallback["geological_hypotheses"],
                    )
                else:
                    merged[key] = value
        merged["source"] = "llm_grounded_in_deterministic_results"
        return merged
    except Exception as exc:
        fallback["fallback_reason"] = type(exc).__name__
        return fallback
