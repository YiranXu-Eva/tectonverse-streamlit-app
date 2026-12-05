"""Generate and describe comparable scientific map candidates."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import pygmt

from tectonverse.visual import plot_map


PALETTE_MAP = {
    "cns_warm": "lajolla",
    "cns_cool": "oslo",
    "batlow": "batlow",
    "cns_blue_red": "polar",
    "cns_cool_warm": "roma",
    "vik": "vik",
    "categorical_soft": "lajolla",
    "categorical_nature": "oleron",
    "categorical_colorblind": "batlow",
}

DEFAULT_CANDIDATES = {
    "sequential": ["cns_warm", "cns_cool", "batlow"],
    "diverging": ["cns_blue_red", "cns_cool_warm", "vik"],
    "categorical": [
        "categorical_soft",
        "categorical_nature",
        "categorical_colorblind",
    ],
}

PALETTE_PROFILES = {
    "cns_warm": {
        "display_name": "Warm Scientific Sequential",
        "category": "sequential",
        "value_representation": "Low values are dark; medium values shift through red-orange; high values become bright yellow.",
        "strengths": ["Strong visual emphasis on high values", "Intuitive for absolute temperature fields"],
        "limitations": ["High-value regions carry more visual weight than the rest of the field"],
        "best_use_case": "Tasks that explicitly emphasize high temperature or other high-value anomalies.",
        "readability_score": 4,
        "publication_score": 4,
        "high_focus_score": 5,
        "low_focus_score": 2,
    },
    "cns_cool": {
        "display_name": "Cool Scientific Sequential",
        "category": "sequential",
        "value_representation": "Low values are dark blue-black; medium values become blue; high values approach pale blue-white.",
        "strengths": ["Restrained appearance", "Good separation of low and middle values"],
        "limitations": ["High-temperature emphasis is less intuitive than a warm palette"],
        "best_use_case": "Reading broad spatial gradients without making warm anomalies visually dominant.",
        "readability_score": 4,
        "publication_score": 4,
        "high_focus_score": 3,
        "low_focus_score": 4,
    },
    "batlow": {
        "display_name": "Perceptually Uniform Scientific",
        "category": "sequential",
        "value_representation": "Values progress through a balanced dark-blue, green, orange, and light-magenta sequence.",
        "strengths": ["Stable quantitative interpretation", "Color-vision-friendly scientific design"],
        "limitations": ["High-temperature emphasis is less immediate than a dedicated warm palette"],
        "best_use_case": "Publication figures and balanced quantitative comparison across the full range.",
        "readability_score": 5,
        "publication_score": 5,
        "high_focus_score": 4,
        "low_focus_score": 4,
    },
    "cns_blue_red": {
        "display_name": "Blue–Red Diverging",
        "category": "diverging",
        "value_representation": "Negative departures are blue, the center is light, and positive departures are red.",
        "strengths": ["Strong sign separation", "Clear positive and negative anomaly emphasis"],
        "limitations": ["Should not be used when there is no meaningful center"],
        "best_use_case": "Signed anomaly fields centered on zero or another scientifically meaningful reference.",
        "readability_score": 4,
        "publication_score": 4,
        "high_focus_score": 5,
        "low_focus_score": 5,
    },
    "cns_cool_warm": {
        "display_name": "Balanced Cool–Warm Diverging",
        "category": "diverging",
        "value_representation": "Cool and warm hues move symmetrically away from a muted central value.",
        "strengths": ["Balanced two-sided comparison", "Moderate visual contrast"],
        "limitations": ["A muted center may reduce visibility of small departures"],
        "best_use_case": "Comparing negative and positive departures with restrained visual weight.",
        "readability_score": 4,
        "publication_score": 5,
        "high_focus_score": 4,
        "low_focus_score": 4,
    },
    "vik": {
        "display_name": "Perceptually Uniform Diverging",
        "category": "diverging",
        "value_representation": "Perceptually balanced cool and warm branches meet at a light central reference.",
        "strengths": ["Stable quantitative comparison", "Balanced treatment of both signs"],
        "limitations": ["Requires a meaningful central reference value"],
        "best_use_case": "Publication-ready signed anomaly maps and quantitative two-sided comparison.",
        "readability_score": 5,
        "publication_score": 5,
        "high_focus_score": 4,
        "low_focus_score": 4,
    },
    "categorical_soft": {
        "display_name": "Soft Categorical",
        "category": "categorical",
        "value_representation": "Classes use visually gentle color differences.",
        "strengths": ["Low visual fatigue"],
        "limitations": ["Neighboring classes can be less distinct"],
        "best_use_case": "Maps with a small number of broad classes.",
        "readability_score": 3,
        "publication_score": 3,
        "high_focus_score": 3,
        "low_focus_score": 3,
    },
    "categorical_nature": {
        "display_name": "Earth-Toned Categorical",
        "category": "categorical",
        "value_representation": "Classes use earth-oriented hues.",
        "strengths": ["Geoscience-oriented appearance"],
        "limitations": ["Color distances vary between classes"],
        "best_use_case": "Qualitative geological unit maps.",
        "readability_score": 4,
        "publication_score": 4,
        "high_focus_score": 3,
        "low_focus_score": 3,
    },
    "categorical_colorblind": {
        "display_name": "Accessible Categorical",
        "category": "categorical",
        "value_representation": "Classes prioritize robust perceptual separation.",
        "strengths": ["Accessibility-oriented comparison"],
        "limitations": ["Not intended to encode an ordered magnitude"],
        "best_use_case": "Discrete classes where accessibility is a priority.",
        "readability_score": 5,
        "publication_score": 5,
        "high_focus_score": 3,
        "low_focus_score": 3,
    },
}

STYLE_PRESETS = {
    "nature_like": {
        "title_template": "{variable_cap}, {depth:g} km",
        "colorbar_template": "{variable_cap} ({unit})",
    },
    "cns_like": {
        "title_template": "{variable_cap} at {depth:g} km Depth",
        "colorbar_template": "{variable_cap} ({unit})",
    },
    "neutral": {
        "title_template": "{variable_cap} at {depth:g} km Depth",
        "colorbar_template": "{variable_cap} ({unit})",
    },
}


def resolve_gmt_palette(candidate: str, palette_type: str) -> str:
    """Map a StyleAdvisor candidate to a real GMT palette."""
    if candidate in PALETTE_MAP:
        return PALETTE_MAP[candidate]
    return "vik" if palette_type == "diverging" else "batlow"


def _first_three_candidates(recommendation: dict[str, Any]) -> list[str]:
    palette_type = recommendation.get("palette_type", "sequential")
    requested = list(recommendation.get("candidates") or [])
    defaults = DEFAULT_CANDIDATES.get(palette_type, DEFAULT_CANDIDATES["sequential"])
    candidates = []
    for candidate in [*requested, *defaults]:
        if candidate not in candidates:
            candidates.append(candidate)
        if len(candidates) == 3:
            break
    return candidates


def _safe_filename(value: str) -> str:
    return "".join(
        character if character.isalnum() else "_" for character in value
    ).strip("_") or "candidate"


def _smooth_for_display(field: Any) -> Any:
    """Gently smooth a display copy while preserving source data and NaN locations."""
    windows = {dimension: 3 for dimension in field.dims}
    smoothed = field.rolling(windows, center=True, min_periods=1).mean()
    smoothed = smoothed.rolling(windows, center=True, min_periods=1).mean()
    return smoothed.where(field.notnull())


def analyze_palette_candidate(
    candidate: str,
    *,
    palette_type: str,
    focus: str,
    style: str,
) -> dict[str, Any]:
    """Build deterministic palette analysis and explicit comparison scores."""
    profile = dict(PALETTE_PROFILES.get(candidate, PALETTE_PROFILES["batlow"]))
    category_fit = 5 if profile["category"] == palette_type else 2
    if focus in {"high_temperature_anomaly", "high_values", "positive_anomaly"}:
        focus_score = profile["high_focus_score"]
    elif focus in {"low_temperature_anomaly", "low_values", "negative_anomaly"}:
        focus_score = profile["low_focus_score"]
    else:
        focus_score = max(profile["high_focus_score"], profile["low_focus_score"])

    publication_weight = 4 if style in {"nature_like", "cns_like"} else 3
    score = (
        profile["readability_score"] * 3
        + focus_score * 4
        + profile["publication_score"] * publication_weight
        + category_fit * 4
    )
    profile.update(
        {
            "candidate": candidate,
            "palette_category": profile.pop("category"),
            "why_suitable": (
                f"Its {palette_type} semantics match the deterministic StyleAdvisor "
                "classification for the selected field."
                if category_fit == 5
                else "Its visual semantics are a fallback rather than an exact data-type match."
            ),
            "anomaly_handling": (
                "Potential statistical extremes remain in the field and are encoded "
                "through the continuous color scale without geometric outlines."
            ),
            "focus_alignment_score": focus_score,
            "data_type_fit_score": category_fit,
            "overall_score": score,
            "scoring_rule": (
                "3×readability + 4×focus alignment + publication weight×publication "
                "+ 4×data-type fit"
            ),
        }
    )
    return profile


def generate_candidate_maps(
    *,
    field: Any,
    variable: str,
    actual_depth: float,
    unit: str | None,
    focus_analysis: dict[str, Any],
    style: str,
    recommendation: dict[str, Any],
    output_dir: str | Path,
    high_anomaly_mask: Any = None,
    low_anomaly_mask: Any = None,
) -> list[dict[str, Any]]:
    """Generate a separate CPT, map, and analysis for three candidates."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    palette_type = recommendation.get("palette_type", "sequential")
    candidates = _first_three_candidates(recommendation)
    style_key = style if style in STYLE_PRESETS else "neutral"
    style_preset = STYLE_PRESETS[style_key]
    plot_style = style if style in {"nature_like", "cns_like"} else "nature_like"
    focus = focus_analysis.get("focus", "none")

    variable_cap = variable.replace("_", " ").title()
    title = style_preset["title_template"].format(
        variable_cap=variable_cap,
        depth=actual_depth,
    )
    colorbar_label = (
        style_preset["colorbar_template"].format(variable_cap=variable_cap, unit=unit)
        if unit
        else variable_cap
    )

    run_id = uuid4().hex[:10]
    safe_variable = _safe_filename(variable)
    display_field = _smooth_for_display(field)
    generated = []

    for index, candidate in enumerate(candidates, start=1):
        gmt_palette = resolve_gmt_palette(candidate, palette_type)
        palette_analysis = analyze_palette_candidate(
            candidate,
            palette_type=palette_type,
            focus=focus,
            style=style,
        )
        file_stem = f"{safe_variable}_{run_id}_{index}_{_safe_filename(candidate)}"
        cpt_path = output_dir / f"{file_stem}.cpt"
        image_path = output_dir / f"{file_stem}.png"

        pygmt.makecpt(
            cmap=gmt_palette,
            series=[focus_analysis["cpt_min"], focus_analysis["cpt_max"]],
            output=str(cpt_path),
        )
        plot_map(
            grid=display_field,
            cmap=str(cpt_path),
            output_path=str(image_path),
            title=title,
            colorbar_label=colorbar_label,
            style=plot_style,
        )

        generated.append(
            {
                "version": chr(64 + index),
                "name": candidate,
                "display_name": palette_analysis["display_name"],
                "gmt_palette": gmt_palette,
                "palette_type": palette_type,
                "palette_analysis": palette_analysis,
                "cpt_range": [
                    float(focus_analysis["cpt_min"]),
                    float(focus_analysis["cpt_max"]),
                ],
                "cpt_path": str(cpt_path),
                "output_path": str(image_path),
                "display_processing": (
                    "Two-pass 3×3 rolling mean applied only to the rendered copy; "
                    "statistics and anomaly detection use the unchanged source field."
                ),
            }
        )

    return generated
