"""TectonVerse AI geoscience analysis and visualization workspace."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import html
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import streamlit as st

# PyGMT starts a global modern-mode session at import time. Keep its session
# directory fixed before importing any tectonverse module that imports PyGMT.
_PROJECT_ROOT = Path(__file__).resolve().parent
_GMT_USERDIR = _PROJECT_ROOT / "outputs" / "streamlit" / ".gmt"
os.environ.setdefault("GMT_USERDIR", str(_GMT_USERDIR))
Path(os.environ["GMT_USERDIR"]).mkdir(parents=True, exist_ok=True)

from tectonverse.workflows import execute_visualization_workflow
from tectonverse.workflows.demo_catalog import REAL_DEMOS
from tectonverse.workflows.conversation_state import (
    initialize_session_state, select_candidate, rollback_revision,
)
from tectonverse.workflows.figure_revision_service import parse_revision_request
from tectonverse.workflows.figure_revision_service import _local_actions
from tectonverse.workflows.figure_revision_schema import apply_rendering_patch
from tectonverse.workflows.recommendation_transparency import build_recommendation
from tectonverse.workflows.palette_feedback import record_palette_feedback
from tectonverse.workflows.palette_decision_trace import build_palette_decision_trace
from tectonverse.visual.palette.palette_registry import PaletteRegistry
from tectonverse.workflows.scientific_refinement import classify_refinement, parse_scientific_refinement
from tectonverse.workflows.scientific_refinement_service import (
    apply_scientific_refinement, rollback_scientific_refinement,
)
from tectonverse.workflows.streamlit_candidate_controller import (
    load_analysis_field, render_selected_revision, manual_color_mapping,
    preview_selected_range, commit_manual_range, summarize_color_range,
)
from tectonverse.visual.rendering import RenderingConfig, SCIENTIFIC_PAPER_STYLE_V03


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = REAL_DEMOS[0].path
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "streamlit"



@contextmanager
def _data_source(uploaded_file: Any, default_path: Path | None = None) -> Iterator[tuple[Path, str]]:
    """Yield sample data or materialize a Streamlit upload temporarily."""
    if uploaded_file is None:
        path = default_path or DEFAULT_DATA_PATH
        yield path, str(path.relative_to(PROJECT_ROOT))
        return
    if uploaded_file.size == 0:
        raise ValueError("The uploaded NetCDF file is empty.")
    with TemporaryDirectory(prefix="tectonverse_upload_") as temporary_directory:
        uploaded_path = Path(temporary_directory) / "uploaded_data.nc"
        with uploaded_path.open("wb") as destination:
            destination.write(uploaded_file.getbuffer())
        yield uploaded_path, uploaded_file.name


def plan_request(user_request: str) -> dict[str, Any]:
    """Call the existing planner lazily so the interface can open without a key."""
    from tectonverse.ai.planner import plan_task

    return plan_task(user_request)


def execute_task(
    task_spec: dict[str, Any],
    data_path: Path,
    data_label: str,
    user_request: str = "Geoscience visualization request",
    progress_callback: Any = None,
    narrator_client_factory: Any = None,
) -> dict[str, Any]:
    """Compatibility wrapper around the reusable workflow module."""
    return execute_visualization_workflow(
        task_spec=task_spec,
        data_path=data_path,
        data_label=data_label,
        user_request=user_request,
        output_dir=OUTPUT_DIR,
        progress_callback=progress_callback,
        narrator_client_factory=narrator_client_factory,
    )


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):,.{digits}f}"


def _render_metric_cards(
    items: list[tuple[str, Any]],
    *,
    columns: int = 3,
) -> None:
    """Render responsive metric cards without Streamlit's ellipsis truncation."""
    cards = []
    for label, value in items:
        safe_label = html.escape(str(label))
        safe_value = html.escape(str(value))
        cards.append(
            '<div class="tv-metric-card">'
            f'<div class="tv-metric-label">{safe_label}</div>'
            f'<div class="tv-metric-value" title="{safe_value}">{safe_value}</div>'
            "</div>"
        )
    st.markdown(
        f'<div class="tv-metric-grid" style="--tv-columns:{columns}">'
        + "".join(cards)
        + "</div>",
        unsafe_allow_html=True,
    )


def _text_items(value: Any) -> list[str]:
    """Return complete text items without splitting a string into characters."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _append_history(result: dict[str, Any]) -> None:
    """Keep a compact, session-local record of completed requests."""
    selection = result["selection"]
    recommendation = result["figure_recommendation"]
    history = st.session_state.setdefault("analysis_history", [])
    history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M"),
            "request": result["user_request"],
            "source": selection["data_source"],
            "variable": selection["variable"],
            "depth_km": selection["actual_depth_km"],
            "recommendation": recommendation["display_name"],
            "output_path": recommendation["output_path"],
        },
    )
    del history[8:]


def _render_sidebar() -> None:
    """Render useful session history in place of the old anomaly legend."""
    with st.sidebar:
        st.markdown("## Session History")
        history = st.session_state.setdefault("analysis_history", [])
        if not history:
            st.caption("Completed analyses from this browser session will appear here.")
        for index, item in enumerate(history):
            label = (
                f"{item['time']} · {item['variable']} "
                f"@ {item['depth_km']:g} km"
            )
            with st.expander(label, expanded=index == 0):
                st.markdown("**Request**")
                st.write(item["request"])
                st.markdown("**Data source**")
                st.caption(item["source"])
                st.markdown("**Recommended palette**")
                st.caption(item["recommendation"])
        if history and st.button("Clear session history", width="stretch"):
            history.clear()
            st.rerun()

        st.divider()
        st.markdown("### Quick Start")
        st.markdown(
            "1. Choose a NOAA or EarthScope example, or upload a NetCDF file\n"
            "2. Check the field, depth, focus, and map extent\n"
            "3. Generate three comparable figures and inspect the palette evidence"
        )
        st.caption(
            "History is stored only in the current Streamlit session and disappears "
            "when the session is reset."
        )


def _render_task_understanding(result: dict[str, Any]) -> None:
    st.header("1. AI Task Understanding")
    selection = result["selection"]
    _render_metric_cards(
        [
            ("Variable", selection["variable"]),
            ("Selected depth", f"{selection['actual_depth_km']:g} km"),
            ("Scientific focus", selection["focus"].replace("_", " ")),
            ("Style preset", selection["style"].replace("_", " ")),
        ],
        columns=4,
    )
    st.markdown(result["narrative"]["dataset_interpretation"])
    with st.expander("Technical details · AI TaskSpec"):
        st.json(result["task_spec"])


def _render_dataset_overview(result: dict[str, Any]) -> None:
    st.header("2. Dataset Overview")
    summary = result["dataset_summary"]
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Source**")
        st.code(summary["source"])
        st.markdown("**Dimensions**")
        st.json(summary["dimensions"])
    with right:
        st.markdown("**Variables**")
        st.write(", ".join(summary["variables"]))
        st.markdown("**Coordinates**")
        st.write(", ".join(summary["coordinates"]))


def _render_data_quality(result: dict[str, Any]) -> None:
    st.header("3. Data Quality")
    quality = result["data_quality"]
    coverage = result.get("map_coverage", {})
    coordinate_status = "Passed" if not any(
        item.get("status") != "passed"
        for item in quality["coordinate_checks"].values()
    ) else "Review"
    _render_metric_cards(
        [
            ("Valid values", f"{quality['valid_value_count']:,}"),
            ("Missing values", f"{quality['nan_count']:,}"),
            ("Missing ratio", f"{quality['nan_ratio']:.2%}"),
            ("Infinite values", f"{quality['inf_count']:,}"),
            ("Coordinate check", coordinate_status),
        ],
        columns=3,
    )
    if quality["status"] == "passed":
        st.success("Data-quality checks passed for the selected map field.")
    else:
        for issue in quality["issues"]:
            st.warning(issue["message"])
    if coverage.get("applied"):
        west, east, south, north = coverage["plot_region"]
        st.info(
            "Cropped to the largest complete-coverage rectangle: "
            f"{west:g}–{east:g}°E, {south:g}–{north:g}°N. "
            f"Retained {coverage['retained_valid_fraction']:.1%} of the original valid cells. "
            "Statistics, anomaly detection, and all three figures use this region. The source NetCDF is unchanged."
        )
    elif coverage.get("edge_missing") and coverage.get("surface_type") != "ocean":
        st.warning(
            f"The source slice contains {coverage['source_missing_fraction']:.1%} missing cells; "
            "some lie at the map edge. White gaps mean no data, not ocean or zero. "
            "Choose the complete-coverage extent above and rerun to crop irregular gaps."
        )
    st.info(result["narrative"]["quality_explanation"])
    with st.expander("Coordinate ranges and declared missing values"):
        st.json(
            {
                "declared_missing_values": quality["declared_missing_values"],
                "coordinate_checks": quality["coordinate_checks"],
                "constant_field": quality["constant_field"],
                "nearly_constant_field": quality["nearly_constant_field"],
            }
        )


def _render_profile(result: dict[str, Any]) -> None:
    st.header("4. Statistical Profile")
    profile = result["profile"]
    unit = profile.get("unit") or ""
    suffix = f" {unit}" if unit else ""
    _render_metric_cards(
        [
            ("Minimum", _format_number(profile["min"]) + suffix),
            ("Maximum", _format_number(profile["max"]) + suffix),
            ("Mean", _format_number(profile["mean"]) + suffix),
            ("Std. deviation", _format_number(profile["std"]) + suffix),
            ("Data kind", profile["data_kind"].title()),
            ("Crosses zero", "Yes" if profile["crosses_zero"] else "No"),
        ],
        columns=3,
    )
    st.markdown(
        "**Learning note.** Standard deviation describes dispersion around the mean. "
        "A larger value generally indicates stronger spatial variability and a need "
        "to preserve enough color-scale resolution."
    )


def _render_anomaly_analysis(result: dict[str, Any]) -> None:
    st.header("5. Anomaly & Outlier Analysis")
    outliers = result["outlier_analysis"]
    _render_metric_cards(
        [
            ("Method", outliers["method"]),
            ("Threshold", _format_number(outliers["threshold"], 2)),
            ("Extreme high", f"{outliers['extreme_high_count']:,}"),
            ("Extreme low", f"{outliers['extreme_low_count']:,}"),
            ("Extreme ratio", f"{outliers['extreme_ratio']:.2%}"),
        ],
        columns=3,
    )
    st.info(result["narrative"]["outlier_explanation"])
    anomaly = result["candidate_manifest"]["anomaly_result"]
    for side, label in (("high", "High-value"), ("low", "Low-value")):
        regions = anomaly.get(f"{side}_regions") or []
        st.write(f"**{label} spatially coherent regions: {len(regions)}**")
        for region in regions[:3]:
            st.caption(
                f"{region.get('region_id', '')} · center ~{region.get('center_latitude', 0):.2f}°N, "
                f"{region.get('center_longitude', 0):.2f}°E · "
                f"extent {region.get('latitude_min', 0):.2f}–{region.get('latitude_max', 0):.2f}°N / "
                f"{region.get('longitude_min', 0):.2f}–{region.get('longitude_max', 0):.2f}°E · "
                f"{region.get('n_cells', 0)} cells · peak {region.get('peak_value', 0):.2f} · "
                f"mean {region.get('value_mean', 0):.2f} · {region.get('spatial_pattern', '')}"
            )
    st.caption("Statistical extremes, spatially coherent anomalies, and geological interpretations are distinct levels of evidence. Proposed causes remain testable hypotheses.")
    st.caption(
        "Potential statistical extremes are preserved by default because they may "
        "represent meaningful geological structure rather than bad data."
    )

    hypotheses = result["narrative"].get("geological_hypotheses", {})
    if hypotheses:
        st.markdown("#### Plausible Geological Causes")
        st.caption(hypotheses.get("context", ""))
        high_column, low_column = st.columns(2)
        with high_column:
            with st.container(border=True):
                st.markdown("**Higher-value anomaly hypotheses**")
                for item in _text_items(hypotheses.get("high_value", [])):
                    st.markdown(f"- {item}")
        with low_column:
            with st.container(border=True):
                st.markdown("**Lower-value anomaly hypotheses**")
                for item in _text_items(hypotheses.get("low_value", [])):
                    st.markdown(f"- {item}")

        with st.expander("Evidence that can distinguish these hypotheses", expanded=True):
            for item in _text_items(hypotheses.get("tests", [])):
                st.markdown(f"- {item}")

    with st.expander("Thresholds and approximate regions"):
        st.json(
            {
                "lower_value_threshold": outliers["lower_value_threshold"],
                "upper_value_threshold": outliers["upper_value_threshold"],
                "extreme_high_range": outliers["extreme_high_range"],
                "extreme_low_range": outliers["extreme_low_range"],
                "high_region": outliers["high_region"],
                "low_region": outliers["low_region"],
            }
        )


def _render_strategy(result: dict[str, Any]) -> None:
    st.header("6. Visualization Strategy")
    strategy = result["style_recommendation"]
    left, right = st.columns([1, 2])
    with left:
        _render_metric_cards(
            [("Palette type", strategy["palette_type"].title())],
            columns=1,
        )
        st.markdown("**Candidates**")
        st.write(" · ".join(strategy["candidates"]))
    with right:
        st.markdown(result["narrative"]["style_explanation"])
        st.markdown(f"**Learning note.** {strategy['educational_note']}")


def _render_candidates(result: dict[str, Any]) -> None:
    st.header("7. Candidate Scientific Figures")
    st.caption(
        "Potential statistical extremes remain in the data and are shown through "
        "the continuous color scale. No boxed anomaly outlines are added."
    )
    st.caption(
        "Contours show field values at the selected depth; coastlines show surface geography. Subsurface velocity contours may cross coastlines. "
        "The two lines represent different depths. Contours are omitted where data are missing."
    )
    with st.expander("Palette selection evidence · field → screening → candidates", expanded=True):
        _render_decision_trace(build_palette_decision_trace(result["candidate_manifest"]))
    columns = st.columns(3)
    narrative = result["narrative"]["candidate_explanations"]
    registry = PaletteRegistry()
    for column, candidate in zip(columns, result["candidates"]):
        analysis = candidate["palette_analysis"]
        palette = registry.get(candidate["name"])
        with column:
            with st.container(border=True):
                st.markdown(f"### Candidate {candidate['version']}")
                st.markdown(f"**{candidate['display_name']}**")
                st.caption(
                    f"Palette ID: {candidate['name']} · "
                    f"{candidate['palette_type']}"
                )
                st.image(candidate["output_path"], width="stretch")
                if palette.get("source", {}).get("type") == "cpt_city":
                    source = palette["source"]
                    evidence = ("Source name explicitly refers to temperature" if palette.get("temperature_evidence") == "name_explicit"
                                else "General continuous-palette comparison")
                    st.caption(f"Source: {source.get('archive_member', '')} · {evidence} · "
                               f"{'original discrete steps' if palette.get('cpt_city_discrete') else 'continuous ramp'}")
                    st.caption("Passed automated palette checks; scientific suitability still merits expert review.")
                st.markdown("**Why this palette?**")
                st.write(narrative.get(candidate["name"], analysis["why_suitable"]))
                st.markdown("**Strengths**")
                for item in analysis["strengths"]:
                    st.markdown(f"- {item}")
                st.markdown("**Limitations**")
                for item in analysis["limitations"]:
                    st.markdown(f"- {item}")
                st.markdown(f"**Best for:** {analysis['best_use_case']}")
                st.caption(f"Saved to {candidate['output_path']}")

    st.markdown("#### Expert feedback: which figure is clearest?")
    st.caption("Your choice, rating, and reasoning are saved with this run for future evaluation; they do not alter the current scientific analysis.")
    form_key = f"feedback_{Path(result['candidates'][0]['output_path']).parent.name}"
    with st.form(form_key):
        choice = st.selectbox("Best candidate for this dataset", [f"Candidate {c['version']}" for c in result["candidates"]])
        rating = st.slider("Clarity rating", 1, 5, 4)
        reason = st.text_area("Why? For example, clearer warm anomalies or more readable gradients")
        submitted = st.form_submit_button("Save feedback")
    if submitted:
        entry = record_palette_feedback(result, choice, rating, reason)
        st.session_state.palette_feedback.append(entry)
        st.success(f"Saved feedback for {choice}.")


def _render_revision_workspace() -> None:
    manifest = st.session_state.candidate_manifest
    if not manifest:
        return
    st.header("13. Refine a Selected Figure")
    options = {item["candidate_id"]: item for item in manifest["candidates"]}
    chosen = st.radio(
        "Choose one palette to refine",
        options=list(options),
        format_func=lambda key: f"{key} · {options[key]['palette_name']}",
        horizontal=True,
        index=None,
    )
    if chosen and chosen != st.session_state.selected_candidate_id:
        select_candidate(st.session_state, chosen)
        st.session_state.messages = []
        st.session_state.messages.append({"role": "assistant", "content":
            f"Selected {chosen}. Ask for a shorter title, lighter coastlines, finer borders, smaller type, a narrower colorbar, higher DPI, or different spacing."})
    if not st.session_state.selected_candidate_id:
        return
    context = st.session_state.analysis_context
    finite = np.asarray(context["field"].values, dtype=float)
    finite = finite[np.isfinite(finite)]
    data_min, data_max = float(finite.min()), float(finite.max())
    shared = st.session_state.shared_range
    current_bounds = (float(shared["display_min"]), float(shared["display_max"]))
    displayed_path = st.session_state.current_figure_path
    if data_min < data_max:
        st.markdown("#### Adjust the color range")
        st.caption("Drag either end to change how values map to color. Preview updates only the selected figure; Apply regenerates all three with one shared range.")
        slider_key = f"manual_range_{Path(manifest['manifest_path']).parent.name}"
        step = max((data_max - data_min) / 200, 0.001)
        bounds = st.slider(
            "Display minimum — maximum", min_value=data_min, max_value=data_max,
            value=(max(data_min, current_bounds[0]), min(data_max, current_bounds[1])),
            step=step, format="%.2f", key=slider_key,
        )
        changed = (abs(bounds[0] - current_bounds[0]) > step / 3
                   or abs(bounds[1] - current_bounds[1]) > step / 3)
        mapping = None
        if changed:
            try:
                mapping = manual_color_mapping(shared, bounds, context["field"])
                preview_key = (st.session_state.selected_candidate_id, tuple(bounds),
                               len(st.session_state.revision_history))
                cached = st.session_state.get("manual_range_preview")
                if not cached or cached["key"] != preview_key:
                    with st.spinner("Updating the selected figure preview…"):
                        path = preview_selected_range(st.session_state, mapping)
                    st.session_state.manual_range_preview = {"key": preview_key, "path": path}
                displayed_path = st.session_state.manual_range_preview["path"]
                st.info(f"Preview range: {bounds[0]:.2f}–{bounds[1]:.2f}; the current shared range remains {current_bounds[0]:.2f}–{current_bounds[1]:.2f}.")
            except Exception as exc:
                st.error(f"Range preview failed: {exc}")
        left_action, right_action = st.columns(2)
        if left_action.button("Apply range to all three figures", disabled=not changed or mapping is None):
            try:
                with st.spinner("Regenerating all three figures with one shared range…"):
                    updated = commit_manual_range(st.session_state, st.session_state.latest_result, mapping)
                st.session_state.latest_result = updated
                st.session_state.manual_range_preview = None
                select_candidate(st.session_state, st.session_state.selected_candidate_id)
                st.session_state.messages.append({"role": "assistant", "content":
                    f"Applied range {bounds[0]:.2f}–{bounds[1]:.2f} and regenerated all three figures with the same mapping."})
                st.rerun()
            except Exception as exc:
                st.error(f"Could not apply range: {exc}")
        if right_action.button("Restore original range"):
            original = st.session_state.get("original_result")
            if original:
                selected_id = st.session_state.selected_candidate_id
                st.session_state.latest_result = original
                st.session_state.candidate_manifest = original["candidate_manifest"]
                st.session_state.shared_range = original["candidate_manifest"]["shared_range"]
                st.session_state.analysis_context["output_dir"] = st.session_state.analysis_context["original_output_dir"]
                st.session_state.analysis_context["title"] = st.session_state.analysis_context["original_title"]
                st.session_state.analysis_context["base_rendering_config"] = st.session_state.analysis_context["original_base_rendering_config"]
                st.session_state.manual_range_preview = None
                select_candidate(st.session_state, selected_id)
                st.rerun()
    original_result = st.session_state.get("original_result") or st.session_state.latest_result
    original_shared = original_result["candidate_manifest"]["shared_range"]
    original_bounds = (float(original_shared["display_min"]),
                       float(original_shared["display_max"]))
    comparison_active = (displayed_path != st.session_state.current_figure_path
                         or original_bounds != current_bounds)
    if comparison_active:
        st.markdown("#### Before and after: color range")
        reference_key = (
            st.session_state.selected_palette_id,
            json.dumps(st.session_state.rendering_config, sort_keys=True),
            st.session_state.revision_history[-1]["title"]
            if st.session_state.revision_history else context["title"],
        )
        cached_reference = st.session_state.get("range_comparison_reference")
        if not cached_reference or cached_reference["key"] != reference_key or not Path(cached_reference["path"]).is_file():
            original_mapping = {
                "breakpoints": original_shared["breakpoints"],
                "color_positions": original_shared["color_positions"],
            }
            with st.spinner("Preparing the original-range comparison with the same palette and layout…"):
                reference_path = preview_selected_range(st.session_state, original_mapping)
            st.session_state.range_comparison_reference = {
                "key": reference_key, "path": reference_path,
            }
        else:
            reference_path = cached_reference["path"]
        shown_bounds = bounds if displayed_path != st.session_state.current_figure_path else current_bounds
        original_counts = summarize_color_range(context["field"], original_bounds)
        shown_counts = summarize_color_range(context["field"], shown_bounds)
        before_column, after_column = st.columns(2)
        with before_column:
            st.markdown("**Original range**")
            st.image(reference_path, width="stretch")
            st.caption(f"Range: {original_bounds[0]:.2f}–{original_bounds[1]:.2f}; below minimum: {original_counts['below_min']}; above maximum: {original_counts['above_max']} cells.")
        with after_column:
            st.markdown("**Adjusted preview**" if displayed_path != st.session_state.current_figure_path else "**Applied range**")
            st.image(displayed_path, width="stretch")
            st.caption(f"Range: {shown_bounds[0]:.2f}–{shown_bounds[1]:.2f}; below minimum: {shown_counts['below_min']}; above maximum: {shown_counts['above_max']} cells.")
        st.info(
            "Both views use the same field, depth, palette, projection, and layout. Source data and anomaly analysis are unchanged. "
            "Finite values outside the range remain in the data and display with the endpoint colors."
        )
    else:
        st.image(displayed_path, width="stretch")
    version = len(st.session_state.revision_history)
    st.caption(f"Revision version: {version} · {st.session_state.current_figure_path}")
    if version:
        latest = st.session_state.revision_history[-1]
        st.write("Changed rendering parameters:", latest["patch"])
        st.info("Unchanged: source data, depth slice, anomaly results, palette ranking, display range, breakpoints, color positions, and scientific focus.")
        if st.button("Restore previous version"):
            rollback_revision(st.session_state)
            st.rerun()
    if st.session_state.get("scientific_revision_history"):
        if st.button("Undo previous scientific revision"):
            st.session_state.latest_result = rollback_scientific_refinement(st.session_state)
            st.rerun()
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    prompt = st.chat_input("For example: make coastlines lighter and labels smaller")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            intent = classify_refinement(prompt)
            if intent in {"scientific_refinement", "mixed_refinement"}:
                scientific_kind, spec = parse_scientific_refinement(
                    prompt, st.session_state.latest_result["selection"]["variable"],
                    st.session_state.latest_result["dataset_summary"].get("variables", []))
                if scientific_kind == "data_selection_refinement":
                    old = st.session_state.latest_result
                    revised_task = dict(old["task_spec"])
                    if spec.variable:
                        revised_task["variable"] = spec.variable
                    if spec.depth_km is not None:
                        revised_task["depth_km"] = spec.depth_km
                    if spec.time is not None:
                        revised_task["time"] = spec.time
                    upload_bytes = st.session_state.get("active_upload_bytes")
                    upload = (SimpleNamespace(size=len(upload_bytes), name=st.session_state.active_upload_name,
                                              getbuffer=lambda: memoryview(upload_bytes))
                              if upload_bytes is not None else None)
                    with _data_source(upload, st.session_state.get("demo_data_path")) as (data_path, data_label):
                        updated = execute_task(revised_task, data_path, data_label, user_request=prompt)
                        selected = updated["selection"]
                        field, _ = load_analysis_field(data_path, selected["variable"],
                                                       selected["actual_depth_km"], revised_task.get("time"),
                                                       updated.get("map_coverage"))
                    st.session_state.analysis_context = {
                        "field": field, "title": f"{selected['variable'].title()} at {selected['actual_depth_km']:g} km",
                        "original_title": f"{selected['variable'].title()} at {selected['actual_depth_km']:g} km",
                        "colorbar_label": f"{selected['variable']} ({field.attrs.get('units')})" if field.attrs.get('units') else selected['variable'],
                        "output_dir": str(Path(updated["candidate_manifest"]["manifest_path"]).parent),
                        "original_output_dir": str(Path(updated["candidate_manifest"]["manifest_path"]).parent),
                        "base_rendering_config": SCIENTIFIC_PAPER_STYLE_V03.to_dict(),
                        "original_base_rendering_config": SCIENTIFIC_PAPER_STYLE_V03.to_dict(),
                    }
                    st.session_state.latest_result = st.session_state.original_result = updated
                    st.session_state.candidate_manifest = updated["candidate_manifest"]
                    st.session_state.shared_range = updated["candidate_manifest"]["shared_range"]
                    st.session_state.anomaly_result = updated["candidate_manifest"]["anomaly_result"]
                    st.session_state.scientific_revision_history = []
                    select_candidate(st.session_state, "Candidate A")
                    response = "Scientific data selection changed. Data selection, profile, anomaly analysis, palette ranking and range were recomputed."
                else:
                    updated, record = apply_scientific_refinement(
                        st.session_state, st.session_state.latest_result, prompt)
                    st.session_state.latest_result = updated
                    response = (f"Scientific refinement applied · {record['refinement_type']}."
                                f"Recomputed: {', '.join(record['recomputed_modules'])}; "
                                "Source data and anomaly results were reused. "
                                f"Range: {record['range_before']} → {record['range_after']}.")
                    if intent == "mixed_refinement":
                        current_title = st.session_state.analysis_context["title"]
                        rendering_patch = _local_actions(prompt, current_title)
                        if rendering_patch:
                            revised_config, new_title = apply_rendering_patch(
                                RenderingConfig(**st.session_state.rendering_config), rendering_patch)
                            render_selected_revision(st.session_state, revised_config,
                                                     new_title or current_title, rendering_patch)
                            response += f" Also changed rendering: {rendering_patch}."
            elif intent == "rendering_refinement":
                config = RenderingConfig(**st.session_state.rendering_config)
                context = st.session_state.analysis_context
                current_title = (st.session_state.revision_history[-1]["title"]
                                 if version else context["title"])
                patch, revised_config, title = parse_revision_request(prompt, config, current_title)
                record = render_selected_revision(st.session_state, revised_config, title, patch)
                response = f"Rendering refinement applied · version {record['version']}. Changed: {patch}. Scientific analysis parameters are unchanged."
            else:
                raise ValueError("I could not identify that revision. Specify a layout, scientific focus, palette, or color-range change.")
        except Exception as exc:
            response = str(exc)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()


def _render_comparison_and_recommendation(result: dict[str, Any]) -> None:
    recommendation_detail = build_recommendation(
        result["candidate_manifest"], st.session_state.analysis_context["field"],
        result["selection"]["variable"], result["selection"]["focus"],
    )
    st.header("8. Figure Comparison")
    st.dataframe([{
        "Candidate": c["candidate"], "Palette": c["palette_name"],
        "Science fit": round(c["science_score"], 1),
        "Visual quality": round(c["quality_score"], 1),
        "Recommended": "✓" if c["candidate"] == recommendation_detail["recommended_candidate"] else "",
    } for c in recommendation_detail["comparison_with_other_candidates"]], width="stretch", hide_index=True)
    st.caption("Scores come from scientific selection, palette quality control, and diversity adjustment.")
    palette_intent = result["candidate_manifest"].get("palette_quality_control", {}).get("palette_intent")
    if palette_intent:
        st.caption(f"Candidate order reflects the requested {palette_intent} preference; recommendation still uses the scientific and quality scores.")

    st.header("9. Recommended Visualization")
    recommendation = next(c for c in result["candidates"]
                          if c["name"] == recommendation_detail["palette_id"])
    with st.container(border=True):
        left, right = st.columns([1, 2])
        with left:
            st.markdown(
                f"### Candidate {recommendation['version']}  \n"
                f"{recommendation['display_name']}"
            )
            st.caption(f"Palette ID: {recommendation['gmt_palette']}")
            _render_metric_cards(
                [("Palette ranking score", recommendation_detail["final_score"])],
                columns=1,
            )
        with right:
            for reason in recommendation_detail["reasons"]:
                st.markdown(f"- {reason}")
            st.caption("CNS C03, when selected, is curated from the project's CNS scientific figure palette database; it is not an official Nature palette.")
        st.image(recommendation["output_path"], width="stretch")
    rr = recommendation_detail["range_reasoning"]
    st.markdown("#### Color Advice")
    st.write(f"Data range {rr['data_min']:.2f}–{rr['data_max']:.2f}; robust background range "
             f"{rr['robust_min']:.2f}–{rr['robust_max']:.2f}; current display range "
             f"{rr['display_min']:.2f}–{rr['display_max']:.2f}.")
    st.write(f"Range strategy: {recommendation_detail['range_strategy']}."
             "Breakpoints and color positions come from the Range Optimizer; coherent anomalies inform the display range.")
    for interval in recommendation_detail["color_allocation"]:
        lo, hi = interval["value_interval"]
        st.caption(f"{lo:.2f}–{hi:.2f} uses {interval['color_fraction']:.1%} of the color ramp; larger shares provide finer color distinction.")
    influence = recommendation_detail["anomaly_influence"]
    for side, label in (("high", "High-value"), ("low", "Low-value")):
        info = influence.get(side) or {}
        if info.get("used"):
            st.write(f"{label} side has {info.get('coherent_region_count', 0)} coherent anomaly regions; "
                     "the optimizer preserves their extremes so statistical tails do not hide them.")
    with st.expander("Technical Details · recommendation, range and evidence"):
        st.json(result["task_spec"])
        st.json(result["profile"])
        st.json(recommendation_detail)
        st.json(result["candidate_manifest"].get("anomaly_result", {}))
        st.json(result["candidate_manifest"].get("rendering_quality", {}))


def _render_learning_and_reproducibility(result: dict[str, Any]) -> None:
    st.header("10. How to Read This Figure")
    st.info(result["narrative"]["how_to_read"])

    st.header("11. Suggested Next Steps")
    for step in result["narrative"]["next_steps"]:
        st.markdown(f"- {step}")

    st.header("12. Reproducibility")
    with st.expander("Methods, parameters, and output paths", expanded=True):
        st.json(result["reproducibility"])
    downloads = st.columns(3)
    downloads[0].download_button(
        "Download TaskSpec",
        data=json.dumps(result["task_spec"], ensure_ascii=False, indent=2),
        file_name="tectonverse_taskspec.json",
        mime="application/json",
        width="stretch",
    )
    downloads[1].download_button(
        "Download Analysis Summary",
        data=json.dumps(result, ensure_ascii=False, indent=2),
        file_name="tectonverse_analysis.json",
        mime="application/json",
        width="stretch",
    )
    recommended_path = Path(result["figure_recommendation"]["output_path"])
    downloads[2].download_button(
        "Download Recommended Figure",
        data=recommended_path.read_bytes(),
        file_name=recommended_path.name,
        mime="image/png",
        width="stretch",
    )
    source = result["narrative"]["source"]
    if source == "deterministic_template":
        st.caption(
            "Explanation source: deterministic template fallback. Scientific analysis "
            "and figures completed even though the optional narrator was unavailable."
        )
    else:
        st.caption("Explanation source: LLM narration grounded only in deterministic results.")


def _render_decision_trace(trace: dict[str, Any]) -> None:
    st.markdown(
        f"**Field classification:** `{trace['variable']}` is `{trace['data_kind']}` data; "
        f"crosses zero: **{'Yes' if trace['crosses_zero'] else 'No'}**; "
        f"scientific focus: `{trace['focus']}`. Preferred palette type: **{trace['expected_palette_type']}** palette."
    )
    st.caption(f"Registry contains {trace['registry_total']} records; {trace['selector_pool_size']} entered the ranking pool.")
    counts = st.columns(4)
    for column, label, number in zip(counts,
                                     ("Not eligible for auto-plotting", "Incompatible data type", "Rejected by quality checks", "Omitted for similarity"),
                                     (trace["catalogued_count"], trace["incompatible_count"],
                                      trace["quality_reject_count"], trace["diversity_reject_count"])):
        column.metric(label, number)
    st.caption("The first two counts summarize registry screening; the latter two come from this run’s quality and diversity checks. They are not additive.")
    examples = []
    for item in trace["rejected_examples"]:
        reason = item.get("reason") or "; ".join(item.get("reasons", []))
        examples.append({"Palette": item.get("palette_id"), "Stage": item.get("stage"), "Reason": reason})
    if examples:
        st.markdown("**Examples screened out**")
        st.dataframe(examples, width="stretch", hide_index=True)
    for candidate in trace["candidates"]:
        st.markdown(f"**{candidate['candidate']} · {candidate['palette_name']}** "
                    f"(`{candidate['palette_id']}`, quality score {candidate['quality_score']:.1f}, "
                    f"combined ranking score {candidate['ranking_score']:.1f})")
        st.write("Selection rationale: " + candidate["reason_summary"])
        st.caption("Limitations: " + "; ".join(candidate["limitations"]))



st.set_page_config(page_title="TectonVerse AI", page_icon="🌍", layout="wide")
initialize_session_state(st.session_state)
st.markdown(
    """
    <style>
    .block-container {max-width: 1500px; padding-top: 2rem; padding-bottom: 5rem;}
    .tv-hero {padding: 2.2rem 2.4rem; border: 1px solid #d9e2e8; border-radius: 18px;
      background: linear-gradient(135deg, #f7fbfc 0%, #eef6f4 100%); margin-bottom: 1.4rem;}
    .tv-kicker {font-size: .82rem; letter-spacing: .12em; text-transform: uppercase;
      color: #31736b; font-weight: 700;}
    .tv-hero h1 {font-size: 3rem; margin: .25rem 0 .45rem; color: #14252b;}
    .tv-hero p {font-size: 1.08rem; color: #4a5e66; max-width: 850px; margin: 0;}
    .tv-badges {display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.1rem;}
    .tv-badge {border:1px solid #bfd5d0; border-radius:999px; padding:.32rem .72rem;
      color:#245f58; background:#ffffff; font-size:.84rem;}
    h2 {margin-top: 2.6rem !important; padding-bottom: .4rem; border-bottom: 1px solid #e3eaed;}
    .tv-metric-grid {display:grid; grid-template-columns:repeat(var(--tv-columns), minmax(0, 1fr));
      gap:.8rem; margin:.55rem 0 1rem;}
    .tv-metric-card {min-width:0; background:#f8fafb; border:1px solid #e1e8eb;
      padding:1rem 1.05rem; border-radius:12px;}
    .tv-metric-label {font-size:.88rem; color:#53666e; font-weight:600; margin-bottom:.45rem;}
    .tv-metric-value {font-size:1.45rem; line-height:1.22; color:#18272d; font-weight:650;
      white-space:normal; overflow-wrap:anywhere; word-break:normal;}
    [data-testid="stSidebar"] [data-testid="stExpander"] {border-color:#dfe7e9;}
    @media (max-width: 1100px) {
      .tv-metric-grid {grid-template-columns:repeat(2, minmax(0, 1fr));}
    }
    @media (max-width: 640px) {
      .tv-metric-grid {grid-template-columns:1fr;}
      .tv-hero h1 {font-size:2.25rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="tv-hero">
      <div class="tv-kicker">Scientific workflow assistant</div>
      <h1>TectonVerse AI</h1>
      <p>Explore real NOAA and EarthScope fields. Compare three scientifically screened
      palettes on the same data, then refine your selected figure for publication.</p>
      <div class="tv-badges">
        <span class="tv-badge">AI Planner</span>
        <span class="tv-badge">Deterministic Analysis</span>
        <span class="tv-badge">PyGMT Visualization</span>
        <span class="tv-badge">Traceable Recommendations</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.subheader("Create a scientific figure")
with st.container(border=True):
    st.markdown("### 1. Choose a dataset")
    source_mode = st.radio(
        "Data source", ["Curated real-data example", "Upload my NetCDF"],
        horizontal=True,
    )
    demo_family = st.radio(
        "Field family", ["Temperature", "Seismic velocity"], horizontal=True,
    ) if source_mode == "Curated real-data example" else None
    family_demos = [item for item in REAL_DEMOS if item.family == demo_family]
    selected_demo = st.selectbox(
        "Real-data example", family_demos, format_func=lambda item: item.label,
    ) if family_demos else None
    selected_demo_path = selected_demo.path if selected_demo else DEFAULT_DATA_PATH
    st.session_state.demo_data_path = selected_demo_path
    if selected_demo:
        st.markdown(f"**{selected_demo.label}** — {selected_demo.description}")
        st.caption(f"Source: [{selected_demo.source}]({selected_demo.source_url}) · Variable: {selected_demo.variable} · Depth: {selected_demo.depth_km:g} km")
    uploaded_file = st.file_uploader(
        "Upload NetCDF (.nc)", type=["nc"],
        help="Choose a NetCDF file containing geographic coordinates and a plottable variable.",
    ) if source_mode == "Upload my NetCDF" else None
    if uploaded_file is not None:
        st.success(f"{uploaded_file.name} · {uploaded_file.size / 1024:.1f} KiB")
    elif source_mode == "Upload my NetCDF":
        st.info("Select a NetCDF file to enable analysis.")

    available_variables, available_depths, available_times = [], [], []
    try:
        import xarray as xr
        with _data_source(uploaded_file, selected_demo_path) as (preview_path, _):
            if source_mode == "Upload my NetCDF" and uploaded_file is None:
                raise FileNotFoundError("Upload a NetCDF file to preview its fields.")
            with xr.open_dataset(preview_path) as preview:
                available_variables = list(preview.data_vars)
                for depth_alias in ("depth", "depth_km", "z"):
                    if depth_alias in preview.coords:
                        available_depths = [float(value) for value in preview[depth_alias].values]
                        break
                if "time" in preview.coords:
                    time_coord = preview["time"]
                    available_times = (
                        [np.datetime_as_string(value, unit="D") for value in time_coord.values]
                        if np.issubdtype(time_coord.dtype, np.datetime64)
                        else [str(value) for value in time_coord.values]
                    )
    except Exception as exc:
        if source_mode == "Curated real-data example" or uploaded_file is not None:
            st.warning(f"Could not preview selection options: {exc}")
    st.markdown("**Map settings**")
    st.caption("Variable, depth, focus, time, and extent apply to every candidate. The three maps differ in palette only; contours and geographic boundaries use the same rendering style.")
    selection_columns = st.columns(3)
    variable_options = ["Use request"] + available_variables
    depth_options = ["From request"] + available_depths
    if selected_demo and selected_demo.variable == "temperature":
        focus_options = ["From request", "high_temperature_anomaly", "low_temperature_anomaly", "none"]
    elif selected_demo and selected_demo.variable == "temperature_anomaly":
        focus_options = ["From request", "both_anomalies", "high_temperature_anomaly", "low_temperature_anomaly", "none"]
    elif selected_demo and selected_demo.variable == "velocity":
        focus_options = ["From request", "high_values", "low_values", "none"]
    elif selected_demo and selected_demo.variable == "velocity_anomaly":
        focus_options = ["From request", "both_anomalies", "high_values", "low_values", "none"]
    else:
        focus_options = ["From request", "high_temperature_anomaly", "low_temperature_anomaly", "high_values", "low_values", "both_anomalies", "none"]
    focus_labels = {
        "From request": "Use request", "high_temperature_anomaly": "Emphasize warm anomaly",
        "low_temperature_anomaly": "Emphasize cool anomaly", "high_values": "Emphasize high values",
        "low_values": "Emphasize low values", "both_anomalies": "Show positive and negative departures",
        "none": "Balanced overview",
    }
    chosen_variable = selection_columns[0].selectbox(
        "Variable to map", variable_options,
        index=variable_options.index(selected_demo.variable) if selected_demo and selected_demo.variable in variable_options else 0,
        help="This selection overrides a variable named in the written request.",
    )
    chosen_depth = selection_columns[1].selectbox(
        "Depth (km)", depth_options,
        index=depth_options.index(selected_demo.depth_km) if selected_demo and selected_demo.depth_km in depth_options else 0,
        help="0 km denotes the sea surface for NOAA examples.",
    )
    chosen_focus = selection_columns[2].selectbox(
        "What should the colors emphasize?", focus_options,
        index=focus_options.index(selected_demo.focus) if selected_demo else 0,
        format_func=lambda value: focus_labels[value],
        help="The palette search and display range use this scientific focus.",
    )
    chosen_time = st.selectbox(
        "Time slice", ["First available"] + available_times,
        index=1 if selected_demo and available_times else 0,
    ) if available_times else None
    extent_label = st.selectbox(
        "Map extent",
        ["Full dataset (retain all available cells)",
         "Largest complete-coverage rectangle (crop empty corners)"],
        help="Cropping changes the analyzed region, so statistics, anomalies and color range are recomputed. Missing values are never filled; the source NetCDF is unchanged.",
    )
    chosen_map_extent = (
        "complete_coverage" if extent_label.startswith("Largest") else "full"
    )

    st.markdown("### 2. State the scientific question")
    default_request = selected_demo.request if selected_demo else ""
    user_request = st.text_area(
        "Scientific request",
        value=default_request,
        height=115,
        label_visibility="collapsed",
        key=f"scientific_request_{selected_demo.id if selected_demo else 'upload'}",
    )
    if chosen_variable != "Use request":
        st.caption(
            f"Selected variable: {chosen_variable}. Controls above take precedence over the written request; check that they agree."
        )

    st.markdown("### 3. Analyze and compare three palettes")
    generate = st.button(
        "Analyze and generate three comparable figures",
        type="primary",
        width="stretch",
        disabled=source_mode == "Upload my NetCDF" and uploaded_file is None,
    )

if generate:
    request = user_request.strip()
    if not request:
        st.warning("Please describe a scientific task before running the workflow.")
    else:
        st.session_state.pop("latest_result", None)
        st.session_state.pop("latest_error", None)
        st.session_state.latest_request = request
        with st.status("TectonVerse Agent is working...", expanded=True) as status:
            try:
                status.write("Understanding scientific request...")
                task_spec = plan_request(request)
                if chosen_variable != "Use request":
                    task_spec["variable"] = chosen_variable
                if chosen_depth != "From request":
                    task_spec["depth_km"] = chosen_depth
                if chosen_focus != "From request":
                    task_spec["focus"] = chosen_focus
                if chosen_time and chosen_time != "First available":
                    task_spec["time"] = chosen_time
                task_spec["map_extent"] = chosen_map_extent
                st.session_state.latest_task_spec = task_spec
                with _data_source(uploaded_file, selected_demo_path) as (data_path, data_label):
                    result = execute_task(
                        task_spec,
                        data_path,
                        data_label,
                        user_request=request,
                        progress_callback=status.write,
                    )
                    selected = result["selection"]
                    analysis_field, _ = load_analysis_field(
                        data_path, selected["variable"], selected["actual_depth_km"],
                        task_spec.get("time"), result.get("map_coverage"),
                    )
                    unit = analysis_field.attrs.get("units")
                    st.session_state.analysis_context = {
                        "field": analysis_field,
                        "title": f"{selected['variable'].replace('_', ' ').title()} at {selected['actual_depth_km']:g} km",
                        "original_title": f"{selected['variable'].replace('_', ' ').title()} at {selected['actual_depth_km']:g} km",
                        "colorbar_label": f"{selected['variable']} ({unit})" if unit else selected["variable"],
                        "output_dir": str(Path(result["candidate_manifest"]["manifest_path"]).parent),
                        "original_output_dir": str(Path(result["candidate_manifest"]["manifest_path"]).parent),
                        "base_rendering_config": SCIENTIFIC_PAPER_STYLE_V03.to_dict(),
                        "original_base_rendering_config": SCIENTIFIC_PAPER_STYLE_V03.to_dict(),
                    }
                    st.session_state.active_upload_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
                    st.session_state.active_upload_name = uploaded_file.name if uploaded_file is not None else None
            except Exception as exc:
                st.session_state.latest_error = str(exc)
                status.update(label="Workflow needs attention", state="error")
            else:
                st.session_state.latest_result = result
                st.session_state.original_result = result
                st.session_state.manual_range_preview = None
                st.session_state.range_comparison_reference = None
                st.session_state.candidate_manifest = result["candidate_manifest"]
                st.session_state.anomaly_result = result["candidate_manifest"]["anomaly_result"]
                st.session_state.shared_range = result["candidate_manifest"]["shared_range"]
                st.session_state.selected_candidate_id = None
                st.session_state.selected_palette_id = None
                st.session_state.current_figure_path = None
                st.session_state.rendering_config = None
                st.session_state.revision_history = []
                st.session_state.scientific_revision_history = []
                st.session_state.messages = []
                _append_history(result)
                status.update(label="Analysis and visualization complete", state="complete")

_render_sidebar()

if "latest_error" in st.session_state:
    st.error(f"Could not complete the workflow: {st.session_state.latest_error}")
    if "latest_task_spec" in st.session_state:
        with st.expander("Available TaskSpec for troubleshooting"):
            st.json(st.session_state.latest_task_spec)
    st.info(
        "Check the requested variable and depth, NetCDF coordinates, OPENAI_API_KEY, "
        "and the GMT/PyGMT installation."
    )

if "latest_result" in st.session_state:
    current = st.session_state.latest_result
    st.divider()
    _render_task_understanding(current)
    _render_dataset_overview(current)
    _render_data_quality(current)
    _render_profile(current)
    _render_anomaly_analysis(current)
    _render_strategy(current)
    _render_candidates(current)
    _render_comparison_and_recommendation(current)
    _render_learning_and_reproducibility(current)
    _render_revision_workspace()

