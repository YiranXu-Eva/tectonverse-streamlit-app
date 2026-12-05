"""Session-local state and reversible rendering revisions."""

from copy import deepcopy


DEFAULTS = {
    "messages": [], "analysis_context": None, "anomaly_result": None,
    "shared_range": None, "candidate_manifest": None,
    "selected_candidate_id": None, "selected_palette_id": None,
    "rendering_config": None, "revision_history": [],
    "current_figure_path": None,
    "scientific_revision_history": [],
    "palette_feedback": [],
}


def initialize_session_state(state):
    for key, value in DEFAULTS.items():
        if key not in state:
            state[key] = deepcopy(value)


def select_candidate(state, candidate_id):
    manifest = state.get("candidate_manifest") or {}
    candidate = next((item for item in manifest.get("candidates", [])
                      if item["candidate_id"] == candidate_id), None)
    if candidate is None:
        raise ValueError(f"Unknown candidate: {candidate_id}")
    state["selected_candidate_id"] = candidate_id
    state["selected_palette_id"] = candidate["palette_id"]
    state["current_figure_path"] = candidate["figure_path"]
    state["revision_history"] = []
    state["rendering_config"] = deepcopy(state["analysis_context"]["base_rendering_config"])
    return candidate


def rollback_revision(state):
    if not state["revision_history"]:
        raise ValueError("No earlier rendering version is available.")
    state["revision_history"].pop()
    if state["revision_history"]:
        previous = state["revision_history"][-1]
        state["rendering_config"] = deepcopy(previous["config"])
        state["current_figure_path"] = previous["figure_path"]
    else:
        candidate = next(item for item in state["candidate_manifest"]["candidates"]
                         if item["candidate_id"] == state["selected_candidate_id"])
        state["rendering_config"] = deepcopy(state["analysis_context"]["base_rendering_config"])
        state["current_figure_path"] = candidate["figure_path"]
