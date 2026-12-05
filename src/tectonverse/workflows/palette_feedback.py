"""Store voluntary palette comparisons beside the reproducible figure run."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path


def record_palette_feedback(result, candidate_id: str, rating: int, reason: str) -> dict:
    candidates = result["candidate_manifest"]["candidates"]
    candidate = next((item for item in candidates if item["candidate_id"] == candidate_id), None)
    if candidate is None:
        raise ValueError("Choose one of the displayed candidates.")
    if not isinstance(rating, int) or not 1 <= rating <= 5:
        raise ValueError("Rating must be between 1 and 5.")
    output_dir = Path(candidate["figure_path"]).resolve().parent
    feedback_path = output_dir / "palette_feedback.json"
    entries = json.loads(feedback_path.read_text(encoding="utf-8")) if feedback_path.exists() else []
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "variable": result["selection"]["variable"],
        "depth_km": result["selection"].get("actual_depth_km"),
        "focus": result["selection"]["focus"],
        "candidate_id": candidate_id,
        "palette_id": candidate["palette_id"],
        "rating": rating,
        "reason": reason.strip()[:1000],
        "alternatives": [item["palette_id"] for item in candidates],
    }
    entries.append(entry)
    feedback_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry
