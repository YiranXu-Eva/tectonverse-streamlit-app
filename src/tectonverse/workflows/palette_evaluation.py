"""Summarize local human feedback without treating votes as model training."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path


def collect_palette_feedback(output_root: str | Path) -> list[dict]:
    entries = []
    for path in sorted(Path(output_root).glob("*/palette_feedback.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, list):
            entries.extend(item for item in payload if isinstance(item, dict))
    return entries


def summarize_palette_feedback(entries: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for entry in entries:
        if isinstance(entry.get("rating"), int) and 1 <= entry["rating"] <= 5:
            groups[(entry.get("variable", "unknown"), entry.get("palette_id", "unknown"))].append(entry)
    result = []
    for (variable, palette_id), items in groups.items():
        result.append({"Variable": variable, "Palette": palette_id,
                       "Selections": len(items),
                       "Average clarity": round(sum(item["rating"] for item in items) / len(items), 2),
                       "Reasons": "；".join(item.get("reason", "") for item in items if item.get("reason"))[:350]})
    return sorted(result, key=lambda row: (row["Variable"], -row["Selections"], -row["Average clarity"]))


def record_benchmark_feedback(
    benchmark: dict,
    scenario_id: str,
    original_rating: int,
    extended_rating: int,
    preference: str,
    reason: str,
    output_root: str | Path,
) -> dict:
    """Record a human comparison of the top figure from each fixed pool."""
    scenario = next((item for item in benchmark["scenarios"] if item["id"] == scenario_id), None)
    if scenario is None:
        raise ValueError("Unknown benchmark scenario.")
    if any(type(value) is not int or not 1 <= value <= 5 for value in (original_rating, extended_rating)):
        raise ValueError("Both clarity ratings must be integers from 1 to 5.")
    if preference not in {"original", "extended", "tie"}:
        raise ValueError("Preference must be original, extended, or tie.")
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_id": scenario_id,
        "variable": scenario["variable"],
        "original_palette_id": scenario["baseline"]["candidate_ids"][0],
        "extended_palette_id": scenario["extended"]["candidate_ids"][0],
        "original_rating": original_rating,
        "extended_rating": extended_rating,
        "preference": preference,
        "reason": reason.strip()[:1000],
    }
    path = Path(output_root) / "human_feedback.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    entries.append(entry)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def summarize_benchmark_feedback(output_root: str | Path) -> list[dict]:
    path = Path(output_root) / "human_feedback.json"
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    groups = defaultdict(list)
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and entry.get("scenario_id"):
            groups[entry["scenario_id"]].append(entry)
    return [
        {
            "Scenario": scenario_id,
            "Reviews": len(items),
            "Original mean": round(sum(item["original_rating"] for item in items) / len(items), 2),
            "Extended mean": round(sum(item["extended_rating"] for item in items) / len(items), 2),
            "Prefer original": sum(item["preference"] == "original" for item in items),
            "Prefer extended": sum(item["preference"] == "extended" for item in items),
            "Tie": sum(item["preference"] == "tie" for item in items),
        }
        for scenario_id, items in sorted(groups.items())
    ]
