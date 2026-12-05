"""Deterministic scientific palette selection for Palette Registry v0.1."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping

from .palette_registry import DEFAULT_DATA_DIR, PaletteRegistry
from .schema_validator import (
    RegistryValidationError,
    validate_evidence,
    validate_selection_rules,
)

# Category preference within the scientifically compatible pool. These are
# ranking priors, not probabilities or substitutes for the quality gate.
CPT_PRIMARY_PRIOR = 0.8
CPT_EXPLORATION_PRIOR = 0.2
CPT_PRIOR_SCALE = 45.0


def _get_value(profile: Any, key: str, default: Any = None) -> Any:
    if isinstance(profile, Mapping):
        return profile.get(key, default)
    return getattr(profile, key, default)


def _variable_tags(variable_name: str, variable_type: str) -> list[str]:
    text = f"{variable_name} {variable_type}".lower()
    mapping = {
        "temperature": "temperature",
        "temp": "temperature",
        "温度": "temperature",
        "anomaly": "anomaly",
        "异常": "anomaly",
        "residual": "residual",
        "残差": "residual",
        "velocity": "velocity",
        "速度": "velocity",
        "density": "density",
        "密度": "density",
        "topography": "topography",
        "elevation": "topography",
        "地形": "topography",
        "depth": "depth",
        "深度": "depth",
        "age": "age",
        "年龄": "age",
        "time": "time",
        "时间": "time",
        "concentration": "concentration",
        "浓度": "concentration",
        "uncertainty": "uncertainty",
        "不确定": "uncertainty",
        "geology": "geology",
        "地质": "geology",
    }
    tags: list[str] = []
    for token, tag in mapping.items():
        if token in text and tag not in tags:
            tags.append(tag)
    return tags or ["general"]


def _normalize_focus(focus: Any) -> str:
    text = str(focus or "neutral").lower()
    if "both" in text or "双" in text:
        return "both"
    if "high" in text or "高" in text:
        return "high"
    if "low" in text or "低" in text:
        return "low"
    return "neutral"


def _anomaly_flag(summary: Mapping[str, Any] | None, side: str) -> tuple[bool, bool]:
    if not summary:
        return False, False
    present_keys = (
        f"has_{side}_anomaly",
        f"{side}_anomaly",
        f"{side}_present",
    )
    coherent_keys = (
        f"{side}_spatially_coherent",
        f"{side}_coherent",
        f"has_coherent_{side}_anomaly",
    )
    present = any(bool(summary.get(key)) for key in present_keys)
    coherent = any(bool(summary.get(key)) for key in coherent_keys)
    return present, coherent


class PaletteSelector:
    """Rank palettes with explicit, reproducible scientific rules."""

    def __init__(
        self,
        registry: PaletteRegistry | None = None,
        *,
        selection_rules_path: str | Path | None = None,
        evidence_path: str | Path | None = None,
    ):
        self.registry = registry or PaletteRegistry()
        rules_path = Path(selection_rules_path or DEFAULT_DATA_DIR / "selection_rules.json")
        evidence_path = Path(evidence_path or DEFAULT_DATA_DIR / "palette_evidence.json")

        rules_payload = json.loads(rules_path.read_text(encoding="utf-8"))
        evidence_payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.rules = rules_payload.get("selection_rules", rules_payload)
        self.evidence = evidence_payload.get("palette_evidence", evidence_payload)

        rule_report = validate_selection_rules(self.rules)
        evidence_report = validate_evidence(self.evidence)
        rule_report.extend(evidence_report)
        if rule_report.has_errors:
            raise RegistryValidationError(rule_report)

        self._evidence_by_palette: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for evidence in self.evidence:
            for palette_id in evidence.get("palette_ids", []):
                self._evidence_by_palette[palette_id].append(evidence)

    def select(
        self,
        profile: Any,
        focus: Any,
        anomaly_summary: Mapping[str, Any] | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Return top palettes and transparent selection reasons.

        ``profile`` may be a mapping or an object with matching attributes.
        No LLM or source Excel access occurs in this method.
        """

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        continuous = bool(_get_value(profile, "continuous", False))
        categorical = bool(_get_value(profile, "categorical", False))
        explicit_kind = _get_value(profile, "data_kind")
        if explicit_kind in {"continuous", "categorical"}:
            data_kind = explicit_kind
        elif categorical:
            data_kind = "categorical"
        elif continuous:
            data_kind = "continuous"
        else:
            variable_type = str(_get_value(profile, "variable_type", "")).lower()
            data_kind = "categorical" if "categor" in variable_type else "continuous"

        crosses_zero = bool(_get_value(profile, "crosses_zero", False))
        minimum = _get_value(profile, "min")
        maximum = _get_value(profile, "max")
        if isinstance(minimum, (int, float)) and isinstance(maximum, (int, float)):
            crosses_zero = crosses_zero or minimum < 0 < maximum

        variable_name = str(_get_value(profile, "variable_name", ""))
        variable_type = str(_get_value(profile, "variable_type", ""))
        variable_tags = _variable_tags(variable_name, variable_type)
        normalized_focus = _normalize_focus(focus)

        expected_type = (
            "categorical"
            if data_kind == "categorical"
            else "diverging"
            if crosses_zero
            else "sequential"
        )

        rule_boosts, rule_reasons = self._matching_rule_boosts(
            data_kind=data_kind,
            crosses_zero=crosses_zero,
            variable_tags=variable_tags,
            focus=normalized_focus,
        )
        high_present, high_coherent = _anomaly_flag(anomaly_summary, "high")
        low_present, low_coherent = _anomaly_flag(anomaly_summary, "low")

        ranked: list[tuple[float, str, dict[str, Any]]] = []
        for palette in self.registry.list_all():
            # Catalogued CPTs are retained for study but cannot enter automatic
            # rendering until their discrete/format behaviour is supported.
            if palette.get("status") == "catalogued":
                continue
            score = 0.0
            reasons: list[str] = []
            palette_id = palette["palette_id"]
            palette_type = palette.get("palette_type")
            if (data_kind == "continuous" and palette_type == "categorical") or (
                data_kind == "categorical" and palette_type != "categorical"
            ) or (crosses_zero and data_kind == "continuous" and palette_type != "diverging"):
                continue
            if palette.get("source", {}).get("type") == "cpt_city":
                if palette_type != expected_type:
                    continue
                if "temperature" in variable_tags and palette.get("temperature_evidence") == "name_explicit":
                    score += CPT_PRIOR_SCALE * CPT_PRIMARY_PRIOR
                    reasons.append("temperature relevance supported by the source CPT name")
                elif "temperature" in variable_tags and not crosses_zero:
                    score += CPT_PRIOR_SCALE * CPT_EXPLORATION_PRIOR
                    reasons.append("compatible general sequential CPT remains in the comparison pool")

            if palette_type == expected_type:
                score += 45.0
                reasons.append(f"palette_type={palette_type} matches the data structure")
            elif expected_type == "sequential" and palette_type == "neutral":
                score += 8.0
                reasons.append("neutral palette is a conservative continuous-data fallback")
            else:
                score -= 35.0

            if data_kind in palette.get("suitable_data", []):
                score += 20.0
                reasons.append(f"supports {data_kind} data")

            tag_matches = sorted(
                set(variable_tags) & set(palette.get("variable_tags", []))
            )
            if tag_matches:
                score += 35.0 + 3.0 * (len(tag_matches) - 1)
                reasons.append(f"matches variable tag(s): {', '.join(tag_matches)}")
            elif "general" in palette.get("variable_tags", []):
                score += 3.0

            if normalized_focus in palette.get("recommended_focus", []):
                score += 12.0
                reasons.append(f"supports {normalized_focus}-focus rendering")

            if crosses_zero:
                if palette_type == "diverging" and palette.get("center_policy") == "fixed":
                    score += 18.0
                    reasons.append("preserves the scientific zero/reference center")
            elif palette_type == "diverging":
                score -= 12.0

            if normalized_focus == "high" and high_present:
                score += 3.0
                if high_coherent:
                    score += 4.0
                    reasons.append("high anomaly is spatially coherent")
            if normalized_focus == "low" and low_present:
                score += 3.0
                if low_coherent:
                    score += 4.0
                    reasons.append("low anomaly is spatially coherent")
            if normalized_focus == "both" and high_present and low_present:
                score += 5.0

            if palette_id in rule_boosts:
                score += rule_boosts[palette_id]
                reasons.extend(rule_reasons[palette_id])

            if palette.get("status") == "active":
                score += 4.0

            quality = palette.get("quality_scores", {})
            overall = quality.get("overall")
            if isinstance(overall, (int, float)):
                score += float(overall)
            colorblind = quality.get("colorblind")
            if isinstance(colorblind, (int, float)) and colorblind < 3:
                score -= 12.0
                reasons.append("penalized because source colorblind score is below 3")

            candidate = {
                "palette_id": palette_id,
                "score": round(score, 3),
                "selection_reason": "；".join(dict.fromkeys(reasons)),
                "evidence": self._compact_evidence(palette_id),
                "colors": palette["colors"],
            }
            ranked.append((score, palette_id, candidate))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked[:top_k]]

    def _matching_rule_boosts(
        self,
        *,
        data_kind: str,
        crosses_zero: bool,
        variable_tags: list[str],
        focus: str,
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        boosts: dict[str, float] = defaultdict(float)
        reasons: dict[str, list[str]] = defaultdict(list)
        for rule in self.rules:
            if rule.get("data_kind") != data_kind:
                continue
            rule_crosses = rule.get("crosses_zero")
            if rule_crosses is True and not crosses_zero:
                continue
            rule_tags = set(rule.get("variable_tags", []))
            matches = rule_tags & set(variable_tags)
            if not matches and "general" not in variable_tags:
                continue
            if focus not in rule.get("recommended_focus", ["neutral"]):
                continue
            boost = min(float(rule.get("priority", 0)) / 5.0, 20.0)
            if matches:
                boost += 10.0
            for palette_id in rule.get("candidate_palette_ids", []):
                boosts[palette_id] += boost
                reasons[palette_id].append(
                    f"recommended by rule {rule.get('rule_id')} for "
                    f"{rule.get('data_property')}"
                )
        return dict(boosts), dict(reasons)

    def _compact_evidence(self, palette_id: str) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for item in self._evidence_by_palette.get(palette_id, [])[:3]:
            compact.append(
                {
                    key: item.get(key)
                    for key in (
                        "evidence_id",
                        "source",
                        "source_sheet",
                        "source_row",
                        "figure_id",
                        "doi",
                        "selection_reason",
                    )
                    if item.get(key) is not None
                }
            )
        return compact

