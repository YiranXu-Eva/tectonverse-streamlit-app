"""Validation utilities for Palette Registry v0.1.

The validator never repairs data.  It reports errors and warnings with source
locations so the importer or a human curator can decide what to do.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Iterable, Mapping, Sequence


ALLOWED_PALETTE_TYPES = {
    "categorical",
    "sequential",
    "diverging",
    "cyclic",
    "neutral",
    "composite",
}

ALLOWED_FOCUS = {"neutral", "high", "low", "both"}
ALLOWED_CENTER_POLICIES = {"none", "fixed", "metadata", "conditional"}

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
PRIORITY_RE = re.compile(r"^P\d+$")
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    location: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    def add(
        self,
        severity: str,
        code: str,
        message: str,
        *,
        location: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.issues.append(
            ValidationIssue(
                severity=severity,
                code=code,
                message=message,
                location=location,
                context=dict(context or {}),
            )
        )

    def extend(self, other: "ValidationReport") -> None:
        self.issues.extend(other.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def format_text(self) -> str:
        if not self.issues:
            return "Validation passed with no issues."
        lines = []
        for issue in self.issues:
            location = f" [{issue.location}]" if issue.location else ""
            lines.append(
                f"{issue.severity.upper()} {issue.code}{location}: {issue.message}"
            )
        lines.append(
            f"Summary: {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s)."
        )
        return "\n".join(lines)


class RegistryValidationError(ValueError):
    """Raised when registry data contains blocking validation errors."""

    def __init__(self, report: ValidationReport):
        self.report = report
        super().__init__(report.format_text())


def _is_valid_color(value: Any) -> bool:
    if isinstance(value, str):
        return bool(HEX_RE.fullmatch(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return (
            len(value) == 3
            and all(isinstance(channel, int) for channel in value)
            and all(0 <= channel <= 255 for channel in value)
        )
    return False


def _require_fields(
    record: Mapping[str, Any],
    required: Iterable[str],
    report: ValidationReport,
    location: str,
) -> None:
    for field_name in required:
        value = record.get(field_name)
        if value is None or value == "" or value == []:
            report.add(
                "error",
                "missing_required_field",
                f"Missing required field '{field_name}'.",
                location=location,
            )


def validate_palettes(palettes: Any) -> ValidationReport:
    report = ValidationReport()
    if not isinstance(palettes, list):
        report.add(
            "error",
            "invalid_container",
            "Palettes must be a list.",
            location="palettes",
        )
        return report

    required = {
        "palette_id",
        "palette_name",
        "source",
        "palette_type",
        "colors",
        "suitable_data",
        "recommended_focus",
        "scientific_reference",
        "notes",
    }
    seen_ids: dict[str, int] = {}
    fingerprints: dict[tuple[str, tuple[str, ...]], str] = {}

    for index, palette in enumerate(palettes):
        location = f"palettes[{index}]"
        if not isinstance(palette, Mapping):
            report.add(
                "error",
                "invalid_record_type",
                "Palette record must be an object.",
                location=location,
            )
            continue

        _require_fields(palette, required, report, location)
        palette_id = palette.get("palette_id")
        if not isinstance(palette_id, str):
            report.add(
                "error",
                "invalid_palette_id",
                "palette_id must be a string.",
                location=location,
            )
        elif palette_id in seen_ids:
            report.add(
                "error",
                "duplicate_palette_id",
                f"palette_id '{palette_id}' is duplicated.",
                location=location,
                context={"first_index": seen_ids[palette_id]},
            )
        else:
            seen_ids[palette_id] = index

        palette_type = palette.get("palette_type")
        if palette_type not in ALLOWED_PALETTE_TYPES:
            report.add(
                "error",
                "invalid_palette_type",
                f"Unsupported palette_type '{palette_type}'.",
                location=location,
                context={"allowed": sorted(ALLOWED_PALETTE_TYPES)},
            )

        colors = palette.get("colors")
        if not isinstance(colors, list) or not colors:
            report.add(
                "error",
                "empty_colors",
                "colors must be a non-empty list.",
                location=location,
            )
        else:
            for color_index, color in enumerate(colors):
                if not _is_valid_color(color):
                    report.add(
                        "error",
                        "invalid_color",
                        f"Invalid HEX/RGB color value: {color!r}.",
                        location=f"{location}.colors[{color_index}]",
                    )

        for list_field in (
            "suitable_data",
            "recommended_focus",
            "variable_tags",
            "non_color_redundancy",
        ):
            value = palette.get(list_field, [])
            if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value
            ):
                report.add(
                    "error",
                    "invalid_field_type",
                    f"{list_field} must be a list of strings.",
                    location=location,
                )

        focuses = palette.get("recommended_focus", [])
        if isinstance(focuses, list):
            unknown_focus = set(focuses) - ALLOWED_FOCUS
            if unknown_focus:
                report.add(
                    "error",
                    "invalid_focus",
                    f"Unknown focus values: {sorted(unknown_focus)}.",
                    location=location,
                )

        center_policy = palette.get("center_policy", "none")
        if center_policy not in ALLOWED_CENTER_POLICIES:
            report.add(
                "error",
                "invalid_center_policy",
                f"Unknown center_policy '{center_policy}'.",
                location=location,
            )
        if center_policy == "fixed" and not isinstance(
            palette.get("center_value"), (int, float)
        ):
            report.add(
                "error",
                "missing_center_value",
                "Fixed center_policy requires numeric center_value.",
                location=location,
            )

        if (
            isinstance(colors, list)
            and colors
            and isinstance(palette_type, str)
            and all(isinstance(color, str) for color in colors)
        ):
            fingerprint = (palette_type, tuple(color.upper() for color in colors))
            previous = fingerprints.get(fingerprint)
            if previous and previous != palette_id:
                report.add(
                    "warning",
                    "duplicate_palette_colors",
                    f"Palette duplicates the color sequence of '{previous}'.",
                    location=location,
                )
            elif isinstance(palette_id, str):
                fingerprints[fingerprint] = palette_id

    return report


def validate_selection_rules(rules: Any) -> ValidationReport:
    report = ValidationReport()
    if not isinstance(rules, list):
        report.add(
            "error",
            "invalid_container",
            "Selection rules must be a list.",
            location="selection_rules",
        )
        return report

    required = {
        "rule_id",
        "data_kind",
        "required_palette_type",
        "candidate_palette_ids",
        "priority",
        "source",
    }
    seen: set[str] = set()
    for index, rule in enumerate(rules):
        location = f"selection_rules[{index}]"
        if not isinstance(rule, Mapping):
            report.add(
                "error",
                "invalid_record_type",
                "Selection rule must be an object.",
                location=location,
            )
            continue
        _require_fields(rule, required, report, location)
        rule_id = rule.get("rule_id")
        if not isinstance(rule_id, str):
            report.add(
                "error",
                "invalid_rule_id",
                "rule_id must be a string.",
                location=location,
            )
        elif rule_id in seen:
            report.add(
                "error",
                "duplicate_rule_id",
                f"rule_id '{rule_id}' is duplicated.",
                location=location,
            )
        else:
            seen.add(rule_id)

        required_type = rule.get("required_palette_type")
        if required_type not in ALLOWED_PALETTE_TYPES:
            report.add(
                "error",
                "invalid_palette_type",
                f"Unsupported required_palette_type '{required_type}'.",
                location=location,
            )
        candidates = rule.get("candidate_palette_ids")
        if not isinstance(candidates, list) or not all(
            isinstance(item, str) for item in candidates
        ):
            report.add(
                "error",
                "invalid_field_type",
                "candidate_palette_ids must be a list of strings.",
                location=location,
            )
        if not isinstance(rule.get("priority"), int):
            report.add(
                "error",
                "invalid_field_type",
                "priority must be an integer.",
                location=location,
            )

    return report


def validate_evidence(evidence: Any) -> ValidationReport:
    report = ValidationReport()
    if not isinstance(evidence, list):
        report.add(
            "error",
            "invalid_container",
            "Palette evidence must be a list.",
            location="palette_evidence",
        )
        return report

    required = {
        "evidence_id",
        "palette_ids",
        "source",
        "source_sheet",
        "source_row",
        "selection_reason",
    }
    seen: set[str] = set()
    for index, item in enumerate(evidence):
        location = f"palette_evidence[{index}]"
        if not isinstance(item, Mapping):
            report.add(
                "error",
                "invalid_record_type",
                "Evidence record must be an object.",
                location=location,
            )
            continue
        _require_fields(item, required, report, location)
        evidence_id = item.get("evidence_id")
        if isinstance(evidence_id, str) and evidence_id in seen:
            report.add(
                "error",
                "duplicate_evidence_id",
                f"evidence_id '{evidence_id}' is duplicated.",
                location=location,
            )
        elif isinstance(evidence_id, str):
            seen.add(evidence_id)
        palette_ids = item.get("palette_ids")
        if not isinstance(palette_ids, list) or not palette_ids:
            report.add(
                "error",
                "missing_palette_reference",
                "palette_ids must be a non-empty list.",
                location=location,
            )
        if not isinstance(item.get("source_row"), int):
            report.add(
                "error",
                "invalid_field_type",
                "source_row must be an integer.",
                location=location,
            )
    return report


def validate_excel_python_rules(rows: list[Mapping[str, Any]]) -> ValidationReport:
    """Detect source-column drift without repairing it.

    The checks intentionally use type/shape expectations instead of hardcoded
    corrections.  A shifted row remains visible to the curator and is excluded
    from any optional enrichment performed by the importer.
    """

    report = ValidationReport()
    for index, row in enumerate(rows):
        rule_id = row.get("rule_id") or f"row-{index}"
        location = f"Python规则库:{row.get('_source_row', '?')} ({rule_id})"
        priority = row.get("priority")
        pseudo_condition = row.get("pseudo_condition")
        function_name = row.get("recommended_function")
        forbid = str(row.get("forbid") or "").lower()
        fallback = str(row.get("accessibility_fallback") or "").lower()

        if not isinstance(priority, str) or not PRIORITY_RE.fullmatch(priority):
            report.add(
                "error",
                "possible_column_shift",
                f"priority must look like P0/P1, found {priority!r}.",
                location=location,
            )
        if not isinstance(function_name, str) or not IDENTIFIER_RE.fullmatch(
            function_name
        ):
            report.add(
                "error",
                "possible_column_shift",
                "recommended_function is missing or is not a Python identifier.",
                location=location,
                context={"value": function_name},
            )
        if row.get("module") == "palette" and not pseudo_condition:
            report.add(
                "error",
                "possible_column_shift",
                "Palette rule is missing pseudo_condition.",
                location=location,
            )
        if "jet" in fallback or "rainbow" in fallback:
            report.add(
                "error",
                "unsafe_accessibility_fallback",
                "jet/rainbow appears in accessibility_fallback.",
                location=location,
            )
        if "select_" in forbid or forbid.endswith("_palette"):
            report.add(
                "warning",
                "possible_column_shift",
                "forbid contains a function-like value.",
                location=location,
                context={"value": row.get("forbid")},
            )
    return report


def validate_registry_bundle(
    palettes: Any,
    selection_rules: Any,
    evidence: Any,
) -> ValidationReport:
    report = ValidationReport()
    report.extend(validate_palettes(palettes))
    report.extend(validate_selection_rules(selection_rules))
    report.extend(validate_evidence(evidence))

    palette_ids = {
        palette.get("palette_id")
        for palette in palettes
        if isinstance(palette, Mapping)
    } if isinstance(palettes, list) else set()

    if isinstance(selection_rules, list):
        for index, rule in enumerate(selection_rules):
            if not isinstance(rule, Mapping):
                continue
            for palette_id in rule.get("candidate_palette_ids", []):
                if palette_id not in palette_ids:
                    report.add(
                        "error",
                        "unknown_palette_reference",
                        f"Selection rule references unknown palette '{palette_id}'.",
                        location=f"selection_rules[{index}]",
                    )

    if isinstance(evidence, list):
        for index, item in enumerate(evidence):
            if not isinstance(item, Mapping):
                continue
            for palette_id in item.get("palette_ids", []):
                if palette_id not in palette_ids:
                    report.add(
                        "error",
                        "unknown_palette_reference",
                        f"Evidence references unknown palette '{palette_id}'.",
                        location=f"palette_evidence[{index}]",
                    )
    return report

