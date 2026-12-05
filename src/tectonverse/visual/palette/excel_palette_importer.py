"""Read the CNS workbook once and generate Palette Registry v0.1 JSON files.

This is an offline import step.  The workbook is opened with ``read_only=True``
and is never saved.  Runtime code reads the generated JSON files instead.

Run with::

    python -m tectonverse.visual.palette.excel_palette_importer \
        path/to/CNS_database.xlsx \
        --output-dir src/tectonverse/visual/palette/data
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

try:
    from openpyxl import load_workbook
except ImportError as exc:  # pragma: no cover - environment-specific message
    raise ImportError(
        "openpyxl is required only for the offline Excel import step."
    ) from exc

from .schema_validator import (
    RegistryValidationError,
    ValidationReport,
    validate_excel_python_rules,
    validate_registry_bundle,
)


SCHEMA_VERSION = "0.1"
HEADER_ROW = 3

PALETTE_TYPE_MAP = {
    "分类色": "categorical",
    "分类线色": "categorical",
    "二分类色": "categorical",
    "离散分类": "categorical",
    "离散低饱和色": "categorical",
    "顺序色": "sequential",
    "连续色": "sequential",
    "顺序热色": "sequential",
    "感知均匀顺序色": "sequential",
    "分歧色": "diverging",
    "近单色": "neutral",
    "中性色/透明度辅助": "neutral",
    "中性色或单色": "neutral",
    "组合语义色": "composite",
    "三维语义色": "composite",
    "连续+分类": "composite",
    "变量色带+受限透明度": "composite",
    "顺序色+透明度": "sequential",
}

REQUIRED_COLUMNS = {
    "全样本索引": {
        "图ID",
        "论文ID",
        "图号",
        "一级大类",
        "科学领域",
        "核心变量",
        "色盲分",
        "黑白分",
        "小屏分",
        "颜色语义分",
        "信息层级分",
        "极简分",
        "AI模板分",
        "综合评分",
        "来源URL",
    },
    "配色深度分析": {
        "图ID",
        "原色带类型",
        "科学变量",
        "主要风险",
        "CNS级优化",
        "色卡1",
        "色卡2",
        "色卡3",
        "色卡4",
        "色卡5",
        "推荐色带类型",
        "推荐色板",
        "非颜色冗余",
        "禁止项",
        "平台规则摘要",
    },
    "科学变量色彩规则": {
        "规则ID",
        "科学变量/场景",
        "数据属性",
        "是否有关键中心值",
        "推荐色带类型",
        "推荐 cmap",
        "低端语义",
        "中心语义",
        "高端语义",
        "色卡低",
        "色卡中",
        "色卡高",
        "背景策略",
        "非颜色冗余",
        "色盲要求",
        "黑白要求",
        "决策说明",
    },
    "Python规则库": {
        "rule_id",
        "module",
        "accessibility_fallback",
        "forbid",
        "recommended_function",
        "priority",
        "pseudo_condition",
    },
    "论文来源": {
        "论文ID",
        "论文题目",
        "年份",
        "期刊",
        "DOI",
        "官方URL",
    },
}


# These are compact display anchors, not replacements for the full upstream
# colormap definitions.  They let Registry v0.1 return usable colors without
# importing matplotlib, PyGMT, or an LLM at runtime.
PREDEFINED_PALETTES: dict[str, dict[str, Any]] = {
    "inferno": {
        "name": "inferno",
        "type": "sequential",
        "colors": ["#000004", "#420A68", "#932667", "#DD513A", "#FCA50A", "#FCFFA4"],
    },
    "magma": {
        "name": "magma",
        "type": "sequential",
        "colors": ["#000004", "#3B0F70", "#8C2981", "#DE4968", "#FE9F6D", "#FCFDBF"],
    },
    "viridis": {
        "name": "viridis",
        "type": "sequential",
        "colors": ["#440154", "#414487", "#2A788E", "#22A884", "#7AD151", "#FDE725"],
    },
    "cividis": {
        "name": "cividis",
        "type": "sequential",
        "colors": ["#00224E", "#2E4A7D", "#576D8C", "#8A8C78", "#C3AA4A", "#FDE737"],
    },
    "batlow": {
        "name": "batlow",
        "type": "sequential",
        "colors": ["#011959", "#124E78", "#25848E", "#7E9B6C", "#D7A23A", "#FACCFA"],
    },
    "vik": {
        "name": "vik",
        "type": "diverging",
        "colors": ["#001260", "#2C6DB2", "#F2F2F2", "#D9822B", "#590007"],
    },
    "cork": {
        "name": "cork",
        "type": "diverging",
        "colors": ["#263C19", "#78936C", "#F2F2F2", "#9B7C95", "#3C1737"],
    },
    "broc": {
        "name": "broc",
        "type": "diverging",
        "colors": ["#2D3E8F", "#7B91B5", "#F7F7F7", "#9A866C", "#4A291E"],
    },
    "rdbu_r": {
        "name": "RdBu_r",
        "type": "diverging",
        "colors": ["#2166AC", "#67A9CF", "#F7F7F7", "#EF8A62", "#B2182B"],
    },
    "greys": {
        "name": "Greys",
        "type": "neutral",
        "colors": ["#F7F7F7", "#CCCCCC", "#969696", "#525252", "#111111"],
    },
    "okabe_ito": {
        "name": "Okabe–Ito",
        "type": "categorical",
        "colors": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"],
    },
    "tol_muted": {
        "name": "Tol muted",
        "type": "categorical",
        "colors": ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"],
    },
    "tab10": {
        "name": "tab10",
        "type": "categorical",
        "colors": ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF"],
    },
}

CMAP_ALIASES = {
    "inferno": "inferno",
    "magma": "magma",
    "viridis": "viridis",
    "cividis": "cividis",
    "batlow": "batlow",
    "vik": "vik",
    "cork": "cork",
    "broc": "broc",
    "rdbu_r": "rdbu_r",
    "greys": "greys",
    "okabe–ito": "okabe_ito",
    "okabe-ito": "okabe_ito",
    "tol muted": "tol_muted",
    "tab10": "tab10",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _split_terms(value: Any) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    return [part.strip() for part in re.split(r"[；;,，/]+", text) if part.strip()]


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "palette"


def _read_sheet_records(workbook: Any, sheet_name: str) -> list[dict[str, Any]]:
    if sheet_name not in workbook.sheetnames:
        return []
    sheet = workbook[sheet_name]
    headers = [cell.value for cell in sheet[HEADER_ROW]]
    records: list[dict[str, Any]] = []
    for row_number, row in enumerate(
        sheet.iter_rows(min_row=HEADER_ROW + 1, values_only=True),
        start=HEADER_ROW + 1,
    ):
        if not any(value is not None for value in row):
            continue
        record = {
            str(header): value
            for header, value in zip(headers, row)
            if header is not None
        }
        record["_source_row"] = row_number
        records.append(record)
    return records


def _validate_source_columns(
    workbook: Any,
    report: ValidationReport,
) -> None:
    for sheet_name, expected in REQUIRED_COLUMNS.items():
        if sheet_name not in workbook.sheetnames:
            report.add(
                "error",
                "missing_sheet",
                f"Required sheet '{sheet_name}' is missing.",
                location=sheet_name,
            )
            continue
        headers = {
            str(cell.value)
            for cell in workbook[sheet_name][HEADER_ROW]
            if cell.value is not None
        }
        missing = expected - headers
        if missing:
            report.add(
                "error",
                "missing_source_columns",
                f"Missing columns: {sorted(missing)}.",
                location=sheet_name,
            )


def _normalize_palette_type(value: Any, report: ValidationReport, location: str) -> str:
    text = _clean_text(value)
    normalized = PALETTE_TYPE_MAP.get(text)
    if normalized is None:
        report.add(
            "error",
            "unmapped_palette_type",
            f"No palette type mapping for {text!r}.",
            location=location,
        )
        return "composite"
    return normalized


def _normalize_center(value: Any) -> tuple[str, float | None]:
    text = _clean_text(value).lower()
    if text in {"", "否", "通常否", "na", "n/a", "none"}:
        return "none", None
    if "依变量" in text or "variable" in text:
        return "metadata", None
    if "0" in text:
        if "通常" in text or "可选" in text or "optional" in text:
            return "conditional", 0.0
        return "fixed", 0.0
    return "conditional", None


def _data_kind(data_property: Any) -> str:
    text = _clean_text(data_property).lower()
    if any(token in text for token in ("名义", "分类", "category", "nominal")):
        return "categorical"
    return "continuous"


def _variable_tags(value: Any) -> list[str]:
    text = _clean_text(value).lower()
    tags: list[str] = []
    mapping = {
        "温度": "temperature",
        "temperature": "temperature",
        "异常": "anomaly",
        "残差": "residual",
        "形变": "deformation",
        "速度": "velocity",
        "密度": "density",
        "深度": "depth",
        "年龄": "age",
        "时间": "time",
        "浓度": "concentration",
        "熔体": "melt_fraction",
        "厚度": "thickness",
        "地形": "topography",
        "水深": "bathymetry",
        "地质": "geology",
        "样品": "sample_category",
        "不确定": "uncertainty",
        "置信": "uncertainty",
        "矢量": "vector_field",
        "运动方向": "vector_field",
        "事件": "event_density",
        "点云": "point_cloud",
        "三维": "three_dimensional",
    }
    for token, tag in mapping.items():
        if token in text and tag not in tags:
            tags.append(tag)
    if not tags:
        tags.append("general")
    return tags


def _recommended_focus(variable_text: Any, palette_type: str) -> list[str]:
    text = _clean_text(variable_text).lower()
    if "异常" in text or "残差" in text or palette_type == "diverging":
        return ["neutral", "high", "low", "both"]
    if "温度" in text or palette_type == "sequential":
        return ["neutral", "high", "low"]
    return ["neutral"]


def _candidate_aliases(value: Any) -> list[str]:
    text = _clean_text(value).lower().replace("＋", "+")
    found: list[str] = []
    for alias, palette_id in CMAP_ALIASES.items():
        if alias in text and palette_id not in found:
            found.append(palette_id)
    return found


def _merge_unique(existing: list[str], incoming: Iterable[str]) -> list[str]:
    for item in incoming:
        if item and item not in existing:
            existing.append(item)
    return existing


def _make_builtin_palette(
    palette_id: str,
    rule: Mapping[str, Any],
    source_file: str,
) -> dict[str, Any]:
    definition = PREDEFINED_PALETTES[palette_id]
    palette_type = definition["type"]
    variable_text = rule.get("科学变量/场景")
    center_policy, center_value = _normalize_center(rule.get("是否有关键中心值"))
    return {
        "palette_id": palette_id,
        "palette_name": definition["name"],
        "source": {
            "type": "builtin_reference",
            "workbook": source_file,
            "sheet": "科学变量色彩规则",
            "row": rule["_source_row"],
        },
        "palette_type": palette_type,
        "colors": definition["colors"],
        "suitable_data": [_data_kind(rule.get("数据属性")), _clean_text(rule.get("数据属性"))],
        "recommended_focus": _recommended_focus(variable_text, palette_type),
        "scientific_reference": {
            "rule_id": rule.get("规则ID"),
            "variable_scene": variable_text,
            "low_semantics": rule.get("低端语义"),
            "center_semantics": rule.get("中心语义"),
            "high_semantics": rule.get("高端语义"),
        },
        "notes": [
            "Colors are compact display anchors; use the backend's full colormap for rendering.",
            _clean_text(rule.get("决策说明")),
        ],
        "variable_tags": _variable_tags(variable_text),
        "center_policy": center_policy,
        "center_value": center_value,
        "background_strategy": rule.get("背景策略"),
        "non_color_redundancy": _split_terms(rule.get("非颜色冗余")),
        "constraints": {
            "colorblind": rule.get("色盲要求"),
            "grayscale": rule.get("黑白要求"),
        },
        "backend_names": {"matplotlib": definition["name"], "pygmt": definition["name"]},
        "status": "active",
    }


def _build_from_scientific_rules(
    rules: list[dict[str, Any]],
    source_file: str,
    report: ValidationReport,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    palettes: dict[str, dict[str, Any]] = {}
    selection_rules: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []

    for rule in rules:
        rule_id = _clean_text(rule.get("规则ID"))
        location = f"科学变量色彩规则:{rule.get('_source_row', '?')}"
        if not rule_id:
            report.add(
                "error",
                "missing_rule_id",
                "Scientific color rule is missing 规则ID.",
                location=location,
            )
            continue
        palette_type = _normalize_palette_type(
            rule.get("推荐色带类型"), report, location
        )
        colors = [
            _clean_text(rule.get(column)).upper()
            for column in ("色卡低", "色卡中", "色卡高")
            if _clean_text(rule.get(column))
        ]
        variable_text = rule.get("科学变量/场景")
        center_policy, center_value = _normalize_center(rule.get("是否有关键中心值"))
        custom_id = f"cns_{rule_id.lower()}_anchors"
        custom_palette = {
            "palette_id": custom_id,
            "palette_name": f"CNS {rule_id} anchors",
            "source": {
                "type": "workbook_curated",
                "workbook": source_file,
                "sheet": "科学变量色彩规则",
                "row": rule["_source_row"],
            },
            "palette_type": palette_type,
            "colors": colors,
            "suitable_data": [_data_kind(rule.get("数据属性")), _clean_text(rule.get("数据属性"))],
            "recommended_focus": _recommended_focus(variable_text, palette_type),
            "scientific_reference": {
                "rule_id": rule_id,
                "variable_scene": variable_text,
                "low_semantics": rule.get("低端语义"),
                "center_semantics": rule.get("中心语义"),
                "high_semantics": rule.get("高端语义"),
            },
            "notes": [
                "Three curated design anchors from the workbook; not a full sampled colormap.",
                _clean_text(rule.get("决策说明")),
            ],
            "variable_tags": _variable_tags(variable_text),
            "center_policy": center_policy,
            "center_value": center_value,
            "background_strategy": rule.get("背景策略"),
            "non_color_redundancy": _split_terms(rule.get("非颜色冗余")),
            "constraints": {
                "colorblind": rule.get("色盲要求"),
                "grayscale": rule.get("黑白要求"),
                "python_parameter_suggestion": rule.get("Python参数建议"),
            },
            "status": "experimental",
        }
        palettes[custom_id] = custom_palette

        named_candidates = _candidate_aliases(rule.get("推荐 cmap"))
        for candidate_id in named_candidates:
            if candidate_id not in palettes:
                palettes[candidate_id] = _make_builtin_palette(
                    candidate_id, rule, source_file
                )
            else:
                palette = palettes[candidate_id]
                _merge_unique(palette["variable_tags"], _variable_tags(variable_text))
                _merge_unique(
                    palette["recommended_focus"],
                    _recommended_focus(variable_text, palette["palette_type"]),
                )
                _merge_unique(
                    palette["suitable_data"],
                    [_data_kind(rule.get("数据属性")), _clean_text(rule.get("数据属性"))],
                )

        candidates = [custom_id, *named_candidates]
        data_kind = _data_kind(rule.get("数据属性"))
        is_diverging = palette_type == "diverging"
        selection_rule = {
            "rule_id": rule_id,
            "data_kind": data_kind,
            "data_property": rule.get("数据属性"),
            "variable_tags": _variable_tags(variable_text),
            "crosses_zero": True if is_diverging else None,
            "center_policy": center_policy,
            "center_value": center_value,
            "required_palette_type": palette_type,
            "candidate_palette_ids": candidates,
            "recommended_focus": _recommended_focus(variable_text, palette_type),
            "priority": 100 if is_diverging or "温度" in _clean_text(variable_text) else 50,
            "reason": rule.get("决策说明"),
            "source": {
                "workbook": source_file,
                "sheet": "科学变量色彩规则",
                "row": rule["_source_row"],
            },
        }
        selection_rules.append(selection_rule)
        evidence.append(
            {
                "evidence_id": f"rule-{rule_id.lower()}",
                "palette_ids": candidates,
                "source": "scientific_variable_color_rule",
                "source_sheet": "科学变量色彩规则",
                "source_row": rule["_source_row"],
                "selection_reason": rule.get("决策说明"),
                "variable_scene": variable_text,
                "data_property": rule.get("数据属性"),
                "constraints": {
                    "colorblind": rule.get("色盲要求"),
                    "grayscale": rule.get("黑白要求"),
                    "background": rule.get("背景策略"),
                },
            }
        )

    return palettes, selection_rules, evidence


def _build_paper_evidence(
    deep_rows: list[dict[str, Any]],
    figure_rows: list[dict[str, Any]],
    paper_rows: list[dict[str, Any]],
    source_file: str,
    report: ValidationReport,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    figures = {row.get("图ID"): row for row in figure_rows}
    papers = {row.get("论文ID"): row for row in paper_rows}
    palettes: dict[str, dict[str, Any]] = {}
    evidence: list[dict[str, Any]] = []

    for row in deep_rows:
        figure_id = _clean_text(row.get("图ID"))
        location = f"配色深度分析:{row.get('_source_row', '?')}"
        figure = figures.get(figure_id)
        if figure is None:
            report.add(
                "error",
                "unknown_figure_id",
                f"图ID '{figure_id}' is absent from 全样本索引.",
                location=location,
            )
            continue
        paper = papers.get(figure.get("论文ID"), {})
        palette_type = _normalize_palette_type(
            row.get("推荐色带类型"), report, location
        )
        colors = [
            _clean_text(row.get(f"色卡{index}")).upper()
            for index in range(1, 6)
            if _clean_text(row.get(f"色卡{index}"))
        ]
        palette_id = f"paper_{_slug(figure_id)}_v01"
        variable_text = row.get("科学变量")
        palette = {
            "palette_id": palette_id,
            "palette_name": f"{figure_id} curated design card",
            "source": {
                "type": "paper_derived_visual_approximation",
                "workbook": source_file,
                "sheet": "配色深度分析",
                "row": row["_source_row"],
                "figure_id": figure_id,
                "paper_id": figure.get("论文ID"),
                "doi": paper.get("DOI"),
                "url": paper.get("官方URL") or figure.get("来源URL"),
                "exact_author_color": False,
            },
            "palette_type": palette_type,
            "colors": colors,
            "suitable_data": [_data_kind(row.get("原色带类型")), _clean_text(row.get("原色带类型"))],
            "recommended_focus": _recommended_focus(variable_text, palette_type),
            "scientific_reference": {
                "figure_id": figure_id,
                "figure_number": figure.get("图号"),
                "scientific_domain": figure.get("科学领域"),
                "scientific_variables": variable_text,
            },
            "notes": [
                _clean_text(row.get("CNS级优化")),
                _clean_text(row.get("平台规则摘要")),
                "Workbook colors are visual design approximations, not exact author vector colors.",
            ],
            "variable_tags": _variable_tags(variable_text),
            "center_policy": "none",
            "center_value": None,
            "background_strategy": None,
            "non_color_redundancy": _split_terms(row.get("非颜色冗余")),
            "constraints": {
                "forbid": _split_terms(row.get("禁止项")),
                "risk": row.get("主要风险"),
            },
            "quality_scores": {
                "colorblind": figure.get("色盲分"),
                "grayscale": figure.get("黑白分"),
                "small_screen": figure.get("小屏分"),
                "semantic": figure.get("颜色语义分"),
                "hierarchy": figure.get("信息层级分"),
                "minimalism": figure.get("极简分"),
                "ai_template": figure.get("AI模板分"),
                "overall": figure.get("综合评分"),
            },
            "status": "experimental",
        }
        palettes[palette_id] = palette

        named_candidates = _candidate_aliases(row.get("推荐色板"))
        evidence_palette_ids = [palette_id, *named_candidates]
        evidence.append(
            {
                "evidence_id": f"figure-{_slug(figure_id)}",
                "palette_ids": evidence_palette_ids,
                "source": "paper_figure_color_analysis",
                "source_sheet": "配色深度分析",
                "source_row": row["_source_row"],
                "figure_id": figure_id,
                "paper_id": figure.get("论文ID"),
                "paper_title": paper.get("论文题目"),
                "doi": paper.get("DOI"),
                "source_url": paper.get("官方URL") or figure.get("来源URL"),
                "selection_reason": row.get("CNS级优化"),
                "original_color_structure": row.get("原图配色结构"),
                "risk": row.get("主要风险"),
                "constraints": {
                    "forbid": _split_terms(row.get("禁止项")),
                    "redundancy": _split_terms(row.get("非颜色冗余")),
                },
                "quality_scores": palette["quality_scores"],
                "extraction_method": "visual_approximation",
                "exact_author_color": False,
            }
        )
    return palettes, evidence


def _merge_palettes(
    target: dict[str, dict[str, Any]],
    incoming: Mapping[str, dict[str, Any]],
    report: ValidationReport,
) -> None:
    for palette_id, palette in incoming.items():
        if palette_id in target:
            if target[palette_id]["colors"] != palette["colors"]:
                report.add(
                    "error",
                    "conflicting_palette_definition",
                    f"Palette '{palette_id}' has conflicting color definitions.",
                    location=palette_id,
                )
            continue
        target[palette_id] = palette


def _metadata(source_file: str, source_report: ValidationReport) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "generated_from": source_file,
        "excel_read_only": True,
        "source_validation": source_report.to_dict(),
    }


def import_workbook(
    excel_path: str | Path,
    output_dir: str | Path,
    *,
    strict_source: bool = False,
) -> ValidationReport:
    """Generate the three registry JSON files from a workbook.

    In non-strict mode, source validation errors are reported and embedded in
    metadata, while independently valid sheets can still generate JSON.  The
    generated JSON bundle itself must always pass validation.
    """

    excel_path = Path(excel_path)
    output_dir = Path(output_dir)
    if not excel_path.is_file():
        raise FileNotFoundError(excel_path)

    workbook = load_workbook(
        filename=excel_path,
        read_only=True,
        data_only=False,
        keep_links=False,
    )
    try:
        source_report = ValidationReport()
        _validate_source_columns(workbook, source_report)
        figures = _read_sheet_records(workbook, "全样本索引")
        deep_rows = _read_sheet_records(workbook, "配色深度分析")
        scientific_rules = _read_sheet_records(workbook, "科学变量色彩规则")
        python_rules = _read_sheet_records(workbook, "Python规则库")
        papers = _read_sheet_records(workbook, "论文来源")
        source_report.extend(validate_excel_python_rules(python_rules))
    finally:
        workbook.close()

    if strict_source and source_report.has_errors:
        raise RegistryValidationError(source_report)

    source_file = excel_path.name
    palettes, selection_rules, rule_evidence = _build_from_scientific_rules(
        scientific_rules,
        source_file,
        source_report,
    )
    paper_palettes, paper_evidence = _build_paper_evidence(
        deep_rows,
        figures,
        papers,
        source_file,
        source_report,
    )
    _merge_palettes(palettes, paper_palettes, source_report)

    # Paper evidence may mention a named palette not present in the scientific
    # rules.  Add only known, explicitly curated definitions.
    all_referenced = {
        palette_id
        for item in paper_evidence
        for palette_id in item["palette_ids"]
    }
    for palette_id in sorted(all_referenced):
        if palette_id in palettes or palette_id not in PREDEFINED_PALETTES:
            continue
        definition = PREDEFINED_PALETTES[palette_id]
        palettes[palette_id] = {
            "palette_id": palette_id,
            "palette_name": definition["name"],
            "source": {"type": "builtin_reference", "workbook": source_file},
            "palette_type": definition["type"],
            "colors": definition["colors"],
            "suitable_data": ["continuous" if definition["type"] != "categorical" else "categorical"],
            "recommended_focus": ["neutral", "high", "low"] if definition["type"] == "sequential" else ["neutral"],
            "scientific_reference": {"evidence": "配色深度分析"},
            "notes": ["Compact display anchors for a known palette."],
            "variable_tags": ["general"],
            "center_policy": "fixed" if definition["type"] == "diverging" else "none",
            "center_value": 0.0 if definition["type"] == "diverging" else None,
            "background_strategy": None,
            "non_color_redundancy": [],
            "constraints": {},
            "backend_names": {"matplotlib": definition["name"], "pygmt": definition["name"]},
            "status": "active",
        }

    palette_items = sorted(palettes.values(), key=lambda item: item["palette_id"])
    evidence_items = [*rule_evidence, *paper_evidence]
    bundle_report = validate_registry_bundle(
        palette_items,
        selection_rules,
        evidence_items,
    )
    if bundle_report.has_errors:
        raise RegistryValidationError(bundle_report)

    metadata = _metadata(source_file, source_report)
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "palettes.json": {**deepcopy(metadata), "palettes": palette_items},
        "selection_rules.json": {
            **deepcopy(metadata),
            "selection_rules": selection_rules,
        },
        "palette_evidence.json": {
            **deepcopy(metadata),
            "palette_evidence": evidence_items,
        },
    }
    for filename, payload in payloads.items():
        (output_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return source_report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excel_path", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("data"),
    )
    parser.add_argument(
        "--strict-source",
        action="store_true",
        help="Fail before generation when the source workbook has validation errors.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        report = import_workbook(
            args.excel_path,
            args.output_dir,
            strict_source=args.strict_source,
        )
    except RegistryValidationError as exc:
        print(exc.report.format_text())
        return 2
    print(report.format_text())
    print(f"Generated Palette Registry v0.1 in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

