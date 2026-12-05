"""Interpret natural language as validated, rendering-only map revisions."""

import json
import os
import re

from .figure_revision_schema import SCIENCE_TERMS, apply_rendering_patch


ACTION_PATCHES = {
    "coastline_lighter": {"coastline_pen": "0.20p,gray60"},
    "coastline_darker": {"coastline_pen": "0.30p,gray25"},
    "coastline_thinner": {"coastline_pen": "0.18p,gray35"},
    "coastline_thicker": {"coastline_pen": "0.45p,gray25"},
    "border_lighter": {"border_pen": "1/0.18p,gray75"},
    "border_darker": {"border_pen": "1/0.18p,gray35"},
    "border_thinner": {"border_pen": "1/0.12p,gray60"},
    "border_thicker": {"border_pen": "1/0.35p,gray60"},
    "font_smaller": {"title_font": "9p,Helvetica-Bold,gray10", "label_font": "7p,Helvetica,gray15", "annotation_font": "6.5p,Helvetica,gray20"},
    "font_larger": {"title_font": "13p,Helvetica-Bold,gray10", "label_font": "10p,Helvetica,gray15", "annotation_font": "9p,Helvetica,gray20"},
    "colorbar_shorter": {"colorbar_width": "7.5c"},
    "colorbar_longer": {"colorbar_width": "11c"},
    "colorbar_thinner": {"colorbar_height": "0.16c"},
    "colorbar_thicker": {"colorbar_height": "0.30c"},
    "colorbar_lower": {"colorbar_offset": ("0c", "0.8c")},
    "colorbar_higher": {"colorbar_offset": ("0c", "0.35c")},
    "dpi_higher": {"dpi": 450},
    "dpi_lower": {"dpi": 200},
    "spacing_more": {"title_offset": "7p"},
    "spacing_less": {"title_offset": "2p"},
}

SCIENCE_MESSAGE = "This request changes scientific parameters. Run a new analysis above to regenerate all three candidates."


def _scientific_request(text):
    lowered = text.lower()
    lowered = re.sub(r"标题(?:改成|设为|换成|写成|：|:)\s*[^，,；;。]+", "标题改成", lowered)
    if any(term in lowered for term in SCIENCE_TERMS):
        return True
    return (bool(re.search(r"颜色|色彩|色系|colou?r", lowered))
            and not re.search(r"海岸线|岸线|国界|边界|边框|色条|色标|colorbar|coast|border", lowered))


def _local_actions(text, title):
    lowered = text.lower()
    patch = {}
    title_match = re.search(r"(?:标题(?:改成|设为|换成|写成|：|:)|title\s*(?:to|:))\s*[\"“]?([^\n\"”]+)", text, re.I)
    if title_match:
        patch["title"] = re.split(r"[，,；;]", title_match.group(1), maxsplit=1)[0].strip(" 。.")
    elif re.search(r"标题.{0,5}(简洁|简短|精简|短一点)|shorter title", lowered):
        patch["title"] = title.split(" at ")[0].split(" | ")[0][:35]

    def add_line(subject, prefix):
        match = re.search(subject, lowered)
        if not match:
            return
        fragment = re.split(r"[，,；;。]|海岸线|岸线|国界|边界|边框|coastline|shoreline|border", lowered[match.end():], maxsplit=1)[0]
        if re.search(r"淡|浅|弱|不明显|light|subtle|faint", fragment):
            patch.update(ACTION_PATCHES[prefix + "_lighter"])
        elif re.search(r"深|暗|明显|清晰|dark|strong|visible", fragment):
            patch.update(ACTION_PATCHES[prefix + "_darker"])
        if re.search(r"细|薄|thin|narrow", fragment):
            patch.update(ACTION_PATCHES[prefix + "_thinner"])
        elif re.search(r"粗|厚|加重|thick|bold", fragment):
            patch.update(ACTION_PATCHES[prefix + "_thicker"])

    add_line(r"海岸线|岸线|coastline|shoreline", "coastline")
    add_line(r"国界|边界|边框|border", "border")
    if re.search(r"字体|字号|文字大小|font", lowered):
        if re.search(r"小|缩小|smaller", lowered):
            patch.update(ACTION_PATCHES["font_smaller"])
        elif re.search(r"大|放大|larger", lowered):
            patch.update(ACTION_PATCHES["font_larger"])
    if re.search(r"colorbar|色条|色标", lowered):
        if re.search(r"窄|短|缩短|short|narrow", lowered):
            patch.update(ACTION_PATCHES["colorbar_shorter"])
        elif re.search(r"长|宽|加长|long|wide", lowered):
            patch.update(ACTION_PATCHES["colorbar_longer"])
        if re.search(r"薄|细|thin", lowered):
            patch.update(ACTION_PATCHES["colorbar_thinner"])
        elif re.search(r"厚|粗|thick", lowered):
            patch.update(ACTION_PATCHES["colorbar_thicker"])
        if re.search(r"下|低|lower", lowered):
            patch.update(ACTION_PATCHES["colorbar_lower"])
        elif re.search(r"上|高一点|higher", lowered):
            patch.update(ACTION_PATCHES["colorbar_higher"])
    if re.search(r"分辨率|清晰度|dpi|resolution", lowered):
        if re.search(r"高|提升|增加|清晰|higher", lowered):
            patch.update(ACTION_PATCHES["dpi_higher"])
        elif re.search(r"低|降低|lower", lowered):
            patch.update(ACTION_PATCHES["dpi_lower"])
        match = re.search(r"(\d{3})\s*dpi", lowered)
        if match:
            patch["dpi"] = int(match.group(1))
    if re.search(r"留白|版面|间距|spacing", lowered):
        patch.update(ACTION_PATCHES["spacing_less" if re.search(r"少|紧凑|缩小|减少|less", lowered) else "spacing_more"])
    return patch


def _model_actions(text, title, client_factory=None):
    """Structured AI fallback for wording outside the local vocabulary."""
    from openai import OpenAI
    from tectonverse.ai.planner import _validate_api_key

    allowed_actions = list(ACTION_PATCHES) + ["title_shorter"]
    schema = {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": ["rendering", "scientific", "unsupported"]},
            "actions": {"type": "array", "items": {"type": "string", "enum": allowed_actions}},
            "title": {"type": "string"},
        },
        "required": ["intent", "actions", "title"],
        "additionalProperties": False,
    }
    factory = client_factory or (lambda: OpenAI(
        api_key=_validate_api_key(os.getenv("OPENAI_API_KEY")), timeout=12.0, max_retries=0,
    ))
    response = factory().responses.create(
        model="gpt-6-luna",
        instructions=(
            "Interpret a map revision request into the supplied JSON schema. "
            "Only title, coastline/border pens, fonts, colorbar geometry, dpi and spacing are rendering changes. "
            "Data, variable, depth/time, anomaly detection, numeric range, palette/colors and scientific focus "
            "are scientific changes: intent=scientific with no actions. "
            "For rendering choose only supported actions. Set title only for an explicitly requested new title; "
            "otherwise use an empty string. If nothing fits, intent=unsupported."
        ),
        input=json.dumps({"request": text, "current_title": title}, ensure_ascii=False),
        text={"format": {"type": "json_schema", "name": "figure_revision_intent",
                         "strict": True, "schema": schema}},
    )
    payload = json.loads(response.output_text)
    if payload.get("intent") == "scientific":
        raise ValueError(SCIENCE_MESSAGE)
    if payload.get("intent") != "rendering":
        return {}
    patch = {}
    for action in payload.get("actions", []):
        if action == "title_shorter":
            patch["title"] = title.split(" at ")[0].split(" | ")[0][:35]
        elif action in ACTION_PATCHES:
            patch.update(ACTION_PATCHES[action])
    if payload.get("title"):
        patch["title"] = payload["title"]
    return patch


def parse_revision_request(message, config, title, *, client_factory=None):
    text = message.strip()
    if _scientific_request(text):
        raise ValueError(SCIENCE_MESSAGE)
    patch = _local_actions(text, title)
    if not patch:
        try:
            patch = _model_actions(text, title, client_factory)
        except ValueError as exc:
            if str(exc) == SCIENCE_MESSAGE:
                raise
            patch = {}
        except Exception:
            patch = {}
    if not patch:
        raise ValueError("I could not convert that request into a safe rendering change. Specify the title, coastlines, borders, fonts, colorbar, resolution, or spacing.")
    new_config, new_title = apply_rendering_patch(config, patch)
    return patch, new_config, new_title or title
