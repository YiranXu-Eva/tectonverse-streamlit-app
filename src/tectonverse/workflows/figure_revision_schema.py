"""Strict allowlist for presentation-only map changes."""

from dataclasses import replace
import re

from tectonverse.visual.rendering import RenderingConfig


SCIENCE_TERMS = (
    "depth", "深度", "time", "时间", "variable", "变量", "focus", "科学重点",
    "palette", "配色", "色盘", "色阶范围", "颜色范围", "显示范围", "数值范围",
    "range", "breakpoint", "分位数", "阈值",
    "threshold", "anomaly", "异常检测", "critical", "原始数据", "dataarray",
)
ALLOWED = {
    "title", "figure_width_cm", "coastline_pen", "border_pen", "title_font",
    "label_font", "annotation_font", "colorbar_width", "colorbar_height",
    "colorbar_offset", "title_offset", "dpi",
}


def validate_rendering_patch(patch, current):
    if not isinstance(patch, dict) or not patch:
        raise ValueError("No supported rendering change was found.")
    forbidden = set(patch) - ALLOWED
    if forbidden:
        raise ValueError(f"Scientific or unsupported fields cannot be revised here: {sorted(forbidden)}")
    result = {}
    for key, value in patch.items():
        if key == "title":
            if (not isinstance(value, str) or not 1 <= len(value.strip()) <= 100
                    or not re.fullmatch(r"[\w\s.,:;()\-·，。；：（）]+", value)):
                raise ValueError("Title must be 1–100 characters on one line.")
            result[key] = value.strip()
        elif key == "figure_width_cm":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 10 <= value <= 18:
                raise ValueError("Figure width must be 10–18 cm.")
            result[key] = float(value)
        elif key == "dpi":
            if type(value) is not int or not 150 <= value <= 600:
                raise ValueError("DPI must be an integer from 150 to 600.")
            result[key] = value
        elif key in {"coastline_pen", "border_pen"}:
            if not isinstance(value, str) or not re.fullmatch(r"(?:1/)?0\.(?:[1-9]\d?)p,(?:gray\d{1,2}|black)", value):
                raise ValueError(f"Unsafe pen specification: {key}")
            result[key] = value
        elif key in {"title_font", "label_font", "annotation_font"}:
            if not isinstance(value, str) or not re.fullmatch(r"(?:[6-9]|1[0-6])(?:\.\d)?p,Helvetica(?:-Bold)?,(?:gray\d{1,2}|black)", value):
                raise ValueError(f"Unsafe font specification: {key}")
            result[key] = value
        elif key in {"colorbar_width", "colorbar_height"}:
            if not isinstance(value, str) or not re.fullmatch(r"\d+(?:\.\d+)?c", value):
                raise ValueError(f"Invalid colorbar dimension: {key}")
            number = float(value[:-1])
            low, high = (5, 14) if key == "colorbar_width" else (0.15, 0.5)
            if not low <= number <= high:
                raise ValueError(f"Colorbar {key} must be within {low}–{high} cm.")
            result[key] = value
        elif key == "title_offset":
            if not isinstance(value, str) or not re.fullmatch(r"\d+(?:\.\d+)?p", value) or not 2 <= float(value[:-1]) <= 12:
                raise ValueError("Title spacing must be 2–12 pt.")
            result[key] = value
        elif key == "colorbar_offset":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("Colorbar offset requires two centimeter values.")
            for item in value:
                if not isinstance(item, str) or not re.fullmatch(r"-?\d+(?:\.\d+)?c", item) or abs(float(item[:-1])) > 2:
                    raise ValueError("Colorbar offset must stay within ±2 cm.")
            result[key] = tuple(value)
    return result


def apply_rendering_patch(current, patch):
    valid = validate_rendering_patch(patch, current)
    title = valid.pop("title", None)
    if "figure_width_cm" in valid:
        valid["projection"] = f"M{valid['figure_width_cm']:g}c"
    config = replace(current, **valid)
    return config, title
