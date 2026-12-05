"""Validated scientific intent and recomputation dependencies."""

from dataclasses import dataclass, asdict
import re

from tectonverse.visual.range_optimizer import _infer_critical_value


DEPENDENCIES = {
    "rendering_refinement": ("renderer",),
    "palette_refinement": ("palette_selector", "palette_quality", "candidate_renderer"),
    "range_refinement": ("range_optimizer", "cpt", "renderer"),
    "focus_refinement": ("palette_selector", "palette_quality", "range_optimizer", "cpt", "candidate_renderer"),
    "data_selection_refinement": ("data_selection", "data_profiler", "anomaly_analyzer", "palette_selector", "palette_quality", "range_optimizer", "cpt", "candidate_renderer"),
}


@dataclass(frozen=True)
class ScientificRefinementSpec:
    focus: str = "unchanged"
    palette_intent: str = "unchanged"
    range_intent: str = "unchanged"
    critical_value: float | None = None
    anomaly_emphasis: str = "unchanged"
    preserve_all_anomalies: bool = True
    variable: str | None = None
    depth_km: float | None = None
    time: str | None = None

    def __post_init__(self):
        if self.focus not in {"high", "low", "neutral", "unchanged"}:
            raise ValueError("Invalid scientific focus.")
        if self.palette_intent not in {"warmer", "cooler", "higher_contrast", "more_conservative", "publication_style", "unchanged"}:
            raise ValueError("Invalid palette intent.")
        if self.range_intent not in {"expand_high", "expand_low", "compress_high", "compress_low", "narrow", "widen", "balanced", "unchanged"}:
            raise ValueError("Invalid range intent.")
        if self.anomaly_emphasis not in {"stronger", "weaker", "balanced", "unchanged"}:
            raise ValueError("Invalid anomaly emphasis.")
        if not self.preserve_all_anomalies:
            raise ValueError("Automatic removal of coherent anomalies is unsupported.")

    def to_dict(self):
        return asdict(self)


def classify_refinement(message):
    """Conservative rules: ambiguity stays unsupported instead of changing science."""
    text = message.lower().strip()
    # A literal figure title describes text to render, not a new data variable.
    text = re.sub(r"标题(?:改成|设为|换成|写成|：|:)\s*[^，,；;。]+", "标题改成", text)
    rendering = bool(re.search(r"标题|海岸线|岸线|国界|边框|字体|字号|色条.{0,3}(宽|窄|位置)|分辨率|留白|title|coast|border|font|dpi|spacing", text))
    scientific = bool(re.search(r"异常.{0,8}(明显|突出|强调|弱|强)|高温异常|低温异常|高值|低值|色阶范围|范围.{0,8}(缩|窄|扩|宽)|配色|色带|颜色|色系|作为.{0,4}中心|色阶中心|深度|\b\d+\s*km\b|变量|velocity|temperature|focus|palette|range|zero.center", text))
    palette_request = bool(re.search(r"配色|色带|颜色|色系|palette", text))
    focus_request = bool(re.search(r"关注低|突出低|关注高|突出高|低温异常|高温异常|low.values|high.values", text))
    if (rendering and scientific) or (palette_request and focus_request):
        return "mixed_refinement"
    if scientific:
        return "scientific_refinement"
    if rendering:
        return "rendering_refinement"
    return "unsupported"


def parse_scientific_refinement(message, variable_name, available_variables=()):
    text = message.lower()
    focus = "unchanged"
    if re.search(r"更.{0,5}(低温|低值)|关注低|突出低|low.temperature|low.values", text):
        focus = "low"
    elif re.search(r"更.{0,5}(高温|高值)|关注高|突出高|高温异常.*明显|high.temperature|high.values", text):
        focus = "high"
    palette = "unchanged"
    if re.search(r"更暖|暖.{0,3}(配色|色带)|warmer", text):
        palette = "warmer"
    elif re.search(r"更冷|冷.{0,3}(配色|色带)|cooler", text):
        palette = "cooler"
    elif re.search(r"保守.{0,3}(配色|色带)|conservative", text):
        palette = "more_conservative"
    range_intent = "unchanged"
    if re.search(r"范围.{0,5}(缩|窄)|色阶.{0,5}(缩|窄)|narrow", text):
        range_intent = "narrow"
    elif re.search(r"范围.{0,5}(扩|宽)|色阶.{0,5}(扩|宽)|widen", text):
        range_intent = "widen"
    emphasis = "stronger" if re.search(r"更明显|再明显|更突出|再突出|更强调|stronger", text) else "unchanged"
    depth_match = re.search(r"(\d+(?:\.\d+)?)\s*km", text)
    depth = float(depth_match.group(1)) if depth_match and re.search(r"深度|改看|at\s+\d", text) else None
    known_variables = tuple(available_variables) or ("velocity", "temperature", "density")
    variable = next((name for name in known_variables if name.lower() in text and name != variable_name), None)
    time_match = re.search(r"(?:时间|time)\s*(?:改成|换成|为|=|:|：)?\s*([0-9]{4}(?:-[0-9]{1,2}(?:-[0-9]{1,2})?)?|[0-9]+)", text)
    requested_time = time_match.group(1) if time_match else None
    critical = 0.0 if re.search(r"(?:把|以|将)\s*0\s*(?:作为|设为)|0\s*(?:作为|为)\s*(?:色阶)?中心|zero.center", text) else None
    if critical is not None and _infer_critical_value(variable_name) is None:
        raise ValueError(f"0 is not a meaningful visualization center for the current absolute {variable_name} field.")
    spec = ScientificRefinementSpec(focus=focus, palette_intent=palette, range_intent=range_intent,
                                    critical_value=critical, anomaly_emphasis=emphasis,
                                    variable=variable, depth_km=depth, time=requested_time)
    if variable or depth is not None or requested_time is not None:
        kind = "data_selection_refinement"
    elif focus != "unchanged":
        kind = "focus_refinement"
    elif palette != "unchanged":
        kind = "palette_refinement"
    elif range_intent != "unchanged" or emphasis != "unchanged" or critical is not None:
        kind = "range_refinement"
    else:
        raise ValueError("I could not identify that scientific change. Specify high or low values, a palette, or a color range.")
    return kind, spec
