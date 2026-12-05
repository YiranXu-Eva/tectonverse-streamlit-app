"""Deterministic perceptual quality checks for scientific palettes.

The evaluator does not decide scientific suitability.  It inspects the
rendering behaviour of palettes already shortlisted by ``PaletteSelector``.
All metrics are derived from sampled sRGB colours and remain independent of
the input data range.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence


_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _clip(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    if not isinstance(color, str) or not _HEX_COLOR.fullmatch(color):
        raise ValueError(f"Invalid registry HEX colour: {color!r}")
    return tuple(int(color[index:index + 2], 16) / 255.0 for index in (1, 3, 5))


def _interpolate_anchors(
    anchors: Sequence[tuple[float, float, float]],
    sample_count: int,
) -> list[tuple[float, float, float]]:
    if len(anchors) < 2:
        raise ValueError("A palette needs at least two colour anchors.")

    sampled: list[tuple[float, float, float]] = []
    last = len(anchors) - 1
    for index in range(sample_count):
        position = index / (sample_count - 1)
        scaled = position * last
        lower = min(int(scaled), last - 1)
        fraction = scaled - lower
        if index == sample_count - 1:
            sampled.append(anchors[-1])
            continue
        sampled.append(
            tuple(
                anchors[lower][channel]
                + fraction * (anchors[lower + 1][channel] - anchors[lower][channel])
                for channel in range(3)
            )
        )
    return sampled


def sample_palette(
    palette: Mapping[str, Any],
    *,
    sample_count: int = 64,
) -> list[tuple[float, float, float]]:
    """Sample a registry palette without involving GMT or the source Excel."""

    if sample_count < 3:
        raise ValueError("sample_count must be at least 3")

    if palette.get("cpt_city_discrete") and palette.get("cpt_segments"):
        segments = palette["cpt_segments"]
        low, high = float(segments[0]["z0"]), float(segments[-1]["z1"])
        result = []
        for index in range(sample_count):
            value = low + (high - low) * index / (sample_count - 1)
            segment = next((item for item in segments if value < float(item["z1"])), segments[-1])
            result.append(_hex_to_rgb(segment["color0"]))
        return result

    backend_names = palette.get("backend_names") or {}
    named_candidates = [
        backend_names.get("cmcrameri"),
        backend_names.get("matplotlib"),
        palette.get("palette_id"),
        palette.get("palette_name"),
    ]

    try:
        from cmcrameri import cm
    except ImportError:  # pragma: no cover - app dependency in production
        cm = None

    from matplotlib import colormaps

    for name in named_candidates:
        if not isinstance(name, str) or not name:
            continue
        source = getattr(cm, name, None) if cm is not None else None
        if source is None and name in colormaps:
            source = colormaps[name]
        if source is not None:
            return [
                tuple(float(channel) for channel in source(index / (sample_count - 1))[:3])
                for index in range(sample_count)
            ]

    colors = palette.get("colors")
    if not isinstance(colors, list) or len(colors) < 2:
        raise ValueError(
            f"Palette {palette.get('palette_id')!r} has no usable named backend "
            "or HEX anchors."
        )
    return _interpolate_anchors([_hex_to_rgb(color) for color in colors], sample_count)


def _linear_channel(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _rgb_to_lab(rgb: Sequence[float]) -> tuple[float, float, float]:
    red, green, blue = (_linear_channel(float(channel)) for channel in rgb)
    x = (0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = (0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883

    delta = 6 / 29

    def transform(value: float) -> float:
        if value > delta**3:
            return value ** (1 / 3)
        return value / (3 * delta**2) + 4 / 29

    fx, fy, fz = transform(x), transform(y), transform(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _delta_e(first: Sequence[float], second: Sequence[float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(first, second)))


def _focus_direction(focus: Any) -> str:
    text = str(focus or "neutral").lower()
    if "high" in text or "高" in text:
        return "high"
    if "low" in text or "低" in text:
        return "low"
    return "neutral"


@dataclass(frozen=True)
class PaletteQualityResult:
    palette_id: str
    score: float
    metrics: dict[str, float]
    warnings: list[str]
    blocking_issues: list[str]
    sampled_rgb: list[tuple[float, float, float]]
    sampled_lab: list[tuple[float, float, float]]

    def as_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "palette_id": self.palette_id,
            "score": self.score,
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
            "blocking_issues": list(self.blocking_issues),
        }
        if include_samples:
            result["sampled_rgb"] = [list(color) for color in self.sampled_rgb]
            result["sampled_lab"] = [list(color) for color in self.sampled_lab]
        return result


class PaletteQualityEvaluator:
    """Score visual behaviour with explicit thresholds and no LLM calls."""

    def __init__(self, *, sample_count: int = 64, minimum_score: float = 55.0):
        self.sample_count = sample_count
        self.minimum_score = minimum_score

    def evaluate(self, palette: Mapping[str, Any], focus: Any = "neutral") -> PaletteQualityResult:
        rgb = sample_palette(palette, sample_count=self.sample_count)
        lab = [_rgb_to_lab(color) for color in rgb]
        lightness = [color[0] for color in lab]
        differences = [right - left for left, right in zip(lightness, lightness[1:])]
        meaningful = [difference for difference in differences if abs(difference) >= 0.12]
        increasing = sum(difference > 0 for difference in meaningful)
        decreasing = sum(difference < 0 for difference in meaningful)
        monotonicity = max(increasing, decreasing) / max(len(meaningful), 1)

        steps = [_delta_e(left, right) for left, right in zip(lab, lab[1:])]
        mean_step = sum(steps) / len(steps)
        variance = sum((step - mean_step) ** 2 for step in steps) / len(steps)
        coefficient_variation = math.sqrt(variance) / max(mean_step, 1e-9)
        smoothness = 1.0 - _clip(coefficient_variation / 1.5)

        lightness_span = max(lightness) - min(lightness)
        dark_fraction = sum(value < 12.0 for value in lightness) / len(lightness)
        near_white_fraction = sum(value > 97.0 for value in lightness) / len(lightness)
        endpoint_delta = _delta_e(lab[0], lab[-1])

        direction = _focus_direction(focus)
        if direction == "high":
            focus_difference = lightness[-1] - lightness[0]
        elif direction == "low":
            focus_difference = lightness[0] - lightness[-1]
        else:
            focus_difference = abs(lightness[-1] - lightness[0])
        focus_alignment = _clip((focus_difference + 20.0) / 100.0)

        score = (
            22.0 * _clip(lightness_span / 75.0)
            + 23.0 * monotonicity
            + 18.0 * smoothness
            + 14.0 * _clip(endpoint_delta / 90.0)
            + 18.0 * focus_alignment
            + 5.0
        )
        score -= 18.0 * dark_fraction
        score -= 10.0 * near_white_fraction
        if lightness[0] < 5.0:
            score -= 7.0
        score = round(_clip(score, 0.0, 100.0), 3)

        warnings: list[str] = []
        blocking: list[str] = []
        palette_type = palette.get("palette_type")

        if dark_fraction > 0.12:
            warnings.append("More than 12% of the scale is near-black on a white map background.")
        if lightness[0] < 5.0:
            warnings.append("The low endpoint is effectively black and may dominate large background areas.")
        if near_white_fraction > 0.12:
            warnings.append("More than 12% of the scale is near-white and may disappear into the page.")
        if palette_type == "sequential" and monotonicity < 0.78:
            blocking.append("Sequential palette has strongly non-monotonic lightness.")
        elif palette_type == "sequential" and monotonicity < 0.9:
            warnings.append("Sequential palette has a mildly non-monotonic lightness path.")
        if not palette.get("cpt_city_discrete") and smoothness < 0.45:
            blocking.append("Interpolated colour steps are too uneven for a continuous field.")
        elif not palette.get("cpt_city_discrete") and smoothness < 0.65:
            warnings.append("Interpolated colour steps have uneven perceptual spacing.")
        if lightness_span < 25.0:
            blocking.append("Lightness span is too small to resolve continuous structure.")
        if direction in {"high", "low"} and focus_alignment < 0.45:
            warnings.append(f"Palette direction weakly supports {direction}-focus emphasis.")
        if score < self.minimum_score:
            blocking.append(
                f"Quality score {score:.1f} is below the minimum {self.minimum_score:.1f}."
            )

        metrics = {
            "lightness_min": round(min(lightness), 3),
            "lightness_max": round(max(lightness), 3),
            "lightness_span": round(lightness_span, 3),
            "lightness_monotonicity": round(monotonicity, 3),
            "dark_fraction": round(dark_fraction, 3),
            "near_white_fraction": round(near_white_fraction, 3),
            "step_smoothness": round(smoothness, 3),
            "endpoint_delta_e": round(endpoint_delta, 3),
            "focus_alignment": round(focus_alignment, 3),
        }
        return PaletteQualityResult(
            palette_id=str(palette.get("palette_id", "unknown")),
            score=score,
            metrics=metrics,
            warnings=warnings,
            blocking_issues=list(dict.fromkeys(blocking)),
            sampled_rgb=rgb,
            sampled_lab=lab,
        )


def perceptual_similarity(
    first: PaletteQualityResult,
    second: PaletteQualityResult,
) -> float:
    """Return curve similarity in [0, 1]; 1 means visually near-identical."""

    count = min(len(first.sampled_lab), len(second.sampled_lab))
    if count == 0:
        return 0.0
    mean_distance = sum(
        _delta_e(first.sampled_lab[index], second.sampled_lab[index])
        for index in range(count)
    ) / count
    # A mean CIE76 distance around 35 is already a clearly different curve,
    # while values below roughly 20 usually describe the same visual family.
    # The exponential maps those ranges to an intuitive similarity scale.
    return round(math.exp(-mean_distance / 50.0), 4)
