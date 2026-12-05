from __future__ import annotations

from pathlib import Path
from typing import Sequence
import re

from cmcrameri import cm


def _rgb_to_255(rgb):
    """
    Convert matplotlib-style RGB values in [0, 1]
    to integer RGB values in [0, 255].
    """
    return tuple(
        int(round(channel * 255))
        for channel in rgb[:3]
    )


_HEX_COLOR = re.compile(
    r"^#[0-9A-Fa-f]{6}$"
)


def _parse_custom_color(color):
    """Convert one HEX or RGB color to an integer RGB tuple."""

    if isinstance(color, str):

        if not _HEX_COLOR.fullmatch(color):
            raise ValueError(
                "Custom palette colors must use #RRGGBB format. "
                f"Invalid value: {color!r}"
            )

        return tuple(
            int(
                color[index:index + 2],
                16,
            )
            for index in (1, 3, 5)
        )

    if (
        isinstance(color, Sequence)
        and not isinstance(color, (str, bytes))
        and len(color) == 3
    ):

        channels = tuple(
            int(channel)
            for channel in color
        )

        if not all(
            0 <= channel <= 255
            for channel in channels
        ):
            raise ValueError(
                "Custom RGB channels must be between 0 and 255."
            )

        return channels

    raise TypeError(
        "Custom palette colors must be #RRGGBB strings "
        "or three-channel RGB sequences."
    )


def _sample_custom_palette(
    custom_colors,
    color_positions,
):
    """Linearly sample custom color anchors at normalized positions."""

    anchors = [
        _parse_custom_color(color)
        for color in custom_colors
    ]

    if len(anchors) < 2:
        raise ValueError(
            "A custom palette requires at least two colors."
        )

    last_anchor = len(anchors) - 1
    sampled = []

    for position in color_positions:

        scaled = position * last_anchor
        lower_index = min(
            int(scaled),
            last_anchor - 1,
        )
        upper_index = lower_index + 1
        fraction = scaled - lower_index

        if position >= 1.0:
            sampled.append(
                anchors[-1]
            )
            continue

        lower = anchors[lower_index]
        upper = anchors[upper_index]

        sampled.append(
            tuple(
                int(
                    round(
                        low
                        + fraction
                        * (high - low)
                    )
                )
                for low, high
                in zip(lower, upper)
            )
        )

    return sampled


def build_nonuniform_cpt(
    breakpoints: Sequence[float],
    color_positions: Sequence[float],
    output_path,
    palette: str | Sequence = "batlow",
    preserve_palette_detail: bool = False,
    source_segments: Sequence[dict] | None = None,
):
    """
    Build a non-uniform GMT CPT.

    ``palette`` may be either a cmcrameri palette name or a sequence
    of custom HEX/RGB color anchors.  Custom anchors are sampled at the
    same normalized ``color_positions`` used for named palettes.
    """

    if len(breakpoints) != len(color_positions):
        raise ValueError(
            "breakpoints and color_positions must have the same length."
        )

    if len(breakpoints) < 2:
        raise ValueError(
            "At least two breakpoints are required."
        )

    breakpoints = [
        float(value)
        for value in breakpoints
    ]

    color_positions = [
        float(value)
        for value in color_positions
    ]

    for i in range(len(breakpoints) - 1):
        if breakpoints[i + 1] <= breakpoints[i]:
            raise ValueError(
                "breakpoints must be strictly increasing."
            )

    for position in color_positions:
        if position < 0 or position > 1:
            raise ValueError(
                "color_positions must be between 0 and 1."
            )

    for i in range(len(color_positions) - 1):
        if color_positions[i + 1] <= color_positions[i]:
            raise ValueError(
                "color_positions must be strictly increasing."
            )

    if source_segments is not None:
        if not source_segments:
            raise ValueError("Source CPT has no segments.")
        source_low = float(source_segments[0]["z0"])
        source_high = float(source_segments[-1]["z1"])
        if source_high <= source_low:
            raise ValueError("Source CPT range is invalid.")

        def mapped_value(source_z):
            position = (float(source_z) - source_low) / (source_high - source_low)
            for index in range(len(color_positions) - 1):
                if position <= color_positions[index + 1]:
                    fraction = ((position - color_positions[index]) /
                                (color_positions[index + 1] - color_positions[index]))
                    return breakpoints[index] + fraction * (breakpoints[index + 1] - breakpoints[index])
            return breakpoints[-1]

        lines = ["# COLOR_MODEL = RGB"]
        for segment in source_segments:
            z0, z1 = mapped_value(segment["z0"]), mapped_value(segment["z1"])
            c0, c1 = _parse_custom_color(segment["color0"]), _parse_custom_color(segment["color1"])
            if z1 <= z0:
                raise ValueError("Mapped source CPT segments are not increasing.")
            lines.append(f"{z0:.6f} {' '.join(map(str, c0))} {z1:.6f} {' '.join(map(str, c1))}")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output_path

    if preserve_palette_detail:
        if isinstance(palette, str) or len(palette) < 2:
            raise ValueError("Detailed CPT sampling requires custom color samples.")
        original_breakpoints = breakpoints
        original_positions = color_positions
        color_positions = sorted(set(original_positions) | {
            i / (len(palette) - 1) for i in range(len(palette))
        })
        breakpoints = []
        for position in color_positions:
            for index in range(len(original_positions) - 1):
                if position <= original_positions[index + 1]:
                    fraction = ((position - original_positions[index]) /
                                (original_positions[index + 1] - original_positions[index]))
                    breakpoints.append(original_breakpoints[index] + fraction *
                                       (original_breakpoints[index + 1] - original_breakpoints[index]))
                    break

    if isinstance(palette, str):

        if hasattr(cm, palette):
            source_cmap = getattr(
                cm,
                palette,
            )
        else:
            from matplotlib import colormaps

            try:
                source_cmap = colormaps[
                    palette
                ]
            except KeyError as exc:
                raise ValueError(
                    f"Unknown named palette: {palette}. "
                    "Pass a cmcrameri/Matplotlib name or a custom "
                    "HEX color list."
                ) from exc

        colors = [
            _rgb_to_255(
                source_cmap(position)
            )
            for position in color_positions
        ]

    else:

        colors = _sample_custom_palette(
            custom_colors=palette,
            color_positions=color_positions,
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lines = []

    lines.append("# COLOR_MODEL = RGB")

    for i in range(len(breakpoints) - 1):

        z0 = breakpoints[i]
        z1 = breakpoints[i + 1]

        r0, g0, b0 = colors[i]
        r1, g1, b1 = colors[i + 1]

        line = (
            f"{z0:.6f} "
            f"{r0} {g0} {b0} "
            f"{z1:.6f} "
            f"{r1} {g1} {b1}"
        )

        lines.append(line)

    first_color = colors[0]

    lines.append(
        f"B {first_color[0]} "
        f"{first_color[1]} "
        f"{first_color[2]}"
    )

    last_color = colors[-1]

    lines.append(
        f"F {last_color[0]} "
        f"{last_color[1]} "
        f"{last_color[2]}"
    )

    lines.append("N 128 128 128")

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return str(output_path)
