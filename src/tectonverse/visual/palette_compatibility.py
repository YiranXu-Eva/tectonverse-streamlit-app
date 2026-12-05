"""Resolve registry palettes into inputs accepted by CPT generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cmcrameri import cm


@dataclass(frozen=True)
class CPTPaletteInput:
    """A named cmcrameri palette or custom color anchors."""

    kind: str
    value: str | Sequence[str]
    description: str


def resolve_cpt_palette(
    palette_record: Mapping[str, Any],
) -> CPTPaletteInput:
    """Return a safe input for ``build_nonuniform_cpt``.

    Registry entries may name a cmcrameri palette or provide custom HEX
    anchors.  Unknown names never fall back silently: valid registry colors
    are used instead, otherwise a clear error is raised.
    """

    palette_id = str(
        palette_record.get(
            "palette_id",
            "unknown",
        )
    )

    if palette_record.get("source", {}).get("type") == "cpt_city":
        colors = palette_record.get("colors")
        if not isinstance(colors, list) or len(colors) < 2:
            raise ValueError(f"CPT palette '{palette_id}' has no sampled colors.")
        return CPTPaletteInput("cpt_city_samples", list(colors),
                               "Full sampled source CPT, with original segments retained in registry.")

    backend_names = palette_record.get(
        "backend_names",
        {},
    )

    named_candidates = [
        backend_names.get("cmcrameri"),
        backend_names.get("matplotlib"),
        palette_id,
        palette_record.get("palette_name"),
    ]

    from matplotlib import colormaps

    for candidate in named_candidates:

        if (
            isinstance(candidate, str)
            and candidate
        ):

            if hasattr(cm, candidate):
                return CPTPaletteInput(
                    kind="cmcrameri_name",
                    value=candidate,
                    description=(
                        "Native cmcrameri palette "
                        f"'{candidate}'."
                    ),
                )

            if candidate in colormaps:
                return CPTPaletteInput(
                    kind="matplotlib_name",
                    value=candidate,
                    description=(
                        "Native Matplotlib palette "
                        f"'{candidate}'."
                    ),
                )

    colors = palette_record.get(
        "colors"
    )

    if (
        isinstance(colors, list)
        and len(colors) >= 2
    ):
        return CPTPaletteInput(
            kind="custom_hex",
            value=list(colors),
            description=(
                "Registry HEX anchors sampled into "
                "the shared non-uniform mapping."
            ),
        )

    raise ValueError(
        f"Palette '{palette_id}' is neither a known cmcrameri "
        "palette nor a valid custom color list."
    )

