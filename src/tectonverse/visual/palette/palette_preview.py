"""Compact comparison previews for final palette candidates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .palette_quality import sample_palette


def build_palette_preview(
    candidates: Sequence[Mapping[str, Any]],
    *,
    palette_records: Mapping[str, Mapping[str, Any]],
    output_path: str | Path,
) -> str:
    """Save labelled gradient strips for rapid visual inspection."""

    import matplotlib.pyplot as plt
    import numpy as np

    if not candidates:
        raise ValueError("At least one candidate is required")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(candidates),
        1,
        figsize=(9.0, 1.45 * len(candidates)),
        squeeze=False,
    )
    for index, candidate in enumerate(candidates):
        axis = axes[index, 0]
        colors = sample_palette(palette_records[candidate["palette_id"]], sample_count=256)
        image = np.asarray(colors, dtype=float)[None, :, :]
        axis.imshow(image, aspect="auto", extent=[0, 1, 0, 1])
        axis.set_yticks([])
        axis.set_xticks([0, 0.5, 1.0])
        axis.set_xticklabels(["low", "middle", "high"], fontsize=8)
        axis.set_title(
            f"Candidate {chr(ord('A') + index)} | {candidate['palette_id']} | "
            f"science {candidate['scientific_score']:.1f} | quality {candidate['quality_score']:.1f}",
            loc="left",
            fontsize=9,
        )
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return str(output.resolve())
