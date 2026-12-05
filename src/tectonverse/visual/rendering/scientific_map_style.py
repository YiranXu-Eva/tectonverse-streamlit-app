"""Immutable rendering configuration for scientific candidate figures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RenderingConfig:
    """Shared presentation settings that must not alter scientific results."""

    name: str = "scientific_paper_v03"
    resampling: str = "linear"
    resampling_factor: int = 4
    projection: str = "M13.6c"
    figure_width_cm: float = 13.6
    coastline_pen: str = "0.32p,gray10"
    border_pen: str = "1/0.24p,gray25"
    coastline_halo_pen: str = "0.70p,white"
    border_halo_pen: str = "1/0.55p,white"
    contours: bool = True
    contour_target_count: int = 7
    frame_pen: str = "0.45p,gray30"
    tick_pen: str = "0.32p,gray35"
    title_font: str = "11p,Helvetica-Bold,gray10"
    label_font: str = "8.5p,Helvetica,gray15"
    annotation_font: str = "7.5p,Helvetica,gray20"
    title_offset: str = "4p"
    longitude_annotation_interval: float = 5.0
    latitude_annotation_interval: float = 5.0
    colorbar_width: str = "9.6c"
    colorbar_height: str = "0.20c"
    colorbar_offset: tuple[str, str] = ("0c", "0.55c")
    colorbar_annotation_font: str = "6.6p,Helvetica,gray20"
    colorbar_label_font: str = "8.2p,Helvetica,gray15"
    grdimage_interpolation: str = "b"
    dpi: int = 300
    crop: bool = True
    anti_alias: bool = True

    def __post_init__(self) -> None:
        if self.resampling not in {"none", "linear"}:
            raise ValueError("Rendering resampling must be 'none' or 'linear'.")
        if not isinstance(self.resampling_factor, int) or self.resampling_factor < 1:
            raise ValueError("resampling_factor must be a positive integer.")
        if self.resampling == "none" and self.resampling_factor != 1:
            raise ValueError("resampling='none' requires resampling_factor=1.")
        if type(self.contours) is not bool:
            raise ValueError("contours must be a boolean.")
        if type(self.contour_target_count) is not int or not 4 <= self.contour_target_count <= 12:
            raise ValueError("contour_target_count must be between 4 and 12.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["colorbar_offset"] = list(self.colorbar_offset)
        return payload


SCIENTIFIC_PAPER_STYLE_V03 = RenderingConfig()
