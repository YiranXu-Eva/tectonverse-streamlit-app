"""Rendering-only grid preparation and publication-style PyGMT output.

Nothing in this module participates in profiling, anomaly detection, palette
selection, or range optimization.  The render grid is an ephemeral display
product derived from an unchanged analysis grid.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from .scientific_map_style import RenderingConfig, SCIENTIFIC_PAPER_STYLE_V03


@dataclass(frozen=True)
class RenderGridResult:
    grid: Any
    analysis_shape: tuple[int, int]
    render_shape: tuple[int, int]
    method: str
    factor: int
    longitude_name: str
    latitude_name: str

    def provenance(self) -> dict[str, Any]:
        return {
            "analysis_grid": "original data",
            "render_grid": "visualization only",
            "analysis_shape": list(self.analysis_shape),
            "render_shape": list(self.render_shape),
            "resampling": self.method,
            "resampling_factor": self.factor,
            "scientific_values_modified": False,
            "used_for_analysis": False,
        }


def _coordinate_name(grid: Any, candidates: Sequence[str]) -> str:
    for name in candidates:
        if name in grid.coords:
            return name
    raise ValueError(
        f"Required map coordinate not found. Tried {list(candidates)}; "
        f"available coordinates are {list(grid.coords)}."
    )


def _regular_target(values: np.ndarray, factor: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Rendering coordinates must be one-dimensional.")
    differences = np.diff(values)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError("Rendering coordinates must be strictly monotonic.")
    count = (len(values) - 1) * factor + 1
    return np.linspace(float(values[0]), float(values[-1]), count)


def _interp_line(
    source_coordinate: np.ndarray,
    source_values: np.ndarray,
    target_coordinate: np.ndarray,
) -> np.ndarray:
    """NumPy-only linear interpolation that preserves missing-data gaps."""

    coordinate = np.asarray(source_coordinate, dtype=float)
    values = np.asarray(source_values, dtype=float)
    target = np.asarray(target_coordinate, dtype=float)
    if coordinate[0] > coordinate[-1]:
        coordinate = coordinate[::-1]
        values = values[::-1]

    finite = np.isfinite(values)
    if not finite.any():
        return np.full(target.shape, np.nan, dtype=float)
    if finite.sum() == 1:
        result = np.full(target.shape, np.nan, dtype=float)
        result[np.isclose(target, coordinate[finite][0])] = values[finite][0]
        return result

    filled = np.where(finite, values, 0.0)
    interpolated = np.interp(target, coordinate, filled)
    validity = np.interp(target, coordinate, finite.astype(float))
    interpolated[validity < 1.0 - 1e-12] = np.nan
    return interpolated


def _bilinear_resample(
    analysis_grid: Any,
    *,
    longitude: str,
    latitude: str,
    new_longitude: np.ndarray,
    new_latitude: np.ndarray,
) -> Any:
    """Separable linear resampling without SciPy or smoothing kernels."""

    import xarray as xr

    ordered = analysis_grid.transpose(latitude, longitude)
    source = np.asarray(ordered.values, dtype=float)
    source_longitude = np.asarray(ordered[longitude].values, dtype=float)
    source_latitude = np.asarray(ordered[latitude].values, dtype=float)

    along_longitude = np.vstack(
        [
            _interp_line(source_longitude, row, new_longitude)
            for row in source
        ]
    )
    resampled = np.column_stack(
        [
            _interp_line(source_latitude, along_longitude[:, column], new_latitude)
            for column in range(along_longitude.shape[1])
        ]
    )

    render_grid = xr.DataArray(
        resampled,
        coords={
            latitude: new_latitude,
            longitude: new_longitude,
        },
        dims=(latitude, longitude),
        name=analysis_grid.name,
        attrs=dict(analysis_grid.attrs),
    )
    scalar_coordinates = {
        name: coordinate
        for name, coordinate in analysis_grid.coords.items()
        if name not in {latitude, longitude} and coordinate.ndim == 0
    }
    if scalar_coordinates:
        render_grid = render_grid.assign_coords(scalar_coordinates)
    return render_grid.transpose(*analysis_grid.dims)


def _prepare_display_grid(render_grid: Any) -> Any:
    """Extend an explicitly ocean-only field beneath the land overlay.

    The source and analysis grids keep their NaNs.  This temporary display
    grid prevents coarse land-mask pixels from showing beside the finer GMT
    coastline.  Other fields retain their original missing-data boundaries.
    """

    if render_grid.attrs.get("tectonverse_surface_type") != "ocean":
        return render_grid

    import xarray as xr

    values = np.asarray(render_grid.values, dtype=float).copy()
    if np.isfinite(values).all():
        return render_grid

    # Interpolate only from observed sea pixels. np.interp uses the nearest
    # endpoint outside each row/column, so filled values stay within the
    # original range. The land polygons will cover these display-only values.
    for row in values:
        valid = np.flatnonzero(np.isfinite(row))
        if valid.size:
            row[:] = np.interp(np.arange(row.size), valid, row[valid])
    for column in values.T:
        valid = np.flatnonzero(np.isfinite(column))
        if valid.size:
            column[:] = np.interp(np.arange(column.size), valid, column[valid])

    if not np.isfinite(values).all():
        raise ValueError("Ocean display grid has no finite values to fill missing land pixels.")
    return xr.DataArray(
        values,
        coords=render_grid.coords,
        dims=render_grid.dims,
        name=render_grid.name,
        attrs=dict(render_grid.attrs),
    )


def _contour_plan(analysis_grid: Any, target_count: int = 7) -> dict[str, Any] | None:
    """Choose reproducible, evenly spaced contour values in the data's units.

    The 2nd–98th percentile window keeps isolated outliers from forcing an
    unhelpfully wide interval. Contours still come from the original grid;
    this function never smooths or changes the data.
    """

    values = np.asarray(analysis_grid.values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 9 or np.unique(finite).size <= 8:
        return None
    low, high = (float(value) for value in np.percentile(finite, [2, 98]))
    if not np.isfinite([low, high]).all() or low >= high:
        return None

    raw_step = (high - low) / target_count
    magnitude = 10 ** np.floor(np.log10(raw_step))
    choices = [
        float(base * magnitude * 10 ** exponent)
        for exponent in (-1, 0, 1)
        for base in (1, 2, 2.5, 5)
    ]

    def levels_for(step: float) -> list[float]:
        first = int(np.ceil(low / step - 1e-9))
        last = int(np.floor(high / step + 1e-9))
        return [float(np.round(index * step, 10)) for index in range(first, last + 1)]

    candidates = [(step, levels_for(step)) for step in choices]
    step, levels = min(
        candidates,
        key=lambda item: (
            not 4 <= len(item[1]) <= 12,
            abs(len(item[1]) - target_count),
            -item[0],
        ),
    )
    if not levels or len(levels) > 20:
        return None

    zero = bool(float(finite.min()) < 0 < float(finite.max()))
    major_step = 2 * step
    major = [
        value for value in levels
        if abs(value) > step * 1e-8
        and np.isclose(value / major_step, round(value / major_step), atol=1e-8)
    ]
    minor = [value for value in levels if value not in major and abs(value) > step * 1e-8]
    return {
        "source": "original analysis grid",
        "interval": step,
        "robust_window": [low, high],
        "minor_levels": minor,
        "annotated_levels": major,
        "zero_contour": zero,
        "units": analysis_grid.attrs.get("units") or analysis_grid.attrs.get("unit"),
    }


class RenderOptimizer:
    """Prepare a safe display grid and render all candidates consistently."""

    def __init__(self, config: RenderingConfig | None = None):
        self.config = config or SCIENTIFIC_PAPER_STYLE_V03

    def prepare_render_grid(self, analysis_grid: Any) -> RenderGridResult:
        """Create a rendering-only grid without mutating ``analysis_grid``.

        Linear interpolation is deliberately used instead of cubic splines or
        smoothing filters.  For finite source cells it cannot overshoot the
        local source range and therefore does not invent new extrema.
        """

        if getattr(analysis_grid, "ndim", None) != 2:
            raise ValueError("Rendering quality optimization requires a 2D DataArray.")

        longitude = _coordinate_name(analysis_grid, ("longitude", "lon", "x"))
        latitude = _coordinate_name(analysis_grid, ("latitude", "lat", "y"))
        analysis_shape = tuple(int(size) for size in analysis_grid.shape)

        if self.config.resampling == "none" or self.config.resampling_factor == 1:
            render_grid = analysis_grid.copy(deep=True)
            method = "none"
            factor = 1
        else:
            factor = self.config.resampling_factor
            new_longitude = _regular_target(analysis_grid[longitude].values, factor)
            new_latitude = _regular_target(analysis_grid[latitude].values, factor)
            render_grid = _bilinear_resample(
                analysis_grid,
                longitude=longitude,
                latitude=latitude,
                new_longitude=new_longitude,
                new_latitude=new_latitude,
            )
            method = "linear"

        render_grid = render_grid.copy(deep=False)
        render_grid.attrs = dict(analysis_grid.attrs)
        render_grid.attrs.update(
            {
                "tectonverse_grid_role": "render_grid",
                "tectonverse_rendering_only": True,
                "tectonverse_analysis_grid_unchanged": True,
                "tectonverse_resampling": method,
                "tectonverse_resampling_factor": factor,
                "tectonverse_source_shape": "x".join(str(value) for value in analysis_shape),
            }
        )

        finite_source = np.asarray(analysis_grid.values, dtype=float)
        finite_render = np.asarray(render_grid.values, dtype=float)
        source_min = float(np.nanmin(finite_source))
        source_max = float(np.nanmax(finite_source))
        render_min = float(np.nanmin(finite_render))
        render_max = float(np.nanmax(finite_render))
        tolerance = max(abs(source_min), abs(source_max), 1.0) * 1e-10
        if render_min < source_min - tolerance or render_max > source_max + tolerance:
            raise RuntimeError(
                "Rendering interpolation produced values outside the source range; "
                "the render grid was rejected."
            )

        return RenderGridResult(
            grid=render_grid,
            analysis_shape=analysis_shape,
            render_shape=tuple(int(size) for size in render_grid.shape),
            method=method,
            factor=factor,
            longitude_name=longitude,
            latitude_name=latitude,
        )

    def prepare_colorbar_cpt(
        self,
        source_path: str | Path,
        output_path: str | Path,
        annotation_values: Sequence[float] | None = None,
    ) -> str:
        """Copy a CPT and flag a readable set of real values for annotation.

        The numeric boundaries and colours are copied verbatim.  Only GMT's
        ``L``/``B`` annotation flags change.  Detailed CPTs may contain hundreds
        of colour segments, so only up to five labels are shown.
        """

        source = Path(source_path)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        lines = source.read_text(encoding="utf-8").splitlines()
        segment_indexes = [
            index
            for index, line in enumerate(lines)
            if line.strip()
            and not line.lstrip().startswith("#")
            and line.split()[0] not in {"B", "F", "N"}
        ]
        if not segment_indexes:
            raise ValueError(f"CPT contains no colour segments: {source}")

        last_segment = segment_indexes[-1]
        starts = [float(lines[index].split()[0]) for index in segment_indexes]
        maximum = float(lines[last_segment].split()[4])
        if annotation_values is None:
            targets = np.linspace(starts[0], maximum, min(5, len(starts) + 1))
        else:
            interior = sorted({float(value) for value in annotation_values
                               if starts[0] < float(value) < maximum})
            if len(interior) > 3:
                interior = [interior[index] for index in np.linspace(0, len(interior) - 1, 3, dtype=int)]
            targets = [starts[0], *interior, maximum]
        annotation_indexes = {segment_indexes[int(np.argmin(np.abs(np.asarray(starts) - value)))]
                              for value in targets if value < maximum}
        annotation_indexes.add(segment_indexes[0])
        rendered: list[str] = []
        for index, line in enumerate(lines):
            if index not in segment_indexes:
                rendered.append(line)
                continue
            parts = line.split()
            if len(parts) < 8:
                raise ValueError(f"Unsupported CPT segment: {line!r}")
            flag = "B" if index == last_segment else "L" if index in annotation_indexes else None
            rendered.append(" ".join(parts[:8] + ([flag] if flag else [])))

        output.write_text("\n".join(rendered) + "\n", encoding="utf-8")
        return str(output.resolve())

    def render_map(
        self,
        *,
        render_grid: Any,
        analysis_grid: Any | None = None,
        cmap: str | Path,
        output_path: str | Path,
        title: str,
        colorbar_label: str,
        region: Sequence[float] | None = None,
    ) -> Any:
        """Render one candidate using the shared publication configuration."""

        import pygmt
        from pygmt.params import Position

        config = self.config
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        longitude = _coordinate_name(render_grid, ("longitude", "lon", "x"))
        latitude = _coordinate_name(render_grid, ("latitude", "lat", "y"))
        if region is None:
            region = [
                float(render_grid[longitude].min()),
                float(render_grid[longitude].max()),
                float(render_grid[latitude].min()),
                float(render_grid[latitude].max()),
            ]

        frame = [
            f"xaf{config.longitude_annotation_interval:g}",
            f"yaf{config.latitude_annotation_interval:g}",
        ]
        if title:
            frame.append(f"+t{title}")

        figure = pygmt.Figure()
        display_grid = _prepare_display_grid(render_grid)
        contour_grid = analysis_grid if analysis_grid is not None else render_grid
        contour_plan = (
            _contour_plan(contour_grid, config.contour_target_count)
            if config.contours else None
        )
        with pygmt.config(
            FONT_TITLE=config.title_font,
            FONT_LABEL=config.label_font,
            FONT_ANNOT_PRIMARY=config.annotation_font,
            MAP_TITLE_OFFSET=config.title_offset,
            MAP_FRAME_TYPE="plain",
            MAP_FRAME_PEN=config.frame_pen,
            MAP_TICK_PEN_PRIMARY=config.tick_pen,
            MAP_TICK_LENGTH_PRIMARY="3p/1.5p",
            FORMAT_GEO_MAP="dddF",
        ):
            figure.basemap(region=region, projection=config.projection, frame=frame)
            if (
                render_grid.attrs.get("tectonverse_surface_type") != "ocean"
                and not np.isfinite(np.asarray(render_grid.values, dtype=float)).all()
            ):
                # Gray is an explicit no-data background, not a field value.
                # The raster remains transparent at its original NaNs.
                west, east, south, north = region
                figure.plot(
                    x=[west, east, east, west, west],
                    y=[south, south, north, north, south],
                    fill="gray90",
                    pen="0p,gray90",
                )
            figure.grdimage(
                grid=display_grid,
                cmap=str(cmap),
                nan_transparent=True,
                interpolation=config.grdimage_interpolation,
            )
            if contour_plan is not None:
                # An explicit GMT level file preserves the robust-window
                # selection and marks only every other contour for labels.
                # A numeric -A interval does not label levels supplied as a
                # Python list, so the A/C flags are necessary here.
                with tempfile.TemporaryDirectory(prefix="tectonverse_contours_") as directory:
                    level_file = Path(directory) / "levels.txt"
                    level_file.write_text(
                        "".join(
                            f"{value:g} {'A' if value in contour_plan['annotated_levels'] else 'C'}\n"
                            for value in sorted(
                                contour_plan["minor_levels"] + contour_plan["annotated_levels"]
                            )
                        ),
                        encoding="utf-8",
                    )
                    if level_file.stat().st_size:
                        figure.grdcontour(
                            grid=contour_grid,
                            levels=str(level_file),
                            annotation=(
                                "+f6p,Helvetica,black+gwhite"
                                if contour_plan["annotated_levels"] else "n"
                            ),
                            label_placement="d12c",
                            pen=["a0.27p,gray10", "c0.18p,gray15"],
                            cut=10,
                        )
                if contour_plan["zero_contour"]:
                    figure.grdcontour(
                        grid=contour_grid, levels=[0.0], annotation="n",
                        pen="0.60p,white", cut=10,
                    )
                    with tempfile.TemporaryDirectory(prefix="tectonverse_zero_") as directory:
                        zero_file = Path(directory) / "zero.txt"
                        zero_file.write_text("0 A\n", encoding="utf-8")
                        figure.grdcontour(
                            grid=contour_grid,
                            levels=str(zero_file),
                            annotation="+f6p,Helvetica,black+gwhite",
                            label_placement="d12c",
                            pen="0.30p,gray10",
                            cut=10,
                        )

            coast_halo = {
                "shorelines": config.coastline_halo_pen,
                "borders": config.border_halo_pen,
            }
            if render_grid.attrs.get("tectonverse_surface_type") == "ocean":
                coast_halo["land"] = "white"
                coast_halo["lakes"] = "white"
            figure.coast(**coast_halo)
            figure.coast(
                shorelines=config.coastline_pen,
                borders=config.border_pen,
            )
            with pygmt.config(
                FONT_ANNOT_PRIMARY=config.colorbar_annotation_font,
                FONT_LABEL=config.colorbar_label_font,
                MAP_FRAME_PEN="0.35p,gray35",
                MAP_TICK_PEN_PRIMARY="0.28p,gray40",
                MAP_TICK_LENGTH_PRIMARY="2.2p/1.1p",
            ):
                # GMT's CPT-boundary annotations crowd detailed imported ramps.
                # A numeric axis keeps the complete CPT while labeling only
                # a few round values, including zero for signed ranges.
                cpt_rows = [line.split() for line in Path(cmap).read_text(encoding="utf-8").splitlines()
                            if line.strip() and not line.lstrip().startswith("#")
                            and line.split()[0] not in {"B", "F", "N"}]
                span = float(cpt_rows[-1][4]) - float(cpt_rows[0][0])
                raw_step = span / 4
                scale = 10 ** np.floor(np.log10(raw_step))
                annotation_step = min((1, 2, 5, 10), key=lambda value: abs(value * scale - raw_step)) * scale
                decimals = max(0, int(-np.floor(np.log10(annotation_step))))
                with pygmt.config(FORMAT_FLOAT_MAP=f"%.{decimals}f"):
                    figure.colorbar(
                        cmap=str(cmap),
                        position=Position(
                            "BC",
                            cstype="outside",
                            offset=config.colorbar_offset,
                        ),
                        length=config.colorbar_width,
                        width=config.colorbar_height,
                        orientation="horizontal",
                        dpi=config.dpi,
                        frame=f"xa{annotation_step:g}+l{colorbar_label}",
                    )

        figure.savefig(
            str(output),
            dpi=config.dpi,
            crop=config.crop,
            anti_alias=config.anti_alias,
        )
        return figure

    def configuration_payload(
        self,
        grid_result: RenderGridResult,
        analysis_grid: Any | None = None,
    ) -> dict[str, Any]:
        longitude = grid_result.grid[grid_result.longitude_name]
        latitude = grid_result.grid[grid_result.latitude_name]
        return {
            "schema_version": "0.3",
            "responsibility": "rendering only",
            "configuration": self.config.to_dict(),
            "grid_provenance": grid_result.provenance(),
            "shared_region": [
                float(longitude.min()),
                float(longitude.max()),
                float(latitude.min()),
                float(latitude.max()),
            ],
            "colorbar_semantics": {
                "width_scaling": "proportional to actual numeric intervals",
                "annotations": "up to five real CPT values",
                "equal_size_segments": False,
            },
            "contours": (
                _contour_plan(analysis_grid, self.config.contour_target_count)
                if self.config.contours and analysis_grid is not None else None
            ),
        }

    def write_configuration(
        self,
        grid_result: RenderGridResult,
        output_path: str | Path,
        analysis_grid: Any | None = None,
    ) -> str:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.configuration_payload(grid_result, analysis_grid), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return str(output.resolve())


def create_before_after_comparison(
    before_path: str | Path,
    after_path: str | Path,
    output_path: str | Path,
) -> str:
    """Create a labelled side-by-side rendering comparison."""

    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    before = mpimg.imread(before_path)
    after = mpimg.imread(after_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 7.2), facecolor="white")
    for axis, image, title in (
        (axes[0], before, "Before | original rendering"),
        (axes[1], after, "After | Rendering Quality v0.3"),
    ):
        axis.imshow(image)
        axis.set_title(title, fontsize=10, fontweight="semibold", pad=8)
        axis.axis("off")
    figure.tight_layout(pad=1.0, w_pad=1.2)
    figure.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return str(output.resolve())
