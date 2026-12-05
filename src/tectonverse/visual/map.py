from pathlib import Path

import pygmt
from pygmt.params import Position


# ============================================================
# Scientific style presets
# ============================================================

STYLE_PRESETS = {
    "default": {
        "projection": "M15c",

        "font_title": "18p,Helvetica-Bold,black",
        "font_label": "11p,Helvetica,black",
        "font_annot": "10p,Helvetica,black",

        "title_offset": "8p",

        "frame_type": "fancy",
        "frame_pen": "0.8p,black",
        "tick_pen": "0.6p,black",

        "shorelines": "0.6p,black",
        "borders": "1/0.4p,gray40",

        "colorbar_width": "10c",
        "colorbar_height": "0.45c",

        "dpi": 300,
    },

    "nature_like": {
        # Slightly more compact map
        "projection": "M14c",

        # More restrained typography
        "font_title": "13p,Helvetica-Bold,black",
        "font_label": "9.5p,Helvetica,black",
        "font_annot": "8.5p,Helvetica,black",

        "title_offset": "5p",

        # Plain frame removes the black-white checkerboard effect
        "frame_type": "plain",
        "frame_pen": "0.6p,black",
        "tick_pen": "0.45p,black",

        # Lighter geographic context
        "shorelines": "0.45p,black",
        "borders": "1/0.3p,gray50",

        # Thinner, more compact colorbar
        "colorbar_width": "8.5c",
        "colorbar_height": "0.28c",

        "dpi": 300,
    },

    "cns_like": {
        "projection": "M14.5c",

        "font_title": "14p,Helvetica-Bold,black",
        "font_label": "10p,Helvetica,black",
        "font_annot": "9p,Helvetica,black",

        "title_offset": "6p",

        "frame_type": "plain",
        "frame_pen": "0.7p,black",
        "tick_pen": "0.5p,black",

        "shorelines": "0.5p,black",
        "borders": "1/0.35p,gray45",

        "colorbar_width": "9c",
        "colorbar_height": "0.32c",

        "dpi": 300,
    },
}


# ============================================================
# Main map plotting function
# ============================================================

def plot_map(
    grid,
    cmap,
    output_path,
    title=None,
    colorbar_label=None,
    region=None,
    style="default",
    high_anomaly_mask=None,
    low_anomaly_mask=None,
):
    """
    Plot a 2D geoscience grid using PyGMT.

    Parameters
    ----------
    grid
        2D xarray.DataArray to plot.

    cmap
        Path to a GMT CPT file.

    output_path
        Output image path.

    title
        Optional map title.

    colorbar_label
        Optional colorbar label.

    region
        [west, east, south, north].
        If None, infer from the grid coordinates.

    style
        Scientific visualization style preset.

        Supported:
        - "default"
        - "nature_like"
        - "cns_like"

    high_anomaly_mask, low_anomaly_mask
        Deprecated compatibility parameters. Statistical extremes are now shown
        only through the continuous color scale, without geometric outlines.
    """

    # ========================================================
    # 1. Output path
    # ========================================================

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # 2. Infer region
    # ========================================================

    if region is None:
        region = [
            float(grid.longitude.min()),
            float(grid.longitude.max()),
            float(grid.latitude.min()),
            float(grid.latitude.max()),
        ]


    # ========================================================
    # 3. Load style preset
    # ========================================================

    preset = STYLE_PRESETS.get(
        style,
        STYLE_PRESETS["default"],
    )


    # ========================================================
    # 4. Create figure
    # ========================================================

    fig = pygmt.Figure()


    # ========================================================
    # 5. Frame definition
    # ========================================================

    frame = [
        "xaf",
        "yaf",
    ]

    if title:
        frame.append(
            f"+t{title}"
        )


    # ========================================================
    # 6. Apply scientific style
    # ========================================================

    with pygmt.config(
        FONT_TITLE=preset["font_title"],
        FONT_LABEL=preset["font_label"],
        FONT_ANNOT_PRIMARY=preset["font_annot"],

        MAP_TITLE_OFFSET=preset["title_offset"],

        MAP_FRAME_TYPE=preset["frame_type"],
        MAP_FRAME_PEN=preset["frame_pen"],
        MAP_TICK_PEN_PRIMARY=preset["tick_pen"],

        FORMAT_GEO_MAP="dddF",
    ):

        # ----------------------------------------------------
        # Basemap
        # ----------------------------------------------------

        fig.basemap(
            region=region,
            projection=preset["projection"],
            frame=frame,
        )


        # ----------------------------------------------------
        # Main scientific grid
        # ----------------------------------------------------

        fig.grdimage(
            grid=grid,
            cmap=str(cmap),
            nan_transparent=True,
            interpolation="b",
        )


        # ----------------------------------------------------
        # Geographic context
        # ----------------------------------------------------

        fig.coast(
            shorelines=preset["shorelines"],
            borders=preset["borders"],
        )


        # ----------------------------------------------------
        # Colorbar
        # ----------------------------------------------------

        # PyGMT's default colorbar anchor is bottom-center *outside* the map.
        # Keeping the colorbar out of the geographic panel avoids obscuring data.
        fig.colorbar(
            cmap=str(cmap),
            position=Position(
                "BC",
                cstype="outside",
                offset=("0c", "0.9c"),
            ),
            length=preset["colorbar_width"],
            width=preset["colorbar_height"],
            orientation="horizontal",
            label=colorbar_label,
            annot=True,
            tick=True,
        )


    # ========================================================
    # 7. Save
    # ========================================================

    fig.savefig(
        str(output_path),
        dpi=preset["dpi"],
    )


    return fig
