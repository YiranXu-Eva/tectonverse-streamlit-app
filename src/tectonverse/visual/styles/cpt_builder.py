from pathlib import Path

import numpy as np


def hex_to_rgb(hex_color):
    """
    Convert HEX color to RGB.
    Example:
    #0D2C84 -> (13, 44, 132)
    """

    hex_color = hex_color.lstrip("#")

    return tuple(
        int(hex_color[i:i + 2], 16)
        for i in (0, 2, 4)
    )


def build_cpt(
    colors,
    vmin,
    vmax,
    output_path
):
    """
    Build a GMT CPT file dynamically
    according to the actual data range.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 给 N 个颜色生成 N 个数值位置
    values = np.linspace(
        vmin,
        vmax,
        len(colors)
    )

    rgb_colors = [
        hex_to_rgb(color)
        for color in colors
    ]

    with open(
        output_path,
        "w"
    ) as file:

        file.write(
            "# COLOR_MODEL = RGB\n"
        )

        # 每两个颜色组成一个 CPT 区间
        for i in range(
            len(colors) - 1
        ):

            start_value = values[i]
            end_value = values[i + 1]

            r1, g1, b1 = rgb_colors[i]
            r2, g2, b2 = rgb_colors[i + 1]

            file.write(
                f"{start_value:.6f} "
                f"{r1} {g1} {b1} "
                f"{end_value:.6f} "
                f"{r2} {g2} {b2}\n"
            )

        # 超出范围时沿用端点颜色，
        # 不再使用黑色和白色
        first_rgb = rgb_colors[0]
        last_rgb = rgb_colors[-1]

        file.write(
            f"B {first_rgb[0]} "
            f"{first_rgb[1]} "
            f"{first_rgb[2]}\n"
        )

        file.write(
            f"F {last_rgb[0]} "
            f"{last_rgb[1]} "
            f"{last_rgb[2]}\n"
        )

        # NaN 用浅灰
        file.write(
            "N 240 240 240\n"
        )

    return str(output_path)
