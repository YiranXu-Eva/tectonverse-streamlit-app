def recommend_palette(profile):
    variable = (profile.get("variable") or "").lower()
    data_kind = profile["data_kind"]
    crosses_zero = profile["crosses_zero"]

    if data_kind == "categorical":
        palette_type = "categorical"

        candidates = [
            "categorical_soft",
            "categorical_nature",
            "categorical_colorblind",
        ]

        reason = (
            "The data contain a limited number of discrete classes, "
            "so a categorical palette is recommended."
        )

    elif crosses_zero:
        palette_type = "diverging"

        candidates = [
            "cns_blue_red",
            "cns_cool_warm",
            "vik",
        ]

        reason = (
            "The data are continuous and cross zero. "
            "A diverging palette can emphasize positive and negative values "
            "around a meaningful center."
        )

    else:
        palette_type = "sequential"

        if "temperature" in variable:
            candidates = [
                "cns_warm",
                "cns_cool",
                "batlow",
            ]
        else:
            candidates = [
                "cns_cool",
                "cns_warm",
                "batlow",
            ]

        reason = (
            "The data are continuous and do not cross a meaningful central zero, "
            "so a sequential palette is recommended."
        )

    return {
        "palette_type": palette_type,
        "candidates": candidates,
        "reason": reason,
        "data_basis": {
            "variable": profile.get("variable"),
            "data_kind": data_kind,
            "crosses_zero": crosses_zero,
            "min": profile.get("min"),
            "max": profile.get("max"),
            "unique_count": profile.get("unique_count"),
        },
        "educational_note": (
            "Sequential palettes encode an ordered low-to-high progression; "
            "diverging palettes emphasize departures around a meaningful center; "
            "categorical palettes distinguish discrete classes."
        ),
    }
