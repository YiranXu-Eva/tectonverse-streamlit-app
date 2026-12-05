import numpy as np


def profile_data(data, variable_name=None, unit=None):
    values = np.asarray(data.values if hasattr(data, "values") else data)

    valid_values = values[np.isfinite(values)]

    if valid_values.size == 0:
        raise ValueError("Data contains no valid numeric values.")

    data_min = float(np.min(valid_values))
    data_max = float(np.max(valid_values))
    data_mean = float(np.mean(valid_values))
    data_std = float(np.std(valid_values))

    unique_count = len(np.unique(valid_values))

    if np.issubdtype(valid_values.dtype, np.integer) and unique_count <= 20:
        data_kind = "categorical"
    else:
        data_kind = "continuous"

    crosses_zero = data_min < 0 < data_max

    return {
        "variable": variable_name,
        "unit": unit,
        "data_kind": data_kind,
        "min": data_min,
        "max": data_max,
        "mean": data_mean,
        "std": data_std,
        "crosses_zero": crosses_zero,
        "unique_count": unique_count,
    }
