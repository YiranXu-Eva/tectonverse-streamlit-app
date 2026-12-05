from pathlib import Path

import xarray as xr

from tectonverse.data.core import TectonData


def read_netcdf(file_path: str) -> TectonData:
    """
    Read a NetCDF file and convert it into TectonData.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"File does not exist: {file_path}"
        )

    dataset = xr.open_dataset(
        path
    )

    variables = list(
        dataset.data_vars
    )

    coordinates = list(
        dataset.coords
    )

    dimensions = {
        name: int(size)
        for name, size
        in dataset.sizes.items()
    }

    units = {}

    for variable in variables:

        unit = dataset[
            variable
        ].attrs.get(
            "units"
        )

        if unit is not None:

            units[
                variable
            ] = unit

    metadata = dict(
        dataset.attrs
    )

    tecton_data = TectonData(

        data=dataset,

        source=str(path),

        format="NetCDF",

        data_type="grid",

        variables=variables,

        coordinates=coordinates,

        dimensions=dimensions,

        units=units,

        metadata=metadata,

        history=[
            "Read NetCDF file"
        ]
    )

    return tecton_data
