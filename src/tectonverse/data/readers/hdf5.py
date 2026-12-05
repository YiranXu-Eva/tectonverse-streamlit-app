from pathlib import Path

import h5py

from tectonverse.data.core import TectonData


def read_hdf5(file_path: str) -> TectonData:

    path = Path(file_path)

    if not path.exists():

        raise FileNotFoundError(
            f"File does not exist: {file_path}"
        )

    file = h5py.File(
        path,
        "r"
    )

    variables = []

    dimensions = {}

    metadata = {
        "datasets": {}
    }


    def visitor(
        name,
        obj
    ):

        if isinstance(
            obj,
            h5py.Dataset
        ):

            variables.append(
                name
            )

            metadata[
                "datasets"
            ][name] = {

                "shape": obj.shape,

                "dtype": str(
                    obj.dtype
                )
            }


    file.visititems(
        visitor
    )


    tecton_data = TectonData(

        data=file,

        source=str(path),

        format="HDF5",

        data_type="hierarchical",

        variables=variables,

        dimensions=dimensions,

        metadata=metadata,

        history=[
            "Read HDF5 file"
        ]
    )

    return tecton_data
