from pathlib import Path

import pyvista as pv

from tectonverse.data.core import TectonData


def read_vtk(file_path: str) -> TectonData:

    path = Path(file_path)

    if not path.exists():

        raise FileNotFoundError(
            f"File does not exist: {file_path}"
        )

    dataset = pv.read(
        path
    )

    variables = list(
        dataset.array_names
    )

    dimensions = {

        "points": dataset.n_points,

        "cells": dataset.n_cells
    }

    metadata = {

        "bounds": list(
            dataset.bounds
        ),

        "dataset_type":
            dataset.__class__.__name__
    }


    tecton_data = TectonData(

        data=dataset,

        source=str(path),

        format="VTK",

        data_type="mesh",

        variables=variables,

        dimensions=dimensions,

        metadata=metadata,

        history=[
            "Read VTK file"
        ]
    )

    return tecton_data
