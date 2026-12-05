from pathlib import Path

import pandas as pd

from tectonverse.data.core import TectonData


def read_csv(file_path: str) -> TectonData:

    path = Path(file_path)

    if not path.exists():

        raise FileNotFoundError(
            f"File does not exist: {file_path}"
        )

    dataframe = pd.read_csv(
        path
    )

    variables = list(
        dataframe.columns
    )

    dimensions = {
        "rows": len(dataframe),
        "columns": len(
            dataframe.columns
        )
    }

    possible_coordinates = [

        "longitude",
        "latitude",
        "lon",
        "lat",
        "depth",
        "time",
        "x",
        "y",
        "z"
    ]

    coordinates = [

        column

        for column
        in dataframe.columns

        if column.lower()
        in possible_coordinates
    ]

    tecton_data = TectonData(

        data=dataframe,

        source=str(path),

        format="CSV",

        data_type="table",

        variables=variables,

        coordinates=coordinates,

        dimensions=dimensions,

        history=[
            "Read CSV file"
        ]
    )

    return tecton_data
