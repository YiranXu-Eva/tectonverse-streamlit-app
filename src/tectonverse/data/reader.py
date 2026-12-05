from pathlib import Path

from tectonverse.data.readers.netcdf import (
    read_netcdf
)

def read(file_path: str):

    path = Path(file_path)

    extension = path.suffix.lower()


    if extension in [
        ".nc",
        ".netcdf"
    ]:

        return read_netcdf(
            file_path
        )


    elif extension == ".csv":
        from tectonverse.data.readers.csv import read_csv

        return read_csv(
            file_path
        )


    elif extension in [
        ".h5",
        ".hdf5"
    ]:
        from tectonverse.data.readers.hdf5 import read_hdf5

        return read_hdf5(
            file_path
        )


    elif extension in [
        ".vtk",
        ".vti",
        ".vtu"
    ]:
        from tectonverse.data.readers.vtk import read_vtk

        return read_vtk(
            file_path
        )


    raise ValueError(

        "Unsupported file format: "
        f"{extension}"
    )
