from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class TectonData:
    """
    Unified data container used inside TectonVerse.

    The underlying data object may be:
    - xarray.Dataset / DataArray
    - pandas.DataFrame
    - PyVista DataSet
    - other scientific data objects
    """

    data: Any

    source: str

    format: str

    data_type: str = "unknown"

    variables: List[str] = field(default_factory=list)

    coordinates: List[str] = field(default_factory=list)

    dimensions: Dict[str, int] = field(default_factory=dict)

    units: Dict[str, str] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

    history: List[str] = field(default_factory=list)


    def add_history(self, operation: str):
        """
        Record one processing operation.
        """

        self.history.append(operation)


    def summary(self):
        """
        Print a human-readable summary of the data.
        """

        print("=" * 50)

        print("TectonData Summary")

        print("=" * 50)

        print(f"Source: {self.source}")

        print(f"Format: {self.format}")

        print(f"Data type: {self.data_type}")

        print()

        print("Dimensions:")

        if self.dimensions:

            for name, size in self.dimensions.items():
                print(f"  {name}: {size}")

        else:
            print("  None")

        print()

        print("Variables:")

        if self.variables:

            for variable in self.variables:
                print(f"  {variable}")

        else:
            print("  None")

        print()

        print("Coordinates:")

        if self.coordinates:

            for coordinate in self.coordinates:
                print(f"  {coordinate}")

        else:
            print("  None")

        print()

        print("Units:")

        if self.units:

            for variable, unit in self.units.items():
                print(f"  {variable}: {unit}")

        else:
            print("  None")

        print()

        print("History:")

        if self.history:

            for operation in self.history:
                print(f"  - {operation}")

        else:
            print("  No processing history")

        print("=" * 50)
