"""Curated, source-traceable datasets for the reviewer-facing app."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "sample_data" / "real_examples"


@dataclass(frozen=True)
class RealDemo:
    id: str
    family: str
    label: str
    filename: str
    variable: str
    depth_km: float
    focus: str
    request: str
    description: str
    source: str
    source_url: str

    @property
    def path(self) -> Path:
        return DATA_DIR / self.filename


REAL_DEMOS = (
    RealDemo(
        "noaa_sst", "Temperature", "Sea-surface temperature · Northwest Pacific",
        "01_NOAA_NW_Pacific_temperature_2023-06-15.nc", "temperature", 0,
        "high_temperature_anomaly",
        "Map sea-surface temperature in the Northwest Pacific on 15 June 2023. Emphasize warm-water structure and compare three publication-ready color palettes.",
        "Absolute sea-surface temperature (°C); an observationally blended gridded analysis.",
        "NOAA OISST v2.1 · 15 Jun 2023",
        "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202306/oisst-avhrr-v02r01.20230615.nc",
    ),
    RealDemo(
        "noaa_anomaly", "Temperature", "Sea-surface temperature anomaly · Northwest Pacific",
        "02_NOAA_NW_Pacific_temperature_anomaly_2023-06-15.nc", "temperature_anomaly", 0,
        "both_anomalies",
        "Map NOAA sea-surface temperature anomaly on 15 June 2023. Show positive and negative departures around zero and compare three scientifically suitable diverging palettes.",
        "NOAA's supplied anomaly field (°C) relative to its 1971–2000 climatology.",
        "NOAA OISST v2.1 · 15 Jun 2023",
        "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202306/oisst-avhrr-v02r01.20230615.nc",
    ),
    RealDemo(
        "noaa_japan", "Temperature", "Warm anomaly east of Japan · focused view",
        "05_NOAA_Japan_hotspot_temperature_anomaly_2023-06-15.nc", "temperature_anomaly", 0,
        "high_temperature_anomaly",
        "Map sea-surface temperature anomaly east of Japan on 15 June 2023. Highlight the coherent positive anomaly while retaining the signed reference scale.",
        "Focused excerpt of NOAA's supplied anomaly field (°C), showing a coherent warm region.",
        "NOAA OISST v2.1 · 15 Jun 2023",
        "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202306/oisst-avhrr-v02r01.20230615.nc",
    ),
    RealDemo(
        "earthscope_vsv", "Seismic velocity", "S-wave velocity · East Asia · 100 km",
        "03_EarthScope_FWEA18_East_Asia_Vsv_100km.nc", "velocity", 100,
        "low_values",
        "Map vertical S-wave velocity at 100 km depth in East Asia. Emphasize low-velocity regions and compare three publication-ready continuous palettes.",
        "Absolute vertical S-wave velocity (km/s) from an observation-constrained tomography model.",
        "EarthScope EMC FWEA18 · Tao et al. (2018)",
        "https://data.earthscope.org/archive/seismology/products/emc/netcdf/FWEA18_kmps.r0.0-n4c.nc",
    ),
    RealDemo(
        "earthscope_dvs", "Seismic velocity", "S-wave velocity perturbation · Asia · 110 km",
        "04_EarthScope_ASIA2024_Asia_dVs_110km.nc", "velocity_anomaly", 110,
        "both_anomalies",
        "Map signed S-wave velocity perturbation at 110 km depth across Asia. Show positive and negative departures around zero with three diverging palettes.",
        "Signed S-wave speed perturbation (%), relative to the published model reference; not absolute speed.",
        "EarthScope EMC ASIA2024 · Dou et al. (2024)",
        "https://data.earthscope.org/archive/seismology/products/emc/netcdf/ASIA2024.r0.0-n4c.nc",
    ),
)
