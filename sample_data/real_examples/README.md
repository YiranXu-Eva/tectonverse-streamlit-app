# Curated real-data examples

These five NetCDF files are bundled with the Streamlit app. They are small spatial/depth/time excerpts of published gridded products. No artificial anomalies were added. The original files remain available from the sources below; the NetCDF global attributes retain source and selection details.

| File | Field | Units | Depth | Source |
| --- | --- | --- | --- | --- |
| `01_NOAA_NW_Pacific_temperature_2023-06-15.nc` | Sea-surface temperature | °C | 0 km | [NOAA OISST v2.1](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202306/oisst-avhrr-v02r01.20230615.nc) |
| `02_NOAA_NW_Pacific_temperature_anomaly_2023-06-15.nc` | Sea-surface temperature anomaly relative to 1971–2000 | °C | 0 km | [NOAA OISST v2.1](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202306/oisst-avhrr-v02r01.20230615.nc) |
| `05_NOAA_Japan_hotspot_temperature_anomaly_2023-06-15.nc` | Focused sea-surface temperature anomaly | °C | 0 km | [NOAA OISST v2.1](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202306/oisst-avhrr-v02r01.20230615.nc) |
| `03_EarthScope_FWEA18_East_Asia_Vsv_100km.nc` | Vertical S-wave velocity | km/s | 100 km | [EarthScope FWEA18](https://data.earthscope.org/archive/seismology/products/emc/netcdf/FWEA18_kmps.r0.0-n4c.nc) |
| `04_EarthScope_ASIA2024_Asia_dVs_110km.nc` | Signed S-wave velocity perturbation | % | 110 km | [EarthScope ASIA2024](https://data.earthscope.org/archive/seismology/products/emc/netcdf/ASIA2024.r0.0-n4c.nc) |

The NOAA files are observationally blended gridded analyses. The EarthScope files are inversion models constrained by seismic observations. A 0 km depth indicates the sea surface. The ASIA2024 perturbation is a percentage relative to its published model reference and must not be described as absolute seismic speed.
