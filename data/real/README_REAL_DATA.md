# Real data used in QGeoSense

*Generated 2026-12-05T03:20:35+00:00 by `scripts/download_real_data.py` v1.0*

## Study area and period
- **Region:** Kerala, India - Periyar/Pamba basins (flood season 2018)
- **Bounding box:** lat 9.5-10.5, lon 76.25-77.2
- **Period:** 2018-04-01 to 2018-08-31 (153 days)
- **Grid:** 10 x 10 = 100 cells (row 0 = north)
- **Event of interest:** Kerala floods, August 2018 (2018-08-08 to 2018-08-20)

## Real data sources
| Source | Provider | Variables | Resolution |
|---|---|---|---|
| ERA5-Land reanalysis (via Open-Meteo Historical Weather API) | ECMWF / Copernicus Climate Change Service (C3S); served by Open-Meteo.com | precipitation_sum, temperature_2m_mean, et0_fao_evapotranspiration, soil_moisture_0_to_7cm | ~9-11 km, hourly -> aggregated to daily |
| GloFAS v4 river discharge (via Open-Meteo Flood API) | Copernicus Emergency Management Service / ECMWF; served by Open-Meteo.com | river_discharge (m3/s) | 0.05 deg (~5 km), daily |
| Copernicus DEM GLO-90 (via Open-Meteo Elevation API) | ESA / Copernicus; served by Open-Meteo.com | elevation (m) | 90 m |
| NASA POWER daily meteorology (independent rainfall cross-check) | NASA Langley Research Center - POWER Project | PRECTOTCORR, GWETTOP, T2M | 0.5 x 0.625 deg, daily |

## Model-ready file
`real_kerala2018_rows10_cols10_days153.npz` has the same keys as the synthetic file (`features`, `static`, `labels`, `prob`) so the existing training scripts run unchanged. `features` are log1p/z-scored (train period statistics); `features_raw` and `static_raw` hold the physical units.

| Channel | Meaning |
|---|---|
| 0 rainfall | ERA5-Land daily precipitation (mm) |
| 1 soil_moisture | ERA5-Land 0-7 cm volumetric soil water, daily mean |
| 2 river_discharge | GloFAS river discharge (m3/s) |
| 3 temperature | ERA5-Land 2 m air temperature, daily mean |
| 4 et0 | FAO-56 reference evapotranspiration |

## Flood label (be precise when presenting)
flood_proxy = 1 where GloFAS river discharge on a day exceeds the cell's 95th percentile of daily discharge over the baseline period 2015-01-01 to 2017-12-31. This is a hydrological extreme-flow proxy, not an observed inundation map.

## Cross-validation of two independent sources
Daily domain-mean rainfall, ERA5-Land vs NASA POWER: {"pearson_r_domain_mean_rainfall": 0.811, "rmse_mm_per_day": 15.41, "mean_bias_mm_per_day_era5_minus_power": 9.16, "total_rain_mm_era5": 2746.7, "total_rain_mm_power": 1345.5, "n_days_compared": 153}

## Limitations
- ERA5-Land and GloFAS are reanalysis / model-assimilated products, not raw gauge or radar observations.
- The flood label is a discharge-percentile proxy (extreme river flow), not an observed flood-extent map.
- GloFAS has ~5 km resolution; small streams in a 10x10 grid may be represented by a neighbouring river cell.
- Sentinel-1 SAR backscatter and MODIS NDVI (used as channels in the synthetic data) need a login-based API and are replaced here by temperature and ET0; adding them via Google Earth Engine is a straightforward extension.
- Short study period (one monsoon season, one region): results are a pilot, not a general claim.

## Attribution
Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Contains modified Copernicus Climate Change Service / Copernicus Emergency Management Service information. NASA POWER data courtesy of NASA LaRC.

## Citations
- Munoz Sabater, J. (2019) ERA5-Land hourly data from 1950 to present. Copernicus C3S CDS. doi:10.24381/cds.e2161bac
- Harrigan, S. et al. (2020) GloFAS-ERA5 operational global river discharge reanalysis 1979-present. ESSD 12, 2043-2060.
- Copernicus DEM GLO-90, ESA (2021). doi:10.5270/ESA-c5d3d65
- NASA POWER Project, https://power.larc.nasa.gov/

## Files (SHA-256 in manifest.json)
- `.gitkeep` (0 KB)
- `preview\01_study_area_elevation.png` (34 KB)
- `preview\02_rainfall_era5_vs_nasa_power.png` (84 KB)
- `preview\03_river_discharge_and_flood_label.png` (88 KB)
- `preview\04_flood_label_snapshots.png` (19 KB)
- `preview\05_feature_overview.png` (183 KB)
- `raw\copernicus_dem_elevation.csv` (5 KB)
- `raw\era5land_daily_meteorology.csv` (816 KB)
- `raw\glofas_baseline_discharge.csv.gz` (428 KB)
- `raw\glofas_flood_thresholds.csv` (5 KB)
- `raw\glofas_river_discharge.csv` (710 KB)
- `raw\nasa_power_daily.csv` (52 KB)
- `real_kerala2018_rows10_cols10_days153.npz` (545 KB)
