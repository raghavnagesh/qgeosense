import type { Source } from "./types";

/** Shown before the downloader has run (status: not downloaded). Mirrors scripts/download_real_data.py */
export const PLANNED_SOURCES: Source[] = [
  {
    id: "era5land", name: "ERA5-Land reanalysis (via Open-Meteo)", provider: "ECMWF / Copernicus C3S",
    variables: "rainfall, soil moisture 0-7 cm, 2 m temperature, ET0", resolution: "~9-11 km, hourly → daily",
    url: "https://open-meteo.com/en/docs/historical-weather-api", licence: "CC BY 4.0 / Copernicus", citation: "Muñoz Sabater (2019), ERA5-Land, Copernicus C3S",
  },
  {
    id: "glofas", name: "GloFAS v4 river discharge (via Open-Meteo)", provider: "Copernicus CEMS / ECMWF",
    variables: "river discharge (m³/s)", resolution: "0.05°, daily", url: "https://open-meteo.com/en/docs/flood-api",
    licence: "CC BY 4.0", citation: "Harrigan et al. (2020), ESSD 12, 2043-2060",
  },
  {
    id: "dem", name: "Copernicus DEM GLO-90", provider: "ESA / Copernicus", variables: "elevation (m)", resolution: "90 m",
    url: "https://open-meteo.com/en/docs/elevation-api", licence: "Copernicus DEM licence", citation: "Copernicus DEM GLO-90 (ESA, 2021)",
  },
  {
    id: "power", name: "NASA POWER daily meteorology", provider: "NASA LaRC", variables: "precipitation, soil wetness, temperature",
    resolution: "0.5° × 0.625°, daily", url: "https://power.larc.nasa.gov/docs/services/api/", licence: "Public domain", citation: "NASA POWER Project",
  },
];
