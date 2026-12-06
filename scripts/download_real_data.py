#!/usr/bin/env python3
"""
QGeoSense - real-world data downloader
======================================

Downloads REAL, publicly available hydro-meteorological data for a study area and
dumps everything into  data/real/  :

    data/real/
      raw/api_cache/*.json                   <- untouched API responses (proof of download)
      raw/era5land_daily_meteorology.csv     <- rainfall, soil moisture, temperature, ET0
      raw/glofas_river_discharge.csv         <- river discharge during the study period
      raw/glofas_baseline_discharge.csv.gz   <- multi-year baseline used for flood thresholds
      raw/glofas_flood_thresholds.csv        <- per-cell p50/p90/p95/p99 thresholds
      raw/copernicus_dem_elevation.csv       <- elevation per grid cell
      raw/nasa_power_daily.csv               <- independent 2nd rainfall source (cross-check)
      real_<region>_rows..._cols..._days....npz   <- same schema as the synthetic dataset
      preview/*.png                          <- quick-look figures
      manifest.json                          <- every URL, timestamp, SHA-256, size
      README_REAL_DATA.md                    <- human-readable summary for reviewers

Sources (all free, no account / API key needed):
  * Open-Meteo Historical Weather API  -> ECMWF ERA5-Land reanalysis (Copernicus C3S)
  * Open-Meteo Flood API               -> GloFAS v4 river discharge (Copernicus CEMS / ECMWF)
  * Open-Meteo Elevation API           -> Copernicus DEM GLO-90
  * NASA POWER                         -> MERRA-2 / IMERG-based daily meteorology

Usage
-----
    pip install -r requirements-data.txt
    python scripts/download_real_data.py                  # Kerala floods 2018, 10x10 grid
    python scripts/download_real_data.py --rows 8 --cols 8
    python scripts/download_real_data.py --help

The script is resumable: every API response is cached in raw/api_cache/, so if you hit
a rate limit just run it again later and it continues where it stopped.

IMPORTANT (be transparent with reviewers): ERA5-Land / GloFAS are *reanalysis / model-assimilated*
products, not raw gauge observations, and the flood label is a *proxy* (river discharge above the
cell's 95th percentile of a multi-year baseline). This is stated in manifest.json and the README.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

SCRIPT_VERSION = "1.0"

URL_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
URL_FLOOD = "https://flood-api.open-meteo.com/v1/flood"
URL_ELEV = "https://api.open-meteo.com/v1/elevation"
URL_POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"

REGIONS = {
    "kerala2018": dict(
        name="Kerala, India - Periyar/Pamba basins (flood season 2018)",
        lat_min=9.5, lat_max=10.5, lon_min=76.25, lon_max=77.2,
        start="2018-04-01", end="2018-08-31",
        baseline=("2015-01-01", "2017-12-31"),
        event=("2018-08-08", "2018-08-20"),
        event_name="Kerala floods, August 2018",
    ),
}

FEATURE_NAMES = ["rainfall_mm", "soil_moisture_m3m3", "river_discharge_m3s", "temperature_c", "et0_mm"]
STATIC_NAMES = ["lat", "lon", "elevation_m", "slope_pct", "log1p_mean_baseline_discharge"]

SOURCES = [
    dict(id="era5land", name="ERA5-Land reanalysis (via Open-Meteo Historical Weather API)",
         provider="ECMWF / Copernicus Climate Change Service (C3S); served by Open-Meteo.com",
         variables="precipitation_sum, temperature_2m_mean, et0_fao_evapotranspiration, soil_moisture_0_to_7cm",
         resolution="~9-11 km, hourly -> aggregated to daily", url="https://open-meteo.com/en/docs/historical-weather-api",
         licence="CC BY 4.0 (Open-Meteo, non-commercial use); Copernicus licence for ERA5-Land",
         citation="Munoz Sabater, J. (2019) ERA5-Land hourly data from 1950 to present. Copernicus C3S CDS. doi:10.24381/cds.e2161bac"),
    dict(id="glofas", name="GloFAS v4 river discharge (via Open-Meteo Flood API)",
         provider="Copernicus Emergency Management Service / ECMWF; served by Open-Meteo.com",
         variables="river_discharge (m3/s)", resolution="0.05 deg (~5 km), daily",
         url="https://open-meteo.com/en/docs/flood-api", licence="CC BY 4.0 (Open-Meteo, non-commercial use)",
         citation="Harrigan, S. et al. (2020) GloFAS-ERA5 operational global river discharge reanalysis 1979-present. ESSD 12, 2043-2060."),
    dict(id="dem", name="Copernicus DEM GLO-90 (via Open-Meteo Elevation API)",
         provider="ESA / Copernicus; served by Open-Meteo.com", variables="elevation (m)",
         resolution="90 m", url="https://open-meteo.com/en/docs/elevation-api",
         licence="Copernicus DEM licence; CC BY 4.0 (Open-Meteo)", citation="Copernicus DEM GLO-90, ESA (2021). doi:10.5270/ESA-c5d3d65"),
    dict(id="power", name="NASA POWER daily meteorology (independent rainfall cross-check)",
         provider="NASA Langley Research Center - POWER Project", variables="PRECTOTCORR, GWETTOP, T2M",
         resolution="0.5 x 0.625 deg, daily", url="https://power.larc.nasa.gov/docs/services/api/",
         licence="Free, public domain data (NASA)", citation="NASA POWER Project, https://power.larc.nasa.gov/"),
]


# ------------------------------------------------------------------------------ HTTP
class RateLimitDaily(RuntimeError):
    pass


class Fetcher:
    """GET JSON with on-disk cache, retries and a manifest of every request."""

    def __init__(self, cache_dir: Path, sleep: float = 1.0):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep = sleep
        self.log: list[dict] = []
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "QGeoSense-student-project/1.0 (research; non-commercial)"

    def get(self, tag: str, url: str, params: dict, retries: int = 6, optional: bool = False):
        key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:14]
        cache = self.cache_dir / f"{tag}_{key}.json"
        if cache.exists():
            text = cache.read_text(encoding="utf-8")
            self._record(tag, url, params, cache, text, cached=True)
            return json.loads(text)

        last = ""
        for attempt in range(1, retries + 1):
            try:
                r = self.session.get(url, params=params, timeout=180)
            except requests.RequestException as e:
                last = f"network error: {e}"
                wait = min(60, 5 * attempt)
                print(f"    ! {last}; retry in {wait}s ({attempt}/{retries})")
                time.sleep(wait)
                continue
            if r.status_code == 200:
                cache.write_text(r.text, encoding="utf-8")
                self._record(tag, r.url, params, cache, r.text, cached=False)
                time.sleep(self.sleep)
                return r.json()
            reason = ""
            try:
                reason = r.json().get("reason", "")
            except Exception:
                reason = r.text[:200]
            last = f"HTTP {r.status_code}: {reason}"
            low = reason.lower()
            if r.status_code == 429 or "limit" in low:
                if "daily" in low:
                    raise RateLimitDaily(
                        "Open-Meteo daily request limit reached. Your downloads so far are cached - "
                        "just run the script again tomorrow (or use a smaller --rows/--cols).")
                wait = 70 if "minut" in low else 300
                print(f"    ! rate limited ({reason}); waiting {wait}s ({attempt}/{retries})")
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                wait = min(90, 10 * attempt)
                print(f"    ! {last}; retry in {wait}s ({attempt}/{retries})")
                time.sleep(wait)
                continue
            break  # 4xx other than 429: do not retry
        msg = f"[{tag}] request failed: {last}"
        if optional:
            print("    ! " + msg + " (optional source, continuing)")
            return None
        raise SystemExit(msg)

    def _record(self, tag, url, params, cache: Path, text: str, cached: bool):
        self.log.append({
            "tag": tag,
            "url": url if url.startswith("http") and "?" in url else url + "?" + "&".join(f"{k}={v}" for k, v in params.items()),
            "retrieved_utc": datetime.fromtimestamp(cache.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "bytes": len(text.encode("utf-8")),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "cache_file": str(cache.relative_to(cache.parents[2])) if len(cache.parents) > 2 else cache.name,
            "from_cache": cached,
        })


def as_list(resp):
    return resp if isinstance(resp, list) else [resp]


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def coord_str(vals):
    return ",".join(f"{v:.4f}" for v in vals)


# ------------------------------------------------------------------------------ grid
def build_grid(r, rows, cols):
    lats = np.linspace(r["lat_max"], r["lat_min"], rows)  # row 0 = north
    lons = np.linspace(r["lon_min"], r["lon_max"], cols)
    node_lat = np.repeat(lats, cols)
    node_lon = np.tile(lons, rows)
    return lats, lons, node_lat, node_lon


# ------------------------------------------------------------------------------ downloads
def download_era5(f: Fetcher, node_lat, node_lon, dates: pd.DatetimeIndex, batch=10):
    n = len(node_lat)
    T = len(dates)
    keys = [d.strftime("%Y-%m-%d") for d in dates]
    out = {k: np.full((T, n), np.nan) for k in ["precip", "temp", "et0", "soil"]}
    native = np.zeros((n, 2))
    nb = (n + batch - 1) // batch
    for b, idx in enumerate(chunks(list(range(n)), batch), 1):
        print(f"  ERA5-Land batch {b}/{nb}")
        params = dict(
            latitude=coord_str(node_lat[idx]), longitude=coord_str(node_lon[idx]),
            start_date=keys[0], end_date=keys[-1],
            daily="precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration",
            hourly="soil_moisture_0_to_7cm", timezone="GMT",
        )
        resp = as_list(f.get("era5land", URL_ARCHIVE, params))
        if len(resp) != len(idx):
            raise SystemExit(f"ERA5 response has {len(resp)} locations, expected {len(idx)}")
        for j, i in enumerate(idx):
            loc = resp[j]
            native[i] = (loc.get("latitude", np.nan), loc.get("longitude", np.nan))
            dd = loc["daily"]
            tk = [t[:10] for t in dd["time"]]
            for name, var in [("precip", "precipitation_sum"), ("temp", "temperature_2m_mean"),
                              ("et0", "et0_fao_evapotranspiration")]:
                s = pd.Series(dd[var], index=tk, dtype="float64")
                out[name][:, i] = s.reindex(keys).to_numpy()
            hh = loc["hourly"]
            s = pd.Series(hh["soil_moisture_0_to_7cm"], index=pd.to_datetime(hh["time"]), dtype="float64")
            daily = s.resample("D").mean()
            daily.index = daily.index.strftime("%Y-%m-%d")
            out["soil"][:, i] = daily.reindex(keys).to_numpy()
    return out, native


def download_glofas(f: Fetcher, tag, node_lat, node_lon, start, end, batch=10):
    dates = pd.date_range(start, end, freq="D")
    keys = [d.strftime("%Y-%m-%d") for d in dates]
    n = len(node_lat)
    arr = np.full((len(keys), n), np.nan)
    nb = (n + batch - 1) // batch
    for b, idx in enumerate(chunks(list(range(n)), batch), 1):
        print(f"  GloFAS [{tag}] batch {b}/{nb}")
        params = dict(latitude=coord_str(node_lat[idx]), longitude=coord_str(node_lon[idx]),
                      daily="river_discharge", start_date=keys[0], end_date=keys[-1])
        resp = as_list(f.get(tag, URL_FLOOD, params))
        if len(resp) != len(idx):
            raise SystemExit(f"GloFAS response has {len(resp)} locations, expected {len(idx)}")
        for j, i in enumerate(idx):
            dd = resp[j]["daily"]
            s = pd.Series(dd["river_discharge"], index=[t[:10] for t in dd["time"]], dtype="float64")
            arr[:, i] = s.reindex(keys).to_numpy()
    return arr, keys


def download_elevation(f: Fetcher, node_lat, node_lon):
    elev = np.full(len(node_lat), np.nan)
    for idx in chunks(list(range(len(node_lat))), 100):
        params = dict(latitude=coord_str(node_lat[idx]), longitude=coord_str(node_lon[idx]))
        resp = f.get("dem", URL_ELEV, params)
        elev[idx] = np.array(resp["elevation"], dtype=float)
    return elev


def download_power(f: Fetcher, r, dates, n_side=3):
    lats = np.linspace(r["lat_max"], r["lat_min"], n_side)
    lons = np.linspace(r["lon_min"], r["lon_max"], n_side)
    keys = [d.strftime("%Y-%m-%d") for d in dates]
    rows = []
    for la in lats:
        for lo in lons:
            params = dict(parameters="PRECTOTCORR,GWETTOP,T2M", community="RE",
                          longitude=f"{lo:.4f}", latitude=f"{la:.4f}",
                          start=dates[0].strftime("%Y%m%d"), end=dates[-1].strftime("%Y%m%d"), format="JSON")
            resp = f.get("nasa_power", URL_POWER, params, optional=True)
            if resp is None:
                return None
            par = resp["properties"]["parameter"]
            for k in keys:
                kk = k.replace("-", "")
                vals = [par[p].get(kk, np.nan) for p in ("PRECTOTCORR", "GWETTOP", "T2M")]
                vals = [np.nan if (v is None or v <= -990) else v for v in vals]
                rows.append((k, float(la), float(lo), *vals))
    return pd.DataFrame(rows, columns=["date", "lat", "lon", "prectotcorr_mm", "gwettop", "t2m_c"])


# ------------------------------------------------------------------------------ processing
def fill_and_check(arr, name, max_missing=0.05):
    miss = float(np.isnan(arr).mean())
    if miss > max_missing:
        raise SystemExit(f"{name}: {miss:.1%} missing values - too many, aborting (API returned incomplete data)")
    if miss > 0:
        df = pd.DataFrame(arr).interpolate(limit_direction="both", limit=7)
        arr = df.to_numpy()
        if np.isnan(arr).any():
            raise SystemExit(f"{name}: could not fill gaps")
        print(f"  note: {name}: {miss:.2%} gaps linearly interpolated")
    return arr


def compute_slope_pct(elev_grid, lats, lons):
    dy = abs(lats[1] - lats[0]) * 111_320.0 if len(lats) > 1 else 1.0
    dx = abs(lons[1] - lons[0]) * 111_320.0 * np.cos(np.deg2rad(lats.mean())) if len(lons) > 1 else 1.0
    gy, gx = np.gradient(elev_grid, dy, dx)
    return np.sqrt(gx ** 2 + gy ** 2) * 100.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_previews(out: Path, ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prev = out / "preview"
    prev.mkdir(parents=True, exist_ok=True)
    rows, cols = ctx["rows"], ctx["cols"]
    dates = pd.to_datetime(ctx["date_keys"])
    ev = ctx["event"]

    def shade(ax):
        if ev:
            ax.axvspan(pd.Timestamp(ev[0]), pd.Timestamp(ev[1]), color="tab:red", alpha=0.15, label=ctx["event_name"])

    # 1 study area elevation
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(ctx["elev"].reshape(rows, cols), cmap="terrain",
                   extent=[ctx["lons"][0], ctx["lons"][-1], ctx["lats"][-1], ctx["lats"][0]], aspect="auto")
    plt.colorbar(im, label="Elevation (m) - Copernicus DEM")
    ax.set_title(f"Study area: {rows}x{cols} grid cells")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(prev / "01_study_area_elevation.png", dpi=140)
    plt.close(fig)

    # 2 rainfall ERA5 vs POWER
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(dates, ctx["rain"].mean(axis=1), label="ERA5-Land (domain mean)", color="tab:blue")
    if ctx["power_df"] is not None:
        pm = ctx["power_df"].groupby("date")["prectotcorr_mm"].mean()
        ax.plot(pd.to_datetime(pm.index), pm.values, label="NASA POWER (mean of 9 points)", color="tab:orange", alpha=0.8)
    shade(ax)
    r = ctx["validation"].get("pearson_r_domain_mean_rainfall")
    ax.set_title("Daily rainfall - two independent real sources" + (f"  (r = {r:.2f})" if r is not None else ""))
    ax.set_ylabel("mm / day")
    ax.legend()
    fig.tight_layout()
    fig.savefig(prev / "02_rainfall_era5_vs_nasa_power.png", dpi=140)
    plt.close(fig)

    # 3 discharge + fraction above threshold
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(dates, ctx["dis"].mean(axis=1), color="tab:blue", label="Mean river discharge (GloFAS)")
    ax.set_ylabel("m3/s")
    ax2 = ax.twinx()
    ax2.plot(dates, ctx["labels"].mean(axis=1) * 100, color="tab:red", label="% cells above p95 (flood label)")
    ax2.set_ylabel("% of cells flagged")
    shade(ax)
    ax.set_title("River discharge and derived flood-proxy label")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.tight_layout()
    fig.savefig(prev / "03_river_discharge_and_flood_label.png", dpi=140)
    plt.close(fig)

    # 4 label snapshots
    T = len(dates)
    picks = np.linspace(0, T - 1, 6).astype(int)
    if ev:
        e0 = int(np.argmax(dates >= pd.Timestamp(ev[0])))
        picks = np.unique(np.clip([e0 - 20, e0 - 5, e0 + 2, e0 + 6, e0 + 10, e0 + 25], 0, T - 1))
    fig, axes = plt.subplots(1, len(picks), figsize=(2.6 * len(picks), 2.9))
    for ax, t in zip(np.atleast_1d(axes), picks):
        ax.imshow(ctx["labels"][t].reshape(rows, cols), cmap="Reds", vmin=0, vmax=1)
        ax.set_title(dates[t].strftime("%d %b %Y"), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Flood-proxy label per grid cell (red = discharge above p95 baseline)", fontsize=10)
    fig.tight_layout()
    fig.savefig(prev / "04_flood_label_snapshots.png", dpi=140)
    plt.close(fig)

    # 5 feature overview
    fig, axes = plt.subplots(5, 1, figsize=(9, 8), sharex=True)
    series = [("Rainfall (mm/day)", ctx["rain"]), ("Soil moisture (m3/m3)", ctx["soil"]),
              ("River discharge (m3/s)", ctx["dis"]), ("Temperature (C)", ctx["temp"]), ("ET0 (mm/day)", ctx["et0"])]
    for ax, (lab, a) in zip(axes, series):
        ax.plot(dates, a.mean(axis=1), lw=1.4)
        ax.fill_between(dates, np.percentile(a, 10, axis=1), np.percentile(a, 90, axis=1), alpha=0.2)
        shade(ax)
        ax.set_ylabel(lab, fontsize=8)
    fig.suptitle("Model input features - domain mean with 10-90th percentile band", fontsize=10)
    fig.tight_layout()
    fig.savefig(prev / "05_feature_overview.png", dpi=140)
    plt.close(fig)


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_readme(out: Path, man: dict):
    c = man["dataset"]
    lines = [
        "# Real data used in QGeoSense",
        "",
        f"*Generated {man['generated_utc']} by `scripts/download_real_data.py` v{man['script_version']}*",
        "",
        "## Study area and period",
        f"- **Region:** {c['region_name']}",
        f"- **Bounding box:** lat {c['bbox']['lat_min']}-{c['bbox']['lat_max']}, lon {c['bbox']['lon_min']}-{c['bbox']['lon_max']}",
        f"- **Period:** {c['period'][0]} to {c['period'][1]} ({c['n_days']} days)",
        f"- **Grid:** {c['rows']} x {c['cols']} = {c['n_nodes']} cells (row 0 = north)",
        f"- **Event of interest:** {c['event_name']} ({c['event_window'][0]} to {c['event_window'][1]})",
        "",
        "## Real data sources",
        "| Source | Provider | Variables | Resolution |",
        "|---|---|---|---|",
    ]
    for s in man["sources"]:
        lines.append(f"| {s['name']} | {s['provider']} | {s['variables']} | {s['resolution']} |")
    lines += [
        "",
        "## Model-ready file",
        f"`{c['npz_file']}` has the same keys as the synthetic file (`features`, `static`, `labels`, `prob`) so the existing "
        "training scripts run unchanged. `features` are log1p/z-scored (train period statistics); "
        "`features_raw` and `static_raw` hold the physical units.",
        "",
        "| Channel | Meaning |", "|---|---|",
        "| 0 rainfall | ERA5-Land daily precipitation (mm) |",
        "| 1 soil_moisture | ERA5-Land 0-7 cm volumetric soil water, daily mean |",
        "| 2 river_discharge | GloFAS river discharge (m3/s) |",
        "| 3 temperature | ERA5-Land 2 m air temperature, daily mean |",
        "| 4 et0 | FAO-56 reference evapotranspiration |",
        "",
        "## Flood label (be precise when presenting)",
        c["label_definition"],
        "",
        "## Cross-validation of two independent sources",
        f"Daily domain-mean rainfall, ERA5-Land vs NASA POWER: {json.dumps(man['validation'])}",
        "",
        "## Limitations",
    ]
    lines += [f"- {x}" for x in man["limitations"]]
    lines += ["", "## Attribution", "Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Contains modified Copernicus Climate Change Service / "
              "Copernicus Emergency Management Service information. NASA POWER data courtesy of NASA LaRC.",
              "", "## Citations"]
    lines += [f"- {s['citation']}" for s in man["sources"]]
    lines += ["", "## Files (SHA-256 in manifest.json)"]
    lines += [f"- `{f['path']}` ({f['bytes'] / 1024:.0f} KB)" for f in man["files"]]
    (out / "README_REAL_DATA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Download real flood-related data into data/real/")
    ap.add_argument("--region", default="kerala2018", choices=list(REGIONS))
    ap.add_argument("--rows", type=int, default=10)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--start", help="override study start date YYYY-MM-DD")
    ap.add_argument("--end", help="override study end date YYYY-MM-DD")
    ap.add_argument("--baseline-start", help="override baseline start (threshold climatology)")
    ap.add_argument("--baseline-end", help="override baseline end")
    ap.add_argument("--percentile", type=float, default=95.0, help="flood-proxy percentile of baseline discharge")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "real")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between API calls")
    ap.add_argument("--skip-power", action="store_true", help="skip NASA POWER cross-check")
    ap.add_argument("--no-frontend-export", action="store_true", help="do not refresh frontend/public/data")
    args = ap.parse_args()

    r = dict(REGIONS[args.region])
    if args.start:
        r["start"] = args.start
    if args.end:
        r["end"] = args.end
    if args.baseline_start or args.baseline_end:
        r["baseline"] = (args.baseline_start or r["baseline"][0], args.baseline_end or r["baseline"][1])
    rows, cols = args.rows, args.cols
    out: Path = args.out
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"QGeoSense real-data download | {r['name']}")
    print(f"grid {rows}x{cols} | {r['start']} -> {r['end']} | baseline {r['baseline'][0]} -> {r['baseline'][1]}")
    print("=" * 72)

    dates = pd.date_range(r["start"], r["end"], freq="D")
    date_keys = [d.strftime("%Y-%m-%d") for d in dates]
    T = len(dates)
    if T < 60:
        raise SystemExit("Study period too short (need >= 60 days)")
    lats, lons, node_lat, node_lon = build_grid(r, rows, cols)
    N = rows * cols
    f = Fetcher(raw / "api_cache", sleep=args.sleep)

    try:
        print("\n[1/5] Copernicus DEM elevation")
        elev = download_elevation(f, node_lat, node_lon)
        print("\n[2/5] ERA5-Land meteorology (rainfall, soil moisture, temperature, ET0)")
        era, native = download_era5(f, node_lat, node_lon, dates)
        print("\n[3/5] GloFAS river discharge (study period)")
        dis, _ = download_glofas(f, "glofas_period", node_lat, node_lon, r["start"], r["end"])
        print("\n[4/5] GloFAS river discharge (multi-year baseline for flood thresholds)")
        base, base_keys = download_glofas(f, "glofas_baseline", node_lat, node_lon, *r["baseline"])
        power_df = None
        if not args.skip_power:
            print("\n[5/5] NASA POWER (independent cross-check)")
            power_df = download_power(f, r, dates)
        else:
            print("\n[5/5] NASA POWER skipped")
    except RateLimitDaily as e:
        raise SystemExit(str(e))

    # ---- clean
    rain = np.clip(fill_and_check(era["precip"], "rainfall"), 0, None)
    temp = fill_and_check(era["temp"], "temperature")
    et0 = np.clip(fill_and_check(era["et0"], "et0"), 0, None)
    soil = fill_and_check(era["soil"], "soil_moisture")
    dis = np.clip(fill_and_check(dis, "river_discharge"), 0, None)
    base = np.clip(fill_and_check(base, "baseline_discharge"), 0, None)
    elev = fill_and_check(elev[None, :], "elevation")[0]

    # ---- thresholds / labels
    pcts = {p: np.percentile(base, p, axis=0) for p in (50, 90, 95, 99)}
    thr = np.percentile(base, args.percentile, axis=0)
    labels = (dis > thr[None, :]).astype(np.int64)
    eps = 1e-6
    risk = sigmoid(3.0 * np.log((dis + eps) / (thr[None, :] + eps)))

    # ---- static features
    elev_grid = elev.reshape(rows, cols)
    slope = compute_slope_pct(elev_grid, lats, lons).reshape(-1)
    mean_base = base.mean(axis=0)
    static_raw = np.stack([node_lat, node_lon, elev, slope, np.log1p(mean_base)], axis=1)

    # ---- features (raw + normalised)
    feats_raw = np.stack([rain, soil, dis, temp, et0], axis=-1)  # (T, N, 5)
    ft = feats_raw.copy()
    ft[..., 0] = np.log1p(ft[..., 0])
    ft[..., 2] = np.log1p(ft[..., 2])
    n_train_days = int(T * 0.7)
    mu = ft[:n_train_days].reshape(-1, 5).mean(0)
    sd = ft[:n_train_days].reshape(-1, 5).std(0) + 1e-6
    feats = (ft - mu) / sd
    s_mu, s_sd = static_raw.mean(0), static_raw.std(0) + 1e-6
    static = (static_raw - s_mu) / s_sd

    # ---- validation between two real sources
    validation = {}
    if power_df is not None:
        pm = power_df.groupby("date")["prectotcorr_mm"].mean().reindex(date_keys)
        a, b = rain.mean(axis=1), pm.to_numpy()
        ok = ~np.isnan(b)
        if ok.sum() > 10:
            validation["pearson_r_domain_mean_rainfall"] = round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3)
            validation["rmse_mm_per_day"] = round(float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))), 2)
            validation["mean_bias_mm_per_day_era5_minus_power"] = round(float(np.mean(a[ok] - b[ok])), 2)
            validation["total_rain_mm_era5"] = round(float(a.sum()), 1)
            validation["total_rain_mm_power"] = round(float(b[ok].sum()), 1)
            validation["n_days_compared"] = int(ok.sum())

    # ---- label stats
    splits = {
        "train": labels[:n_train_days].mean(),
        "val": labels[n_train_days:int(T * 0.85)].mean(),
        "test": labels[int(T * 0.85):].mean(),
    }
    print(f"\nflood-proxy label rate: overall {labels.mean():.1%} | " +
          " | ".join(f"{k} {v:.1%}" for k, v in splits.items()))
    if labels[:n_train_days].sum() == 0:
        print("  WARNING: no positive labels in the training period - consider another region/period")

    label_def = (f"flood_proxy = 1 where GloFAS river discharge on a day exceeds the cell's {args.percentile:g}th percentile "
                 f"of daily discharge over the baseline period {r['baseline'][0]} to {r['baseline'][1]}. "
                 "This is a hydrological extreme-flow proxy, not an observed inundation map.")

    # ---- dump raw CSVs
    long_idx = pd.MultiIndex.from_product([date_keys, range(N)], names=["date", "node"]).to_frame(index=False)
    long_idx["row"] = long_idx["node"] // cols
    long_idx["col"] = long_idx["node"] % cols
    long_idx["lat"] = node_lat[long_idx["node"]]
    long_idx["lon"] = node_lon[long_idx["node"]]
    met = long_idx.copy()
    met["precip_mm"] = rain.reshape(-1)
    met["soil_moisture_m3m3"] = soil.reshape(-1)
    met["temperature_c"] = temp.reshape(-1)
    met["et0_mm"] = et0.reshape(-1)
    met.round(4).to_csv(raw / "era5land_daily_meteorology.csv", index=False)

    d = long_idx[["date", "node", "row", "col", "lat", "lon"]].copy()
    d["river_discharge_m3s"] = dis.reshape(-1)
    d["flood_proxy_label"] = labels.reshape(-1)
    d["flood_risk_index"] = risk.reshape(-1)
    d.round(4).to_csv(raw / "glofas_river_discharge.csv", index=False)

    bl = pd.MultiIndex.from_product([base_keys, range(N)], names=["date", "node"]).to_frame(index=False)
    bl["river_discharge_m3s"] = base.reshape(-1)
    with gzip.open(raw / "glofas_baseline_discharge.csv.gz", "wt", encoding="utf-8") as fh:
        bl.round(4).to_csv(fh, index=False)

    pd.DataFrame({"node": range(N), "lat": node_lat, "lon": node_lon,
                  "p50": pcts[50], "p90": pcts[90], "p95": pcts[95], "p99": pcts[99],
                  "used_threshold": thr}).round(4).to_csv(raw / "glofas_flood_thresholds.csv", index=False)
    pd.DataFrame({"node": range(N), "row": np.arange(N) // cols, "col": np.arange(N) % cols,
                  "lat": node_lat, "lon": node_lon, "api_native_lat": native[:, 0], "api_native_lon": native[:, 1],
                  "elevation_m": elev, "slope_pct": slope}).round(4).to_csv(raw / "copernicus_dem_elevation.csv", index=False)
    if power_df is not None:
        power_df.round(3).to_csv(raw / "nasa_power_daily.csv", index=False)

    # ---- model-ready npz
    npz_name = f"real_{args.region}_rows{rows}_cols{cols}_days{T}.npz"
    meta = dict(
        rows=rows, cols=cols, days=T, region=args.region, region_name=r["name"],
        bbox=dict(lat_min=r["lat_min"], lat_max=r["lat_max"], lon_min=r["lon_min"], lon_max=r["lon_max"]),
        period=[r["start"], r["end"]], baseline=list(r["baseline"]), event_window=list(r["event"]),
        event_name=r["event_name"], label_definition=label_def, feature_names=FEATURE_NAMES,
        static_names=STATIC_NAMES, source="REAL: ERA5-Land, GloFAS v4, Copernicus DEM (Open-Meteo)",
        normalisation="features: log1p on rainfall and discharge, then z-score with first-70%-of-days statistics",
    )
    np.savez_compressed(
        out / npz_name,
        features=feats.astype(np.float64), static=static.astype(np.float64),
        prob=risk.astype(np.float64), labels=labels,
        features_raw=feats_raw, static_raw=static_raw,
        dates=np.array(date_keys), feature_names=np.array(FEATURE_NAMES), static_names=np.array(STATIC_NAMES),
        metadata=meta,
    )

    # ---- previews
    ctx = dict(rows=rows, cols=cols, lats=lats, lons=lons, date_keys=date_keys, event=r["event"],
               event_name=r["event_name"], elev=elev, rain=rain, soil=soil, dis=dis, temp=temp, et0=et0,
               labels=labels, power_df=power_df, validation=validation)
    try:
        make_previews(out, ctx)
    except Exception as e:  # previews are nice-to-have
        print(f"  ! could not create preview figures: {e}")

    # ---- manifest
    limitations = [
        "ERA5-Land and GloFAS are reanalysis / model-assimilated products, not raw gauge or radar observations.",
        "The flood label is a discharge-percentile proxy (extreme river flow), not an observed flood-extent map.",
        "GloFAS has ~5 km resolution; small streams in a 10x10 grid may be represented by a neighbouring river cell.",
        "Sentinel-1 SAR backscatter and MODIS NDVI (used as channels in the synthetic data) need a login-based API and are "
        "replaced here by temperature and ET0; adding them via Google Earth Engine is a straightforward extension.",
        "Short study period (one monsoon season, one region): results are a pilot, not a general claim.",
    ]
    manifest = dict(
        script_version=SCRIPT_VERSION,
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dataset=dict(region_name=r["name"], region=args.region,
                     bbox=dict(lat_min=r["lat_min"], lat_max=r["lat_max"], lon_min=r["lon_min"], lon_max=r["lon_max"]),
                     period=[r["start"], r["end"]], baseline=list(r["baseline"]), n_days=T, rows=rows, cols=cols,
                     n_nodes=N, event_name=r["event_name"], event_window=list(r["event"]), npz_file=npz_name,
                     label_definition=label_def, label_percentile=args.percentile,
                     label_rate=dict(overall=float(labels.mean()), **{k: float(v) for k, v in splits.items()}),
                     feature_names=FEATURE_NAMES, static_names=STATIC_NAMES),
        sources=SOURCES,
        validation=validation,
        requests=f.log,
        limitations=limitations,
        files=[],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "README_REAL_DATA.md") and "api_cache" not in p.parts:
            files.append(dict(path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha256_file(p)))
    manifest["files"] = files
    manifest["n_api_requests"] = len(f.log)
    manifest["api_cache_files"] = len(list((raw / "api_cache").glob("*.json")))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_readme(out, manifest)

    # ---- frontend export
    if not args.no_frontend_export and (ROOT / "frontend").exists():
        print("\nRefreshing frontend data ...")
        import export_frontend_data as ex
        ex.export_real(ex.DEFAULT_OUT, out)
        counts = None
        mp = ex.DEFAULT_OUT / "models.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            counts = {k: len(v) for k, v in m["datasets"].items()}
        ex.write_index(ex.DEFAULT_OUT, counts)

    print("\n" + "=" * 72)
    print("DONE - real data is in:", out)
    print(f"  {len(f.log)} API requests, {len(files)} files, label rate {labels.mean():.1%}")
    print(f"  model-ready file : {out / npz_name}")
    print(f"  proof for review : {out / 'manifest.json'}  and  {out / 'README_REAL_DATA.md'}")
    if validation:
        print(f"  ERA5 vs NASA POWER rainfall correlation: r = {validation.get('pearson_r_domain_mean_rainfall')}")
    print("Next: python scripts/run_real_experiments.py   (train models on the real data)")
    print("=" * 72)


if __name__ == "__main__":
    main()
