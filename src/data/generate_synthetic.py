"""Synthetic geo-spatial time-series generator (Phase 0)."""

from typing import Tuple, Dict
import numpy as np
import os
from pathlib import Path

# Support running this file both as a module (package import) and as a
# standalone script. If the relative import fails, add the project root to
# sys.path and import the helper from the package path.
try:
    from ..utils.seed import set_seed
except Exception:
    import sys
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from src.utils.seed import set_seed

def generate_grid(rows: int, cols: int, lat_range: Tuple[float,float]=(-1.0,1.0), lon_range: Tuple[float,float]=(-1.0,1.0)) -> np.ndarray:
    lats = np.linspace(lat_range[0], lat_range[1], rows)
    lons = np.linspace(lon_range[0], lon_range[1], cols)
    grid = np.array([(lat, lon) for lat in lats for lon in lons])
    return grid  # shape (num_nodes, 2)

def compute_slope(elevation: np.ndarray, rows: int, cols: int) -> np.ndarray:
    elev_grid = elevation.reshape(rows, cols)
    gy, gx = np.gradient(elev_grid)
    slope = np.sqrt(gx**2 + gy**2).reshape(-1)
    return slope

def generate_time_series(num_nodes: int, days: int, rng: np.random.Generator, base_rain_mean: float=5.0, base_rain_std: float=10.0) -> np.ndarray:
    rain = rng.normal(loc=base_rain_mean, scale=base_rain_std, size=(days, num_nodes))
    for t in range(1, days):
        rain[t] = 0.6 * rain[t-1] + 0.4 * rain[t]
    rain = np.clip(rain, 0.0, None)
    return rain

def generate_synthetic(output_path: str, rows: int=20, cols: int=20, days: int=90, seed: int=42) -> Dict[str, str]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    num_nodes = rows * cols
    grid = generate_grid(rows, cols)
    lat = grid[:,0]
    lon = grid[:,1]
    elevation = 100.0 + (1 - lat) * 30.0 + rng.normal(scale=5.0, size=num_nodes)
    slope = compute_slope(elevation, rows, cols)
    river_distance = np.abs(lon - lon.min())
    static = np.stack([lat, lon, elevation, slope, river_distance], axis=1)
    rainfall = generate_time_series(num_nodes, days, rng)
    soil_moisture = np.zeros_like(rainfall)
    for t in range(days):
        if t == 0:
            soil_moisture[t] = 0.3 * rainfall[t]
        else:
            soil_moisture[t] = 0.6 * soil_moisture[t-1] + 0.4 * 0.3 * rainfall[t]
    recent_rain = np.convolve(rainfall.mean(axis=1), np.ones(3)/3, mode='same')
    water_level = np.zeros((days, num_nodes))
    for t in range(days):
        base = 0.5 * rainfall[t] + 0.3 * soil_moisture[t]
        water_level[t] = base + 10.0 * np.exp(-river_distance) * (recent_rain[t] / (recent_rain.max()+1e-6))
    # elevation.ptp() may not be available in all numpy builds; use max-min instead
    elev_range = (elevation.max() - elevation.min())
    ndvi_base = 0.6 - 0.2 * (elevation - elevation.min()) / (elev_range + 1e-6)
    ndvi = np.tile(ndvi_base, (days,1)) + rng.normal(scale=0.02, size=(days, num_nodes))
    sar_backscatter = 0.1 + 0.5 * (soil_moisture / (soil_moisture.max() + 1e-6)) + rng.normal(scale=0.02, size=(days, num_nodes))
    features = np.stack([rainfall, soil_moisture, water_level, ndvi, sar_backscatter], axis=-1)
    w1, w2, w3, w4, w5 = 0.4, 0.3, 0.2, 0.001, 0.5
    noise_scale = 0.20
    score = np.zeros((days, num_nodes))
    for t in range(days):
        r = rainfall[t]
        wl = water_level[t]
        sm = soil_moisture[t]
        score[t] = (
            w1 * r + w2 * wl + w3 * sm - w4 * elevation - w5 * river_distance
            + rng.normal(scale=noise_scale, size=num_nodes)
        )
    score = score - score.mean()
    score = score / (score.std() + 1e-6)
    prob = 1.0 / (1.0 + np.exp(-score))
    labels = (np.random.default_rng(seed + 1).random((days, num_nodes)) < prob).astype(int)
    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"synthetic_rows{rows}_cols{cols}_days{days}_seed{seed}.npz"
    np.savez_compressed(out_file, features=features, static=static, prob=prob, labels=labels, metadata={'rows': rows,'cols': cols,'days': days,'seed': seed,'weights': [w1,w2,w3,w4,w5]})
    return {'out_file': str(out_file), 'num_nodes': num_nodes, 'days': days}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/synthetic")
    parser.add_argument("--rows", type=int, default=20)
    parser.add_argument("--cols", type=int, default=20)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = generate_synthetic(output_path=args.out, rows=args.rows, cols=args.cols, days=args.days, seed=args.seed)
    print("Saved synthetic dataset:", res["out_file"])
