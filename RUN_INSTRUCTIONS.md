# QGeoSense - how to run everything

Project layout (new parts marked ★):

```
scripts/download_real_data.py     ★ downloads REAL data into data/real/
scripts/run_real_experiments.py   ★ trains all models on the real data
scripts/export_frontend_data.py   ★ results -> JSON for the website
scripts/export_predictions.py     ★ (optional) per-cell predictions for the map
frontend/                         ★ Next.js + Tailwind dashboard
data/real/                        ★ filled by the downloader
```

## 0. Prerequisites
Python 3.10+, Node.js 18+ (20/22 fine), internet access for step 1.

## 1. Download the real data  (needs internet, no API key, ~5-15 min)
```bash
pip install -r requirements-data.txt
python scripts/download_real_data.py
```
This writes **data/real/** :

| Path | What it is |
|---|---|
| `raw/era5land_daily_meteorology.csv` | rainfall, soil moisture, temperature, ET0 (ERA5-Land) |
| `raw/glofas_river_discharge.csv` | river discharge + flood-proxy label (GloFAS) |
| `raw/glofas_baseline_discharge.csv.gz`, `raw/glofas_flood_thresholds.csv` | 3-year baseline and per-cell p95 thresholds |
| `raw/copernicus_dem_elevation.csv` | elevation / slope per cell |
| `raw/nasa_power_daily.csv` | independent second rainfall source (cross-check) |
| `raw/api_cache/*.json` | untouched API responses (proof of download) |
| `real_kerala2018_...npz` | model-ready file, same schema as the synthetic one |
| `preview/*.png` | quick-look figures |
| `manifest.json`, `README_REAL_DATA.md` | every URL, timestamp, SHA-256; plain-English summary |

Study area: Kerala (Periyar/Pamba basins), 10x10 grid, 2018-04-01 to 2018-08-31 (Kerala floods, Aug 2018).
Options: `--rows 8 --cols 8`, `--start/--end`, `--percentile 90`, `--skip-power`. It is **resumable**: if a rate limit is
hit, rerun later and it continues from the cache. The website data is refreshed automatically at the end.

## 2. (Recommended) Train the models on the real data
```bash
pip install -r requirements.txt
python scripts/run_real_experiments.py                       # all models
python scripts/run_real_experiments.py --models rf xgb gru gnn hqst   # skip the slow quantum one
```
Results go to `experiments/results/<model>_real/` and the website is refreshed.

## 3. Start the website
```bash
cd frontend
npm install
npm run dev          # http://localhost:3000
# or production: npm run build && npm start
```
Pages: Overview · Risk Map · Models · Evaluation · Data & Provenance.
Use the **Synthetic / Real** switch (top right). "Real" is enabled once step 1 has run.

## 4. (Optional) model-prediction layer on the map
```bash
python scripts/export_predictions.py --dataset-id synthetic \
  --npz data/synthetic/synthetic_rows20_cols20_days90_seed42.npz \
  --hqst experiments/results/hqst_optimized/hqst_checkpoint.pt \
  --hqst-quantum experiments/results/hqst_quantum_optimized/hqst_quantum_checkpoint.pt
```
(For real data use `--dataset-id real`, the real `.npz`, and the `*_real` checkpoints.) Needs torch + torch_geometric (+ pennylane for the quantum model).

## Refreshing website data any time
```bash
python scripts/export_frontend_data.py
```

## Presenting this honestly (important for the review)
* The **main benchmark is on synthetic data**. The real-data run is a **pilot**; say so.
* ERA5-Land / GloFAS are reanalysis products; the real flood label is a **discharge-above-p95 proxy**, not an observed flood map.
  The Data page and `README_REAL_DATA.md` state this.
* Synthetic labels are ~50% positive, so the synthetic set is *not* strongly imbalanced as the Review-1 slides say - fix the slide or the generator.
* `hqst_classical_optimized` collapsed to a constant predictor (ROC-AUC 0.5) and the multi-seed parity study gives identical values for every seed. Re-run before citing them.
* Sentinel-1 SAR and MODIS NDVI are replaced by temperature/ET0 on real data (they need a login-based API).
