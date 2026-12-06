#!/usr/bin/env python3
"""Export project artifacts as JSON for the Next.js frontend.

Reads:
  - experiments/results/<model dir>/evaluation_summary.json   (metrics + curves)
  - data/synthetic/*.npz                                      (synthetic dataset)
  - data/real/*.npz + manifest.json + preview/*.png           (real dataset, if downloaded)
  - reports/figures/*.png                                     (EDA figures)

Writes into frontend/public/data/ :
  index.json, models.json, datasets/synthetic.json, datasets/real.json,
  real_manifest.json, real_preview/*.png, figures/*.png

Usage:
  python scripts/export_frontend_data.py              # export everything available
  python scripts/export_frontend_data.py --what real  # only the real dataset
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "frontend" / "public" / "data"
SEQ_LEN = 14

# key -> (display name, family, synthetic result dir)
MODELS = {
    "rf": ("Random Forest", "classical-baseline", "rf_synthetic"),
    "xgb": ("XGBoost", "classical-baseline", "xgb_synthetic"),
    "gru": ("GRU", "temporal", "gru_synthetic"),
    "gnn": ("GNN (GCN)", "spatial", "gnn_synthetic"),
    "hqst": ("HQST (GRU + GNN)", "spatio-temporal", "hqst_optimized"),
    "hqst_quantum": ("HQST-Quantum (4-qubit head)", "quantum-hybrid", "hqst_quantum_optimized"),
}


# --------------------------------------------------------------------------- utils
def sanitize(obj):
    """Make an object strictly JSON-safe (NaN/Inf -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize(obj), f, separators=(",", ":"), allow_nan=False)
    print(f"  wrote {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.0f} KB)")


def downsample_idx(n: int, k: int) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, k).astype(int))


def rnd(arr, nd=3):
    return np.round(np.asarray(arr, dtype=float), nd)


def split_ranges(n_days: int, seq_len: int = SEQ_LEN, train_frac=0.7, val_frac=0.15):
    """Target-day ranges (inclusive) matching src/data/temporal_windows.chronological_split."""
    n = n_days - seq_len
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    a = seq_len
    return {
        "train": [a, a + n_train - 1],
        "val": [a + n_train, a + n_train + n_val - 1],
        "test": [a + n_train + n_val, n_days - 1],
    }


# --------------------------------------------------------------------------- models
def load_model_entry(key: str, res_dir: Path):
    summ_path = res_dir / "evaluation_summary.json"
    if not summ_path.exists():
        return None
    s = json.loads(summ_path.read_text(encoding="utf-8"))
    name, family, _ = MODELS[key]
    test = s.get("test", {})
    val = s.get("validation", {})

    def metric_block(d):
        keep = ["roc_auc", "pr_auc", "brier", "f1", "precision", "recall", "accuracy",
                "positive_count", "negative_count", "mean_probability"]
        out = {k: d.get(k) for k in keep}
        out["confusion"] = d.get("confusion_matrix")
        return out

    roc = s.get("roc_curve", {})
    idx = downsample_idx(len(roc.get("fpr", [])), 400)
    roc_o = {
        "fpr": rnd([roc["fpr"][i] for i in idx], 4) if roc else [],
        "tpr": rnd([roc["tpr"][i] for i in idx], 4) if roc else [],
        "thresholds": [roc["thresholds"][i] for i in idx] if roc else [],
    }
    pr = s.get("pr_curve", {})
    pidx = downsample_idx(len(pr.get("precision", [])), 300)
    thr = pr.get("thresholds", [])
    pr_o = {
        "precision": rnd([pr["precision"][i] for i in pidx], 4) if pr else [],
        "recall": rnd([pr["recall"][i] for i in pidx], 4) if pr else [],
        "thresholds": [thr[min(i, len(thr) - 1)] for i in pidx] if (pr and thr) else [],
    }
    cal = s.get("calibration_curve", {})
    return {
        "key": key,
        "name": name,
        "family": family,
        "dir": res_dir.name,
        "threshold": s.get("selected_threshold"),
        "test": metric_block(test),
        "val": metric_block(val),
        "roc": roc_o,
        "pr": pr_o,
        "calibration": {
            "bin_centers": cal.get("bin_centers", []),
            "empirical_rates": cal.get("empirical_rates", []),
            "counts": cal.get("counts", []),
        },
    }


def export_models(out: Path):
    print("[models] collecting experiment results")
    results = ROOT / "experiments" / "results"
    datasets = {"synthetic": [], "real": []}
    for key, (_, _, syn_dir) in MODELS.items():
        e = load_model_entry(key, results / syn_dir)
        if e:
            datasets["synthetic"].append(e)
        e = load_model_entry(key, results / f"{key}_real")
        if e:
            datasets["real"].append(e)

    parity = None
    p = results / "hqst_parity_study" / "parity_study_summary.json"
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        parity = {}
        for k, v in raw.items():
            runs = v.get("runs", [])
            parity[k] = {
                "seeds": [r.get("seed") for r in runs],
                "roc_auc": [r.get("test_threshold_independent_metrics", {}).get("roc_auc") for r in runs],
                "pr_auc": [r.get("test_threshold_independent_metrics", {}).get("pr_auc") for r in runs],
                "brier": [r.get("test_threshold_independent_metrics", {}).get("brier") for r in runs],
                "f1": [r.get("test_thresholded_metrics", {}).get("f1") for r in runs],
                "summary": v.get("summary"),
            }
    write_json(out / "models.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": datasets,
        "parity": parity,
    })
    return {"synthetic": len(datasets["synthetic"]), "real": len(datasets["real"])}


# --------------------------------------------------------------------------- datasets
def dataset_json(npz_path: Path, ds_id: str, title: str, kind: str, feature_meta, use_raw: bool,
                 rows: int, cols: int, extra: dict | None = None):
    d = np.load(npz_path, allow_pickle=True)
    feats = d["features_raw"] if (use_raw and "features_raw" in d.files) else d["features"]
    static = d["static_raw"] if (use_raw and "static_raw" in d.files) else d["static"]
    labels = d["labels"]
    risk = d["prob"]
    days, n_nodes, n_feat = feats.shape
    assert rows * cols == n_nodes, f"grid {rows}x{cols} != {n_nodes} nodes"
    dates = [str(x) for x in d["dates"]] if "dates" in d.files else None

    features = {}
    for j, (fname, label, unit, nd) in enumerate(feature_meta[:n_feat]):
        features[fname] = {"label": label, "unit": unit, "values": rnd(feats[:, :, j], nd)}

    obj = {
        "id": ds_id,
        "title": title,
        "kind": kind,
        "rows": rows,
        "cols": cols,
        "nDays": days,
        "seqLen": SEQ_LEN,
        "dates": dates,
        "lat": rnd(static[:, 0], 4),
        "lon": rnd(static[:, 1], 4),
        "elevation": rnd(static[:, 2], 1),
        "features": features,
        "labels": labels.astype(int),
        "risk": rnd(risk, 3),
        "splits": split_ranges(days),
        "labelRate": float(labels.mean()),
    }
    if extra:
        obj.update(extra)
    return obj


def export_synthetic(out: Path):
    files = sorted(glob.glob(str(ROOT / "data" / "synthetic" / "*.npz")))
    if not files:
        print("[synthetic] no .npz found, skipping")
        return False
    p = Path(files[0])
    meta = np.load(p, allow_pickle=True)["metadata"].item()
    feature_meta = [
        ("rainfall", "Rainfall", "mm/day (synthetic)", 2),
        ("soil_moisture", "Soil moisture", "index (synthetic)", 2),
        ("water_level", "Water level", "index (synthetic)", 2),
        ("ndvi", "NDVI", "index (synthetic)", 3),
        ("sar", "SAR backscatter", "index (synthetic)", 3),
    ]
    obj = dataset_json(
        p, "synthetic", "Synthetic 20x20 grid (seeded)", "synthetic", feature_meta, False,
        int(meta["rows"]), int(meta["cols"]),
        extra={"meta": {"seed": int(meta["seed"]), "file": p.name,
                        "description": "Procedurally generated grid. Labels are Bernoulli draws from a logistic risk score."}},
    )
    write_json(out / "datasets" / "synthetic.json", obj)
    return True


def export_real(out: Path, real_dir: Path | None = None):
    real_dir = real_dir or (ROOT / "data" / "real")
    files = sorted(glob.glob(str(real_dir / "real_*.npz")))
    if not files:
        print("[real] no real_*.npz in data/real yet - run scripts/download_real_data.py first")
        return False
    p = Path(files[0])
    meta = np.load(p, allow_pickle=True)["metadata"].item()
    feature_meta = [
        ("rainfall", "Rainfall (ERA5-Land)", "mm/day", 1),
        ("soil_moisture", "Soil moisture 0-7 cm (ERA5-Land)", "m3/m3", 3),
        ("river_discharge", "River discharge (GloFAS)", "m3/s", 2),
        ("temperature", "Temperature 2 m (ERA5-Land)", "degC", 1),
        ("et0", "Reference evapotranspiration (ERA5-Land)", "mm/day", 2),
    ]
    manifest = {}
    mp = real_dir / "manifest.json"
    if mp.exists():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
    event = meta.get("event_window")
    dates = [str(x) for x in np.load(p, allow_pickle=True)["dates"]]
    event_idx = None
    if event:
        i0 = next((i for i, dd in enumerate(dates) if dd >= event[0]), None)
        i1 = max((i for i, dd in enumerate(dates) if dd <= event[1]), default=None)
        if i0 is not None and i1 is not None:
            event_idx = [i0, i1]
    obj = dataset_json(
        p, "real", meta.get("region_name", "Real data"), "real", feature_meta, True,
        int(meta["rows"]), int(meta["cols"]),
        extra={
            "eventWindow": event_idx,
            "eventName": meta.get("event_name"),
            "meta": {
                "file": p.name,
                "description": meta.get("label_definition"),
                "region": meta.get("region_name"),
                "bbox": meta.get("bbox"),
                "period": meta.get("period"),
            },
        },
    )
    write_json(out / "datasets" / "real.json", obj)
    if manifest:
        write_json(out / "real_manifest.json", manifest)
    prev = real_dir / "preview"
    if prev.exists():
        dst = out / "real_preview"
        dst.mkdir(parents=True, exist_ok=True)
        for png in prev.glob("*.png"):
            shutil.copy2(png, dst / png.name)
        print(f"  copied previews -> {dst.relative_to(ROOT)}")
    return True


def export_figures(out: Path):
    src = ROOT / "reports" / "figures"
    if not src.exists():
        return
    dst = out / "figures"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for png in src.glob("*.png"):
        shutil.copy2(png, dst / png.name)
        n += 1
    print(f"[figures] copied {n} EDA figures")


def write_index(out: Path, counts):
    if counts is None and (out / "models.json").exists():
        m = json.loads((out / "models.json").read_text())
        counts = {k: len(v) for k, v in m["datasets"].items()}
    ds = []
    if (out / "datasets" / "synthetic.json").exists():
        ds.append({"id": "synthetic", "title": "Synthetic grid", "kind": "synthetic"})
    if (out / "datasets" / "real.json").exists():
        ds.append({"id": "real", "title": "Real data", "kind": "real"})
    preds = sorted(p.stem.replace("predictions_", "") for p in out.glob("predictions_*.json"))
    write_json(out / "index.json", {
        "datasets": ds,
        "hasRealModels": bool(counts and counts.get("real")),
        "hasRealManifest": (out / "real_manifest.json").exists(),
        "predictions": preds,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["all", "models", "synthetic", "real", "figures"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    counts = None
    if args.what in ("all", "models"):
        counts = export_models(out)
    if args.what in ("all", "synthetic"):
        export_synthetic(out)
    if args.what in ("all", "real"):
        export_real(out)
    if args.what in ("all", "figures"):
        export_figures(out)
    if counts is None:
        mp = out / "models.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            counts = {k: len(v) for k, v in m["datasets"].items()}
    write_index(out, counts)
    print("Done.")


if __name__ == "__main__":
    main()
