#!/usr/bin/env python3
"""Train every model on the REAL dataset using the existing training scripts.

Results go to experiments/results/<key>_real/ (same artifact layout as the synthetic runs),
and the frontend data is refreshed afterwards so the website shows both.

Usage:
    python scripts/run_real_experiments.py                    # all models
    python scripts/run_real_experiments.py --models rf xgb gru gnn hqst
    python scripts/run_real_experiments.py --models hqst_quantum   # slow (PennyLane simulator)
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAINERS = {
    "rf": "training/train_classical.py",
    "xgb": "training/train_xgboost.py",
    "gru": "training/train_temporal.py",
    "gnn": "training/train_gnn.py",
    "hqst": "training/train_hqst.py",
    "hqst_quantum": "training/train_hqst_quantum.py",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=None, help="real dataset .npz (default: newest data/real/real_*.npz)")
    ap.add_argument("--models", nargs="+", default=list(TRAINERS), choices=list(TRAINERS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    npz = args.npz
    if npz is None:
        found = sorted(glob.glob(str(ROOT / "data" / "real" / "real_*.npz")))
        if not found:
            sys.exit("No real dataset found. Run:  python scripts/download_real_data.py")
        npz = Path(found[-1])
    print("Real dataset:", npz)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    failures = []
    for key in args.models:
        out = ROOT / "experiments" / "results" / f"{key}_real"
        cmd = [sys.executable, str(ROOT / TRAINERS[key]), "--npz", str(npz), "--out", str(out), "--device", args.device]
        print("\n" + "=" * 70 + f"\n>>> {key}\n" + " ".join(cmd) + "\n" + "=" * 70)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        print(f"<<< {key} finished with exit code {rc} in {time.time() - t0:.0f}s")
        if rc != 0:
            failures.append(key)

    if not args.no_export:
        subprocess.call([sys.executable, str(ROOT / "scripts" / "export_frontend_data.py"), "--what", "models"], cwd=ROOT)
        subprocess.call([sys.executable, str(ROOT / "scripts" / "export_frontend_data.py"), "--what", "real"], cwd=ROOT)
    if failures:
        print("\nFAILED:", ", ".join(failures))
        sys.exit(1)
    print("\nAll done. Start the website:  cd frontend && npm run dev")


if __name__ == "__main__":
    main()
