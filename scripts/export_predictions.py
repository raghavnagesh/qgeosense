#!/usr/bin/env python3
"""OPTIONAL: export per-cell model predictions so the website map can show a 'Model prediction' layer.

Needs torch + torch_geometric (same environment you used for training).

Examples
--------
# synthetic dataset, using the checkpoints already in experiments/results/
python scripts/export_predictions.py --dataset-id synthetic \
    --npz data/synthetic/synthetic_rows20_cols20_days90_seed42.npz \
    --hqst experiments/results/hqst_optimized/hqst_checkpoint.pt \
    --hqst-quantum experiments/results/hqst_quantum_optimized/hqst_quantum_checkpoint.pt

# real dataset, after  python scripts/run_real_experiments.py
python scripts/export_predictions.py --dataset-id real \
    --npz data/real/real_kerala2018_rows10_cols10_days153.npz \
    --hqst experiments/results/hqst_real/hqst_checkpoint.pt \
    --hqst-quantum experiments/results/hqst_quantum_real/hqst_quantum_checkpoint.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_threshold(ckpt: Path) -> float:
    r = ckpt.parent / "results.json"
    if r.exists():
        return float(json.loads(r.read_text()).get("selected_threshold", 0.5))
    return 0.5


def predict_all(model, X, static, edge_index, torch):
    model.eval()
    out = []
    st = torch.from_numpy(static).float()
    with torch.no_grad():
        for i in range(X.shape[0]):
            seqs = torch.from_numpy(X[i]).float()
            out.append(torch.sigmoid(model(seqs, st, edge_index)).cpu().numpy())
    return np.stack(out)  # (samples, nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", required=True, choices=["synthetic", "real"])
    ap.add_argument("--npz", required=True, type=Path)
    ap.add_argument("--hqst", type=Path)
    ap.add_argument("--hqst-quantum", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "frontend" / "public" / "data")
    args = ap.parse_args()

    import torch
    from src.data.temporal_windows import create_sliding_windows
    from src.data.graph_builder import grid_edges

    d = np.load(args.npz, allow_pickle=True)
    X, y = create_sliding_windows(d["features"], d["labels"], seq_len=14)
    static = d["static"]
    n_nodes = static.shape[0]
    rows = int(np.round(np.sqrt(n_nodes)))
    cols = n_nodes // rows
    edge_index = torch.from_numpy(grid_edges(rows, cols, connectivity=4)).long()
    seq_feat, static_feat = X.shape[-1], static.shape[1]

    models = {}
    if args.hqst:
        from src.models.hqst_flood import HQSTFlood
        m = HQSTFlood(seq_feat_dim=seq_feat, static_feat_dim=static_feat)
        m.load_state_dict(torch.load(args.hqst, map_location="cpu")["model_state"])
        models["hqst"] = ("HQST (GRU + GNN)", m, load_threshold(args.hqst))
    if args.hqst_quantum:
        try:
            from src.models.hqst_flood_quantum import HQSTFloodQuantum
            m = HQSTFloodQuantum(seq_feat_dim=seq_feat, static_feat_dim=static_feat, temporal_hidden=64,
                                 spatial_hidden=64, n_qubits=4, n_layers=3)
            m.load_state_dict(torch.load(args.hqst_quantum, map_location="cpu")["model_state"])
            models["hqst_quantum"] = ("HQST-Quantum (4-qubit head)", m, load_threshold(args.hqst_quantum))
        except Exception as e:
            print("! skipping quantum model:", e)
    if not models:
        sys.exit("Pass at least one of --hqst / --hqst-quantum")

    payload = {"datasetId": args.dataset_id, "firstDay": 14, "models": {}}
    for key, (name, model, thr) in models.items():
        print("predicting with", name)
        p = predict_all(model, X, static, edge_index, torch)
        payload["models"][key] = {"name": name, "threshold": thr, "probs": np.round(p, 3).tolist()}
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"predictions_{args.dataset_id}.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print("wrote", out)
    # refresh index.json so the UI picks it up
    sys.path.insert(0, str(ROOT / "scripts"))
    import export_frontend_data as ex
    ex.write_index(args.out, None)


if __name__ == "__main__":
    main()
