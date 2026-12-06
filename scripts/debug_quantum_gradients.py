"""Run a single forward/backward pass on HQSTFloodQuantum and print diagnostics.
"""
import torch
import numpy as np
from pathlib import Path

try:
    from src.models.hqst_flood_quantum import HQSTFloodQuantum
    from src.data.temporal_windows import create_sliding_windows
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.models.hqst_flood_quantum import HQSTFloodQuantum
    from src.data.temporal_windows import create_sliding_windows

def main(npz_path: str, device: str = 'cpu'):
    data = np.load(npz_path, allow_pickle=True)
    features = data['features']
    static = data['static']
    labels = data['labels']

    X, y = create_sliding_windows(features, labels, seq_len=14)
    # pick a single sample
    i = 0
    seqs = torch.from_numpy(X[i]).float().to(device)
    static_x = torch.from_numpy(static).float().to(device)
    y_true = torch.from_numpy(y[i]).float().to(device)

    model = HQSTFloodQuantum(seq_feat_dim=seqs.shape[-1], static_feat_dim=static_x.shape[1], temporal_hidden=32, spatial_hidden=32, n_qubits=4)
    model.to(device)
    model.train()

    logits = model(seqs, static_x, torch.tensor([[0],[0]]).long()) if False else model(seqs, static_x, torch.tensor([[0],[0]]).long())
    # The line above is placeholder; proper edge_index passed inside model during normal training. Build a simple grid edges instead.
    # Rebuild with correct edge_index via graph_builder to avoid import cycles.

    from src.data.graph_builder import grid_edges
    num_nodes = static_x.shape[0]
    rows = int(np.round(np.sqrt(num_nodes)))
    cols = num_nodes // rows
    edge_index = torch.from_numpy(grid_edges(rows, cols, connectivity=4)).long().to(device)

    logits = model(seqs, static_x, edge_index)
    probs = torch.sigmoid(logits)
    print('logits mean/std:', float(logits.mean()), float(logits.std()))
    print('probs mean/std:', float(probs.mean()), float(probs.std()))
    print('pred pos fraction (p>0.5):', float((probs>0.5).float().mean()))

    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss = loss_fn(logits, y_true)
    loss.backward()

    print('\nParameter gradient norms:')
    for name, param in model.named_parameters():
        g = param.grad
        norm = float(g.norm()) if g is not None else 0.0
        print(f'  {name}: grad_norm={norm:.6f} shape={tuple(param.shape)}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('npz')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    main(args.npz, device=args.device)
