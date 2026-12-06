"""Compare outputs from `HQSTFlood` and `HQSTFloodClassicalHead` on one sample."""
import numpy as np
import torch
from pathlib import Path
try:
    from src.models.hqst_flood import HQSTFlood
    from src.models.hqst_flood_classical_head import HQSTFloodClassicalHead
    from src.data.temporal_windows import create_sliding_windows
    from src.data.graph_builder import grid_edges
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.models.hqst_flood import HQSTFlood
    from src.models.hqst_flood_classical_head import HQSTFloodClassicalHead
    from src.data.temporal_windows import create_sliding_windows
    from src.data.graph_builder import grid_edges

def main(npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    features = data['features']
    static = data['static']
    labels = data['labels']

    X, y = create_sliding_windows(features, labels, seq_len=14)
    seqs = torch.from_numpy(X[0]).float()
    static_x = torch.from_numpy(static).float()

    rows = int(np.round(np.sqrt(static_x.shape[0])))
    edge_index = torch.from_numpy(grid_edges(rows, rows, connectivity=4)).long()

    m1 = HQSTFlood(seq_feat_dim=seqs.shape[-1], static_feat_dim=static_x.shape[1])
    m2 = HQSTFloodClassicalHead(seq_feat_dim=seqs.shape[-1], static_feat_dim=static_x.shape[1], temporal_hidden=m1.temporal.hidden_dim, spatial_hidden=64)

    out1 = m1(seqs, static_x, edge_index)
    out2 = m2(seqs, static_x, edge_index)
    print('out1 mean/std:', float(out1.mean()), float(out1.std()))
    print('out2 mean/std:', float(out2.mean()), float(out2.std()))
    print('corr between outputs:', np.corrcoef(out1.detach().numpy(), out2.detach().numpy())[0,1])

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('npz')
    args = parser.parse_args()
    main(args.npz)
