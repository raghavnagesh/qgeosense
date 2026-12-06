"""Graph construction utilities for grid-based synthetic data."""
from typing import Tuple
import numpy as np
from pathlib import Path


def grid_edges(rows: int, cols: int, connectivity: int = 4) -> np.ndarray:
    """Create edge_index for a rows x cols grid.

    connectivity: 4 or 8
    Returns edge_index shape (2, num_edges)
    """
    assert connectivity in (4, 8)
    def idx(r, c):
        return r * cols + c

    edges = []
    for r in range(rows):
        for c in range(cols):
            u = idx(r, c)
            # 4-neighbors
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = idx(nr, nc)
                    edges.append((u, v))
            if connectivity == 8:
                for dr, dc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        v = idx(nr, nc)
                        edges.append((u, v))
    # convert to numpy array and remove duplicates
    edges = np.array(edges, dtype=np.int64)
    # include both directions already; ensure shape (2, E)
    edge_index = np.vstack([edges[:,0], edges[:,1]])
    return edge_index


def build_pyg_graphs_from_windows(npz_path: str, seq_len: int = 14, connectivity: int = 4):
    """Build a list of PyG Data-like dicts from the synthetic .npz sliding windows.

    Each sample becomes a graph with node features equal to temporal aggregation (mean,std,max,min) plus static features.
    Returns: list of dicts: {'x': np.ndarray (num_nodes,num_feats), 'edge_index': np.ndarray (2,E), 'y': np.ndarray (num_nodes,)}
    """
    data = np.load(npz_path, allow_pickle=True)
    features = data['features']  # (days, num_nodes, feat)
    static = data['static']      # (num_nodes, num_static)
    labels = data['labels']       # (days, num_nodes)

    days, num_nodes, num_feat = features.shape
    # create sliding windows
    num_samples = days - seq_len
    graphs = []
    # precompute edge_index for grid
    # infer rows/cols from static if possible; assume rows*cols == num_nodes
    # default rows,cols guessed as square
    rows = int(np.round(np.sqrt(num_nodes)))
    cols = num_nodes // rows
    edge_index = grid_edges(rows, cols, connectivity=connectivity)

    for i in range(num_samples):
        window = features[i:i+seq_len]  # (seq_len, num_nodes, feat)
        # aggregate along time
        mean = window.mean(axis=0)
        std = window.std(axis=0)
        mx = window.max(axis=0)
        mn = window.min(axis=0)
        node_feat = np.concatenate([mean, std, mx, mn, static], axis=1)  # (num_nodes, feat')
        y = labels[i+seq_len]  # (num_nodes,)
        graphs.append({'x': node_feat.astype(np.float32), 'edge_index': edge_index, 'y': y.astype(np.int64)})

    return graphs
