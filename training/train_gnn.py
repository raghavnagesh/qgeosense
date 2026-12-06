"""Train a GNN spatial baseline on synthetic data using PyTorch Geometric."""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from torch_geometric.data import Data, DataLoader
except Exception:
    Data = None
    DataLoader = None

try:
    from src.data.graph_builder import build_pyg_graphs_from_windows
    from src.models.gnn import GCNBaseline
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.data.graph_builder import build_pyg_graphs_from_windows
    from src.models.gnn import GCNBaseline
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary


def build_dataset(npz_path: str, seq_len: int = 14, connectivity: int = 4):
    graphs = build_pyg_graphs_from_windows(npz_path, seq_len=seq_len, connectivity=connectivity)
    pyg_list = []
    for g in graphs:
        x = torch.from_numpy(g['x'])
        edge_index = torch.from_numpy(g['edge_index'])
        y = torch.from_numpy(g['y']).to(torch.float32)
        # Create PyG Data
        data = Data(x=x, edge_index=edge_index, y=y)
        pyg_list.append(data)
    return pyg_list


def train(npz_path: str, out_dir: str, device: str = 'cpu'):
    if Data is None:
        raise ImportError('torch_geometric is required to run GNN training')

    pyg_list = build_dataset(npz_path, seq_len=14, connectivity=4)
    num_samples = len(pyg_list)
    # chronological split on samples
    n_train = int(num_samples * 0.7)
    n_val = int(num_samples * 0.15)
    n_test = num_samples - n_train - n_val
    train_list = pyg_list[:n_train]
    val_list = pyg_list[n_train:n_train+n_val]
    test_list = pyg_list[n_train+n_val:]

    train_loader = DataLoader(train_list, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_list, batch_size=1)

    model = GCNBaseline(in_channels=pyg_list[0].x.shape[1], hidden_channels=64)
    model.to(device)

    pos_count = float(sum((batch.y > 0).sum().item() for batch in train_list))
    neg_count = float(sum((batch.y == 0).sum().item() for batch in train_list))
    pos_weight = torch.tensor([neg_count / max(pos_count, 1e-8)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val_auc = 0.0
    best_state = None
    val_probs_store = None
    val_y_store = None
    for epoch in range(1, 31):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index)
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)

        # validation
        model.eval()
        probs = []
        yvals = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits = model(batch.x, batch.edge_index)
                p = torch.sigmoid(logits).cpu().numpy()
                probs.append(p)
                yvals.append(batch.y.cpu().numpy())
        probs = np.concatenate(probs).ravel()
        yvals = np.concatenate(yvals).ravel()
        val_probs_store = probs
        val_y_store = yvals
        metrics = compute_metrics(yvals, probs)
        val_auc = metrics.get('roc_auc', 0.0)
        print(f'Epoch {epoch} train_loss={avg_loss:.4f} val_roc_auc={val_auc:.4f}')
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = model.state_dict()

    # test
    model.load_state_dict(best_state)
    model.eval()
    probs = []
    y_true = []
    with torch.no_grad():
        for batch in test_list:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index)
            p = torch.sigmoid(logits).cpu().numpy()
            probs.append(p)
            y_true.append(batch.y.cpu().numpy())
    probs = np.concatenate(probs).ravel()
    y_true = np.concatenate(y_true).ravel()
    selected_threshold, threshold_stats = select_validation_threshold(val_y_store, val_probs_store)
    thresholded_val_metrics = compute_metrics(val_y_store, val_probs_store, threshold=selected_threshold)
    test_threshold_independent = compute_metrics(y_true, probs)
    test_thresholded = compute_metrics(y_true, probs, threshold=selected_threshold)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': best_state}, out / 'gnn_checkpoint.pt')
    save_evaluation_artifacts(str(out), val_y_store, val_probs_store, y_true, probs, selected_threshold, model_name='gnn')
    results = {
        'selected_threshold': float(selected_threshold),
        'validation_threshold_selection': threshold_stats,
        'validation_thresholded_metrics': thresholded_val_metrics,
        'test_threshold_independent_metrics': test_threshold_independent,
        'test_thresholded_metrics': test_thresholded,
        'best_val_auc': float(best_val_auc),
        'validation_probability_summary': compute_probability_summary(val_probs_store),
        'test_probability_summary': compute_probability_summary(probs),
    }
    with open(out / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f'GNN training complete. Selected val threshold={selected_threshold:.4f} | test roc_auc={test_threshold_independent["roc_auc"]:.4f} pr_auc={test_threshold_independent["pr_auc"]:.4f} f1={test_thresholded["f1"]:.4f}')
    print('Results saved to', out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='qgeosense/data/synthetic/synthetic_rows20_cols20_days90_seed42.npz')
    parser.add_argument('--out', type=str, default='qgeosense/experiments/results/gnn_synthetic')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    train(args.npz, args.out, device=args.device)
