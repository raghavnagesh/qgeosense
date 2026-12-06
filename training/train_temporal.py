"""Train a GRU temporal baseline on synthetic data.

Treat each (sample, node) as an independent training example: input shape (batch, seq_len, features).
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim

try:
    from src.data.temporal_windows import create_sliding_windows, chronological_split
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary
    from src.models.gru import GRUClassifier
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.data.temporal_windows import create_sliding_windows, chronological_split
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary
    from src.models.gru import GRUClassifier


def prepare_datasets(npz_path: str, seq_len: int = 14):
    data = np.load(npz_path, allow_pickle=True)
    features = data['features']  # (days, nodes, feat)
    labels = data['labels']      # (days, nodes)
    X, y = create_sliding_windows(features, labels, seq_len=seq_len)
    # reshape to (num_samples*num_nodes, seq_len, feat)
    num_samples, num_nodes, seq_len, num_feat = X.shape
    X_flat = X.reshape(-1, seq_len, num_feat)
    y_flat = y.reshape(-1)
    return X_flat.astype(np.float32), y_flat.astype(np.float32), num_samples, num_nodes


def train(npz_path: str, out_dir: str, device: str = 'cpu'):
    X_flat, y_flat, num_samples, num_nodes = prepare_datasets(npz_path)
    num_total = X_flat.shape[0]
    n_samples = num_samples
    train_idx, val_idx, test_idx = chronological_split(n_samples, train_frac=0.7, val_frac=0.15)

    def rows_from_samples(idxs):
        rows = []
        for i in idxs:
            base = i * num_nodes
            rows.extend(list(range(base, base + num_nodes)))
        return rows

    train_rows = rows_from_samples(train_idx)
    val_rows = rows_from_samples(val_idx)
    test_rows = rows_from_samples(test_idx)

    X_train = torch.from_numpy(X_flat[train_rows])
    y_train = torch.from_numpy(y_flat[train_rows])
    X_val = torch.from_numpy(X_flat[val_rows])
    y_val = torch.from_numpy(y_flat[val_rows])
    X_test = torch.from_numpy(X_flat[test_rows])
    y_test = torch.from_numpy(y_flat[test_rows])

    batch_size = 128
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)

    model = GRUClassifier(input_dim=X_flat.shape[2], hidden_dim=64)
    model.to(device)

    pos_count = float((y_train > 0).sum())
    neg_count = float((y_train == 0).sum())
    pos_weight = torch.tensor([neg_count / max(pos_count, 1e-8)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val_auc = 0.0
    best_state = None
    for epoch in range(1, 31):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_loader.dataset)

        # validation
        model.eval()
        probs = []
        yvals = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                p = torch.sigmoid(logits).cpu().numpy()
                probs.append(p)
                yvals.append(yb.numpy())
        probs = np.concatenate(probs)
        yvals = np.concatenate(yvals)
        metrics = compute_metrics(yvals, probs)
        val_auc = metrics.get('roc_auc', 0.0)
        print(f'Epoch {epoch} train_loss={avg_loss:.4f} val_roc_auc={val_auc:.4f}')
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = model.state_dict()

    # validation threshold selection is based only on validation predictions
    model.eval()
    val_probs = []
    val_y = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            logits = model(xb)
            val_probs.append(torch.sigmoid(logits).cpu().numpy())
            val_y.append(yb.numpy())
    val_probs = np.concatenate(val_probs)
    val_y = np.concatenate(val_y)
    selected_threshold, threshold_stats = select_validation_threshold(val_y, val_probs)
    thresholded_val_metrics = compute_metrics(val_y, val_probs, threshold=selected_threshold)

    # final evaluation on test set
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        X_test_t = X_test.to(device)
        logits = model(X_test_t)
        probs = torch.sigmoid(logits).cpu().numpy()
        y_true = y_test.numpy()
    test_threshold_independent = compute_metrics(y_true, probs)
    test_thresholded = compute_metrics(y_true, probs, threshold=selected_threshold)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': best_state, 'params': {'input_dim': X_flat.shape[2]}}, out / 'gru_checkpoint.pt')
    save_evaluation_artifacts(str(out), val_y, val_probs, y_true, probs, selected_threshold, model_name='gru')

    results = {
        'selected_threshold': float(selected_threshold),
        'validation_threshold_selection': threshold_stats,
        'validation_thresholded_metrics': thresholded_val_metrics,
        'test_threshold_independent_metrics': test_threshold_independent,
        'test_thresholded_metrics': test_thresholded,
        'best_val_auc': float(best_val_auc),
        'validation_probability_summary': compute_probability_summary(val_probs),
        'test_probability_summary': compute_probability_summary(probs),
    }
    with open(out / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f'GRU training complete. Selected val threshold={selected_threshold:.4f} | test roc_auc={test_threshold_independent["roc_auc"]:.4f} pr_auc={test_threshold_independent["pr_auc"]:.4f} f1={test_thresholded["f1"]:.4f}')
    print('Results saved to', out)


if __name__ == '__main__':
    import argparse, sys
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='qgeosense/data/synthetic/synthetic_rows20_cols20_days90_seed42.npz')
    parser.add_argument('--out', type=str, default='qgeosense/experiments/results/gru_synthetic')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    train(args.npz, args.out, device=args.device)
