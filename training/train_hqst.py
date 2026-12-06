"""Train the Classical-ST-Flood (GRU + GNN fusion) on synthetic data.

Per-sample training: for each sliding-window sample:
- compute temporal embeddings per node (GRU)
- compute spatial embeddings via GCN on static features
- fuse and predict per-node flood logits
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from src.utils.seed import set_seed
    from src.models.hqst_flood import HQSTFlood
    from src.data.temporal_windows import create_sliding_windows, chronological_split
    from src.data.graph_builder import grid_edges
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.utils.seed import set_seed
    from src.models.hqst_flood import HQSTFlood
    from src.data.temporal_windows import create_sliding_windows, chronological_split
    from src.data.graph_builder import grid_edges
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary


def train(npz_path: str, out_dir: str, device: str = 'cpu', seed: int = 42):
    set_seed(seed)
    data = np.load(npz_path, allow_pickle=True)
    features = data['features']  # (days, num_nodes, feat)
    static = data['static']      # (num_nodes, static_feat)
    labels = data['labels']       # (days, num_nodes)

    seq_len = 14
    X, y = create_sliding_windows(features, labels, seq_len=seq_len)
    num_samples, num_nodes, _, seq_feat = X.shape
    static_feat = static.shape[1]

    # build edge_index once (assume square grid)
    rows = int(np.round(np.sqrt(num_nodes)))
    cols = num_nodes // rows
    edge_index = grid_edges(rows, cols, connectivity=4)
    edge_index = torch.from_numpy(edge_index).long()

    # chronological split for samples
    train_idx, val_idx, test_idx = chronological_split(num_samples, train_frac=0.7, val_frac=0.15)

    # model
    model = HQSTFlood(seq_feat_dim=seq_feat, static_feat_dim=static_feat)
    model.to(device)

    train_targets = y[train_idx].reshape(-1)
    pos_count = float(np.sum(train_targets > 0))
    neg_count = float(np.sum(train_targets == 0))
    pos_weight = torch.tensor([neg_count / max(pos_count, 1e-8)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-5)

    best_val_auc = 0.0
    best_state = None
    val_probs_store = None
    val_y_store = None
    epochs_without_improvement = 0
    for epoch in range(1, 41):
        model.train()
        total_loss = 0.0
        # iterate over training samples
        for i in train_idx:
            seqs = torch.from_numpy(X[i]).to(torch.float32).to(device)  # (num_nodes, seq_len, feat)
            static_x = torch.from_numpy(static).to(torch.float32).to(device)
            labels_node = torch.from_numpy(y[i]).to(torch.float32).to(device)

            optimizer.zero_grad()
            logits = model(seqs, static_x, edge_index.to(device))
            loss = criterion(logits, labels_node)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(list(train_idx)))

        # validation
        model.eval()
        probs = []
        yvals = []
        with torch.no_grad():
            for i in val_idx:
                seqs = torch.from_numpy(X[i]).to(torch.float32).to(device)
                static_x = torch.from_numpy(static).to(torch.float32).to(device)
                labels_node = torch.from_numpy(y[i]).to(torch.float32).to(device)
                logits = model(seqs, static_x, edge_index.to(device))
                p = torch.sigmoid(logits).cpu().numpy()
                probs.append(p)
                yvals.append(labels_node.cpu().numpy())
        probs = np.concatenate(probs).ravel()
        yvals = np.concatenate(yvals).ravel()
        val_probs_store = probs
        val_y_store = yvals
        metrics = compute_metrics(yvals, probs)
        val_auc = metrics.get('roc_auc', 0.0)
        scheduler.step(val_auc)
        print(f'Epoch {epoch} train_loss={avg_loss:.4f} val_roc_auc={val_auc:.4f} lr={optimizer.param_groups[0]["lr"]:.2e}')
        if val_auc > best_val_auc + 1e-8:
            best_val_auc = val_auc
            best_state = model.state_dict()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= 10:
            print(f'Early stopping at epoch {epoch} due to no validation improvement.')
            break

    # test
    model.load_state_dict(best_state)
    model.eval()
    probs = []
    y_true = []
    with torch.no_grad():
        for i in test_idx:
            seqs = torch.from_numpy(X[i]).to(torch.float32).to(device)
            static_x = torch.from_numpy(static).to(torch.float32).to(device)
            labels_node = torch.from_numpy(y[i]).to(torch.float32).to(device)
            logits = model(seqs, static_x, edge_index.to(device))
            p = torch.sigmoid(logits).cpu().numpy()
            probs.append(p)
            y_true.append(labels_node.cpu().numpy())
    probs = np.concatenate(probs).ravel()
    y_true = np.concatenate(y_true).ravel()
    selected_threshold, threshold_stats = select_validation_threshold(val_y_store, val_probs_store)
    thresholded_val_metrics = compute_metrics(val_y_store, val_probs_store, threshold=selected_threshold)
    test_threshold_independent = compute_metrics(y_true, probs)
    test_thresholded = compute_metrics(y_true, probs, threshold=selected_threshold)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': best_state}, out / 'hqst_checkpoint.pt')
    save_evaluation_artifacts(str(out), val_y_store, val_probs_store, y_true, probs, selected_threshold, model_name='hqst')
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

    print(f'HQST (GRU+GNN) training complete. Selected val threshold={selected_threshold:.4f} | test roc_auc={test_threshold_independent["roc_auc"]:.4f} pr_auc={test_threshold_independent["pr_auc"]:.4f} f1={test_thresholded["f1"]:.4f}')
    print('Results saved to', out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='qgeosense/data/synthetic/synthetic_rows20_cols20_days90_seed42.npz')
    parser.add_argument('--out', type=str, default='qgeosense/experiments/results/hqst_synthetic')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    train(args.npz, args.out, device=args.device, seed=args.seed)
