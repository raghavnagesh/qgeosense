"""Train XGBoost baseline on synthetic data (tabular aggregated from temporal windows)."""
from pathlib import Path
import numpy as np
import json
from sklearn.utils import shuffle

try:
    from src.data.temporal_windows import create_sliding_windows, chronological_split
    from src.models.xgboost_model import train_xgboost, save_model
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary
except Exception:
    import sys
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
    from src.data.temporal_windows import create_sliding_windows, chronological_split
    from src.models.xgboost_model import train_xgboost, save_model
    from src.evaluation.classification_metrics import compute_metrics, select_validation_threshold, save_evaluation_artifacts, compute_probability_summary


def windows_to_tabular(X, y, static):
    num_samples, num_nodes, seq_len, num_features = X.shape
    means = X.mean(axis=2)
    stds = X.std(axis=2)
    maxs = X.max(axis=2)
    mins = X.min(axis=2)
    tab = np.concatenate([means, stds, maxs, mins], axis=2)
    static_exp = np.expand_dims(static, axis=0).repeat(num_samples, axis=0)
    tab_full = np.concatenate([tab, static_exp], axis=2)
    rows = tab_full.reshape(-1, tab_full.shape[2])
    labels = y.reshape(-1)
    return rows, labels


def main(npz_path: str, out_dir: str):
    p = Path(npz_path)
    data = np.load(p, allow_pickle=True)
    features = data['features']
    static = data['static']
    labels = data['labels']

    X, y = create_sliding_windows(features, labels, seq_len=14)
    X_tab, y_tab = windows_to_tabular(X, y, static)

    num_samples = X.shape[0]
    train_idx, val_idx, test_idx = chronological_split(num_samples, train_frac=0.7, val_frac=0.15)

    def flatten_indices(idxs):
        rows = []
        for i in idxs:
            base = i * X.shape[1]
            rows.extend(list(range(base, base + X.shape[1])))
        return rows

    train_rows = flatten_indices(train_idx)
    val_rows = flatten_indices(val_idx)
    test_rows = flatten_indices(test_idx)

    X_train, y_train = X_tab[train_rows], y_tab[train_rows]
    X_val, y_val = X_tab[val_rows], y_tab[val_rows]
    X_test, y_test = X_tab[test_rows], y_tab[test_rows]

    X_train, y_train = shuffle(X_train, y_train, random_state=42)

    params = {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'seed': 42}
    model, info = train_xgboost(X_train, y_train, params=params)

    y_prob_val = model.predict_proba(X_val)[:,1]
    y_prob = model.predict_proba(X_test)[:,1]
    selected_threshold, threshold_stats = select_validation_threshold(y_val, y_prob_val)
    threshold_independent = compute_metrics(y_test, y_prob)
    thresholded = compute_metrics(y_test, y_prob, threshold=selected_threshold)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / 'xgboost_model.joblib'
    save_model(model, str(model_path))
    save_evaluation_artifacts(str(out), y_val, y_prob_val, y_test, y_prob, selected_threshold, model_name='xgboost')

    results = {
        'selected_threshold': float(selected_threshold),
        'validation_threshold_selection': threshold_stats,
        'test_threshold_independent_metrics': threshold_independent,
        'test_thresholded_metrics': thresholded,
        'model_info': info,
        'model_path': str(model_path),
        'num_train': int(len(train_rows)),
        'num_val': int(len(val_rows)),
        'num_test': int(len(test_rows)),
        'validation_probability_summary': compute_probability_summary(y_prob_val),
        'test_probability_summary': compute_probability_summary(y_prob),
    }
    with open(out / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f'XGBoost training complete. Selected val threshold={selected_threshold:.4f} | test roc_auc={threshold_independent["roc_auc"]:.4f} pr_auc={threshold_independent["pr_auc"]:.4f} f1={thresholded["f1"]:.4f}')
    print('Results saved to', out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='qgeosense/data/synthetic/synthetic_rows20_cols20_days90_seed42.npz')
    parser.add_argument('--out', type=str, default='qgeosense/experiments/results/xgb_synthetic')
    parser.add_argument('--device', type=str, default='cpu', help='ignored; included for CLI parity with neural benchmarks')
    args = parser.parse_args()
    main(args.npz, args.out)
