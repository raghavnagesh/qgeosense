"""Test temporal window creation for Phase 0.

Loads the synthetic .npz and prints shapes for sliding windows and splits.
"""
import numpy as np
from pathlib import Path

# local import fallback when running as script
try:
    from src.data.temporal_windows import create_sliding_windows, chronological_split
except Exception:
    import sys
    # when running the script directly, ensure the qgeosense package folder is on sys.path
    qgeosense_root = Path(__file__).resolve().parents[1]
    if str(qgeosense_root) not in sys.path:
        sys.path.append(str(qgeosense_root))
    from src.data.temporal_windows import create_sliding_windows, chronological_split


def main(npz_path: str):
    p = Path(npz_path)
    data = np.load(p, allow_pickle=True)
    features = data['features']  # (days, num_nodes, num_features)
    labels = data['labels']      # (days, num_nodes)

    X, y = create_sliding_windows(features, labels, seq_len=14)
    print('X shape:', X.shape)
    print('y shape:', y.shape)

    num_samples = X.shape[0]
    train_idx, val_idx, test_idx = chronological_split(num_samples, train_frac=0.7, val_frac=0.15)
    print('num_samples:', num_samples)
    print('train samples:', len(list(train_idx)))
    print('val samples:', len(list(val_idx)))
    print('test samples:', len(list(test_idx)))

    # Show a small example: first sample, first node, first day's features
    print('\nExample values (first sample, node 0, day 0 features):')
    print(X[0,0,0,:])
    print('\nCorresponding label for sample 0, node 0:')
    print(y[0,0])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='qgeosense/data/synthetic/synthetic_rows20_cols20_days90_seed42.npz')
    args = parser.parse_args()
    main(args.npz)
