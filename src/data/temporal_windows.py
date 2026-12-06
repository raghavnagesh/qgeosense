"""Temporal window utilities for Phase 0.

Functions to convert daily time-series into sliding 14-day windows
for model input and to create chronological train/val/test splits.
"""
from typing import Tuple
import numpy as np


def create_sliding_windows(features: np.ndarray, labels: np.ndarray, seq_len: int = 14) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding windows.

    Args:
        features: array shape (days, num_nodes, num_features)
        labels: array shape (days, num_nodes)  (binary or probability)
        seq_len: window length (days)

    Returns:
        X: shape (num_samples, num_nodes, seq_len, num_features)
        y: shape (num_samples, num_nodes)
    """
    days, num_nodes, num_features = features.shape
    if labels.shape[0] != days or labels.shape[1] != num_nodes:
        raise ValueError("features and labels must align in days and num_nodes")

    num_samples = days - seq_len
    if num_samples <= 0:
        raise ValueError("Not enough days for given sequence length")

    X = np.zeros((num_samples, num_nodes, seq_len, num_features), dtype=features.dtype)
    y = np.zeros((num_samples, num_nodes), dtype=labels.dtype)

    for i in range(num_samples):
        # features slice has shape (seq_len, num_nodes, num_features)
        # we want X to be (num_samples, num_nodes, seq_len, num_features)
        X[i] = features[i:i+seq_len].transpose(1, 0, 2)
        y[i] = labels[i+seq_len]

    return X, y


def chronological_split(num_samples: int, train_frac: float = 0.7, val_frac: float = 0.15) -> Tuple[range, range, range]:
    """Return index ranges for chronological train/val/test split.

    Args:
        num_samples: total number of sliding-window samples
        train_frac: fraction for training (rest split for val/test)
        val_frac: fraction for validation

    Returns:
        train_idx, val_idx, test_idx as ranges suitable to index arrays
    """
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be < 1.0")
    n_train = int(num_samples * train_frac)
    n_val = int(num_samples * val_frac)
    n_test = num_samples - n_train - n_val

    train_idx = range(0, n_train)
    val_idx = range(n_train, n_train + n_val)
    test_idx = range(n_train + n_val, n_train + n_val + n_test)
    return train_idx, val_idx, test_idx
