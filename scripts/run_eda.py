"""Basic EDA script for Phase 0 synthetic dataset.

Generates and saves plots to `qgeosense/reports/figures/`.
"""
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def main(npz_path: str, out_dir: str = "qgeosense/reports/figures"):
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {npz_path}")

    data = np.load(p, allow_pickle=True)
    features = data['features']  # (days, num_nodes, num_features)
    static = data['static']
    prob = data['prob']
    labels = data['labels']

    days, num_nodes, num_features = features.shape
    print(f"Loaded dataset: days={days}, nodes={num_nodes}, feat={num_features}")

    out = Path(out_dir)
    ensure_dir(out)

    # 1) Feature distribution (per-feature across all nodes and days)
    feat_names = ['rainfall','soil_moisture','water_level','ndvi','sar']
    flat = features.reshape(-1, num_features)
    for i, name in enumerate(feat_names):
        plt.figure(figsize=(6,4))
        sns.histplot(flat[:,i], bins=60, kde=True)
        plt.title(f"Distribution: {name}")
        plt.tight_layout()
        plt.savefig(out / f"dist_{name}.png")
        plt.close()

    # 2) Correlation matrix of static vs temporally averaged features per node
    avg_feat_per_node = features.mean(axis=0)  # (num_nodes, num_features)
    combined = np.concatenate([static, avg_feat_per_node], axis=1)
    cols = ['lat','lon','elevation','slope','river_dist'] + feat_names
    import pandas as pd
    df = pd.DataFrame(combined, columns=cols)
    corr = df.corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag')
    plt.title('Feature correlation (static + avg temporal)')
    plt.tight_layout()
    plt.savefig(out / 'correlation_matrix.png')
    plt.close()

    # 3) Rainfall over time (mean across nodes)
    mean_rain = features[:,:,0].mean(axis=1)
    plt.figure(figsize=(8,3))
    plt.plot(mean_rain)
    plt.xlabel('Day')
    plt.ylabel('Mean Rainfall')
    plt.title('Mean Rainfall Over Time')
    plt.tight_layout()
    plt.savefig(out / 'rainfall_over_time.png')
    plt.close()

    # 4) Flood frequency map (fraction of days flooded per node)
    flood_freq = labels.mean(axis=0)  # (num_nodes,)
    plt.figure(figsize=(6,5))
    sns.histplot(flood_freq, bins=30)
    plt.title('Flood frequency (per node)')
    plt.tight_layout()
    plt.savefig(out / 'flood_frequency_hist.png')
    plt.close()

    print('EDA figures saved to', out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', type=str, default='qgeosense/data/synthetic/synthetic_rows20_cols20_days90_seed42.npz')
    parser.add_argument('--out', type=str, default='qgeosense/reports/figures')
    args = parser.parse_args()
    main(args.npz, args.out)
