"""Quick data inspection for synthetic dataset.

Prints basic stats: label balance, per-feature mean/std, correlations.
"""
import numpy as np
import argparse


def main(npz_path: str):
    data = np.load(npz_path, allow_pickle=True)
    features = data['features']  # (days, num_nodes, feat)
    static = data['static']      # (num_nodes, static_feat)
    labels = data['labels']       # (days, num_nodes)
    prob = data['prob']

    days, num_nodes, nfeat = features.shape
    print(f'days={days} num_nodes={num_nodes} nfeat={nfeat}')

    # label balance over all samples
    labels_all = labels.ravel()
    unique, counts = np.unique(labels_all, return_counts=True)
    print('Label distribution (all samples):')
    for u,c in zip(unique, counts):
        print(f'  {int(u)}: {c} ({c/labels_all.size:.3f})')

    # per-day positive fraction
    pos_frac = labels.mean(axis=1)
    print(f'Pos fraction per day: mean={pos_frac.mean():.4f} std={pos_frac.std():.4f} min={pos_frac.min():.4f} max={pos_frac.max():.4f}')

    # feature stats (mean/std) aggregated across time and nodes
    feat_mean = features.mean(axis=(0,1))
    feat_std = features.std(axis=(0,1))
    print('Feature means and stds:')
    for i,(m,s) in enumerate(zip(feat_mean, feat_std)):
        print(f'  feat_{i}: mean={m:.4f} std={s:.4f}')

    # correlation of feature with probability (flattened)
    prob_flat = prob.ravel()
    for i in range(nfeat):
        f = features[..., i].ravel()
        if np.std(f) < 1e-8:
            corr = 0.0
        else:
            corr = np.corrcoef(f, prob_flat)[0,1]
        print(f'  corr(feat_{i}, prob) = {corr:.4f}')

    # static feature checks
    print('Static features shape:', static.shape)
    s_mean = static.mean(axis=0)
    s_std = static.std(axis=0)
    for i,(m,s) in enumerate(zip(s_mean, s_std)):
        print(f'  static_{i}: mean={m:.4f} std={s:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('npz')
    args = parser.parse_args()
    main(args.npz)
