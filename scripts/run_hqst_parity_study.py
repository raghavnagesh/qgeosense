"""Run a strict parity study for the HQST family under the same data and validation protocol.

This script intentionally does not alter model architecture. It holds constant the dataset,
train/val/test split logic, and evaluation methodology while comparing:
- HQST (classical fusion head)
- HQST-Quantum (4-qubit variational head)
- HQST-Classical-Head (small classical replacement head)

For each seed, it reinitializes the model and runs the same training/evaluation routine,
then aggregates mean ± std across repeated runs.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.seed import set_seed


NPZ_PATH = ROOT / 'data' / 'synthetic' / 'synthetic_rows20_cols20_days90_seed42.npz'
OUT_DIR = ROOT / 'experiments' / 'results' / 'hqst_parity_study'
SEEDS = [42, 7, 21, 99]
MODEL_SPECS = [
    ('hqst', ROOT / 'training' / 'train_hqst.py'),
    ('hqst_quantum', ROOT / 'training' / 'train_hqst_quantum.py'),
    ('hqst_classical_parity', ROOT / 'training' / 'train_hqst_classical_parity.py'),
]


def load_train_module(module_name: str, script_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Unable to load training module from {script_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_metrics(path: Path) -> Dict[str, float]:
    with open(path, 'r', encoding='utf-8') as fh:
        payload = json.load(fh)
    metrics = payload.get('test_threshold_independent_metrics', payload.get('test_metrics', {}))
    if not metrics:
        raise ValueError(f'No test metrics found in {path}')
    return metrics


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {'mean': float('nan'), 'std': float('nan')}
    return {'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def run_single(seed: int, model_key: str, script_path: Path, out_root: Path):
    set_seed(seed)
    module = load_train_module(model_key + f'_seed{seed}', script_path)
    run_dir = out_root / model_key / f'seed_{seed}'
    module.train(str(NPZ_PATH), str(run_dir), device='cpu')
    results_path = run_dir / 'results.json'
    if not results_path.exists():
        raise FileNotFoundError(f'Missing results file for {model_key} seed {seed}: {results_path}')
    with open(results_path, 'r', encoding='utf-8') as fh:
        payload = json.load(fh)
    return payload


def aggregate_runs(runs: List[Dict[str, object]]) -> Dict[str, object]:
    metrics = ['roc_auc', 'pr_auc', 'brier', 'f1']
    output = {'runs': runs, 'summary': {}}
    for metric in metrics:
        values = []
        for run in runs:
            metrics_map = run.get('test_threshold_independent_metrics', {})
            if metric not in metrics_map:
                metrics_map = run.get('test_metrics', {})
            if metric in metrics_map:
                values.append(float(metrics_map[metric]))
        output['summary'][metric] = summarize(values)
    return output


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    study = {}
    for model_key, script_path in MODEL_SPECS:
        per_model_runs = []
        for seed in SEEDS:
            run = run_single(seed, model_key, script_path, OUT_DIR)
            per_model_runs.append({
                'seed': seed,
                'selected_threshold': run.get('selected_threshold'),
                'validation_threshold_selection': run.get('validation_threshold_selection', {}),
                'test_threshold_independent_metrics': run.get('test_threshold_independent_metrics', run.get('test_metrics', {})),
                'test_thresholded_metrics': run.get('test_thresholded_metrics', {}),
                'best_val_auc': run.get('best_val_auc'),
            })
        study[model_key] = aggregate_runs(per_model_runs)

    summary_path = OUT_DIR / 'parity_study_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as fh:
        json.dump(study, fh, indent=2)

    print('HQST parity study summary')
    print('-' * 72)
    for model_key, payload in study.items():
        print(f'\n{model_key}')
        for metric, stats in payload['summary'].items():
            print(f'  {metric}: mean={stats["mean"]:.4f}, std={stats["std"]:.4f}')
    print(f'\nSaved summary to {summary_path}')


if __name__ == '__main__':
    main()
