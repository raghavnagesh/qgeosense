from typing import Dict, Tuple, Any
import json
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


def binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """Return confusion matrix counts for binary labels in {0,1}."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def select_validation_threshold(y_true: np.ndarray, y_prob: np.ndarray, criterion: str = 'f1') -> Tuple[float, Dict[str, Any]]:
    """Choose a threshold using validation predictions only, maximizing the chosen metric.

    The method evaluates a dense grid of thresholds in [0, 1] and selects the threshold
    that maximizes the validation F1 score by default. This is a threshold-selection utility,
    not a test-set optimization step.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()

    thresholds = np.unique(np.clip(np.concatenate(([0.0, 1.0], np.linspace(0.01, 0.99, 99), np.unique(y_prob))), 0.0, 1.0))
    best_threshold = 0.5
    best_stats = {
        'threshold': float(best_threshold),
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'f1': 0.0,
        'confusion': {'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0},
        'score': -1.0,
    }

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        conf = binary_confusion(y_true, y_pred)
        accuracy = float(accuracy_score(y_true, y_pred))
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        score = f1 if criterion == 'f1' else recall
        if score > best_stats['score']:
            best_threshold = float(threshold)
            best_stats = {
                'threshold': float(threshold),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'confusion': conf,
                'score': float(score),
            }

    return float(best_threshold), best_stats


def compute_probability_summary(y_prob: np.ndarray) -> Dict[str, float]:
    y_prob = np.asarray(y_prob).ravel()
    return {
        'mean_probability': float(np.mean(y_prob)),
        'min_probability': float(np.min(y_prob)),
        'max_probability': float(np.max(y_prob)),
        'positive_count': int(np.sum(y_prob >= 0.5)),
        'negative_count': int(np.sum(y_prob < 0.5)),
    }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = None) -> Dict[str, Any]:
    """Compute threshold-independent and threshold-dependent classification metrics.

    If threshold is None, only ROC-AUC, PR-AUC, and Brier score are computed.
    If threshold is provided, thresholded metrics are also computed using that fixed cutoff.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()

    metrics: Dict[str, Any] = {}

    try:
        metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        metrics['roc_auc'] = float('nan')
    try:
        metrics['pr_auc'] = float(average_precision_score(y_true, y_prob))
    except Exception:
        metrics['pr_auc'] = float('nan')
    try:
        metrics['brier'] = float(brier_score_loss(y_true, y_prob))
    except Exception:
        metrics['brier'] = float('nan')

    metrics['positive_count'] = int(np.sum(y_true == 1))
    metrics['negative_count'] = int(np.sum(y_true == 0))
    metrics['mean_probability'] = float(np.mean(y_prob))
    metrics['min_probability'] = float(np.min(y_prob))
    metrics['max_probability'] = float(np.max(y_prob))

    if threshold is not None:
        threshold = float(threshold)
        y_pred = (y_prob >= threshold).astype(int)
        conf = binary_confusion(y_true, y_pred)
        metrics['threshold'] = threshold
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics['f1'] = float(f1_score(y_true, y_pred, zero_division=0))
        metrics['confusion_matrix'] = conf
        metrics['predicted_positive_count'] = int(np.sum(y_pred == 1))
        metrics['predicted_negative_count'] = int(np.sum(y_pred == 0))
        metrics['predicted_positive_rate'] = float(np.mean(y_pred))
    return metrics


def compute_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'thresholds': thresholds.tolist()}


def compute_pr_curve(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    return {'precision': precision.tolist(), 'recall': recall.tolist(), 'thresholds': thresholds.tolist()}


def compute_calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = []
    empirical_rates = []
    counts = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi)
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        if not np.any(mask):
            bin_centers.append((lo + hi) / 2.0)
            empirical_rates.append(np.nan)
            counts.append(0)
            continue
        bin_center = float(np.mean(y_prob[mask]))
        bin_centers.append(bin_center)
        empirical_rates.append(float(np.mean(y_true[mask])))
        counts.append(int(np.sum(mask)))
    return {'bin_centers': bin_centers, 'empirical_rates': empirical_rates, 'counts': counts}


def save_evaluation_artifacts(result_dir: str, y_true_val: np.ndarray, y_prob_val: np.ndarray, y_true_test: np.ndarray, y_prob_test: np.ndarray, threshold: float, model_name: str = 'model') -> None:
    """Persist JSON artifacts for calibration, ROC, PR, and confusion metrics."""
    import os
    os.makedirs(result_dir, exist_ok=True)

    val_metrics = compute_metrics(y_true_val, y_prob_val, threshold=threshold)
    test_metrics = compute_metrics(y_true_test, y_prob_test, threshold=threshold)
    artifacts = {
        'model_name': model_name,
        'selected_threshold': float(threshold),
        'validation': val_metrics,
        'test': test_metrics,
        'roc_curve': compute_roc_curve(y_true_test, y_prob_test),
        'pr_curve': compute_pr_curve(y_true_test, y_prob_test),
        'calibration_curve': compute_calibration_curve(y_true_test, y_prob_test),
    }

    with open(os.path.join(result_dir, 'evaluation_summary.json'), 'w') as f:
        json.dump(artifacts, f, indent=2)

    with open(os.path.join(result_dir, 'validation_threshold.json'), 'w') as f:
        json.dump({'selected_threshold': float(threshold), 'validation_metrics': val_metrics}, f, indent=2)

    with open(os.path.join(result_dir, 'roc_curve.json'), 'w') as f:
        json.dump(artifacts['roc_curve'], f, indent=2)

    with open(os.path.join(result_dir, 'pr_curve.json'), 'w') as f:
        json.dump(artifacts['pr_curve'], f, indent=2)

    with open(os.path.join(result_dir, 'calibration_curve.json'), 'w') as f:
        json.dump(artifacts['calibration_curve'], f, indent=2)

    with open(os.path.join(result_dir, 'confusion_matrix.json'), 'w') as f:
        json.dump({'threshold': float(threshold), 'test_confusion_matrix': test_metrics.get('confusion_matrix', {})}, f, indent=2)
