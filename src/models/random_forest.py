"""Random Forest baseline wrapper.
"""
from typing import Tuple, Dict, Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import joblib


def train_random_forest(X: np.ndarray, y: np.ndarray, params: Dict[str, Any] = None) -> Tuple[RandomForestClassifier, Dict[str, Any]]:
    """Train a RandomForestClassifier on tabular data.

    X: shape (n_samples, n_features)
    y: shape (n_samples,)
    params: optional hyperparameters; if contains 'grid_search': perform small grid search
    """
    if params is None:
        params = {}

    rf = RandomForestClassifier(n_estimators=params.get('n_estimators', 100),
                                max_depth=params.get('max_depth', None),
                                random_state=params.get('seed', 42),
                                n_jobs=params.get('n_jobs', -1))

    if params.get('grid_search'):
        grid = {
            'n_estimators': [50, 100],
            'max_depth': [None, 10]
        }
        gs = GridSearchCV(rf, grid, cv=3, scoring='roc_auc', n_jobs=1)
        gs.fit(X, y)
        model = gs.best_estimator_
        info = {'best_params': gs.best_params_, 'cv_results': gs.cv_results_}
    else:
        model = rf
        model.fit(X, y)
        info = {'params': model.get_params()}

    return model, info


def save_model(model: RandomForestClassifier, path: str) -> None:
    joblib.dump(model, path)
