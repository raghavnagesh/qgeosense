"""XGBoost baseline wrapper."""
from typing import Tuple, Dict, Any
import numpy as np
from xgboost import XGBClassifier
import joblib


def train_xgboost(X: np.ndarray, y: np.ndarray, params: Dict[str, Any] = None) -> Tuple[XGBClassifier, Dict[str, Any]]:
    if params is None:
        params = {}
    model = XGBClassifier(
        n_estimators=params.get('n_estimators', 100),
        max_depth=params.get('max_depth', 6),
        learning_rate=params.get('learning_rate', 0.1),
        subsample=params.get('subsample', 0.8),
        colsample_bytree=params.get('colsample_bytree', 0.8),
        use_label_encoder=False,
        eval_metric='logloss',
        n_jobs=params.get('n_jobs', -1),
        random_state=params.get('seed', 42)
    )
    model.fit(X, y)
    info = {'params': model.get_params()}
    return model, info


def save_model(model: XGBClassifier, path: str) -> None:
    joblib.dump(model, path)
