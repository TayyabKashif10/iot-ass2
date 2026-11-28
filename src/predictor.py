"""
predictor.py - fog waiting-time prediction (ass1 Section 3.2, step 1).

An XGBoost regressor predicts how long an incoming operation will wait in a
fog service queue before it starts executing, from the monitoring features
defined in environment.FEATURES (queue length, mix of job types, queued work,
recently observed slowdown, reported utilisation, arrival rate, ...).

If no trained model is available, the scheduler falls back to the recent
observed average waiting time of that queue (ass1 3.2 fallback).
"""
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "wait_xgb.json"


class WaitPredictor:
    def __init__(self, path=MODEL_PATH):
        self.booster = None
        path = Path(path)
        if path.exists():
            self.booster = xgb.Booster()
            self.booster.load_model(str(path))
            self.booster.set_param({"nthread": 1})

    @property
    def available(self):
        return self.booster is not None

    def predict(self, rows):
        """rows: list of feature vectors -> predicted waits in ms (>= 0)."""
        X = np.asarray(rows, dtype=np.float32)
        y = self.booster.inplace_predict(X)
        return np.maximum(y, 0.0)


def train(X, y, sample_weight=None, **params):
    """Fit an XGBoost regressor and return the sklearn-style model."""
    defaults = dict(n_estimators=400, max_depth=6, learning_rate=0.05,
                    subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                    objective="reg:squarederror", n_jobs=-1)
    defaults.update(params)
    model = xgb.XGBRegressor(**defaults)
    model.fit(X, y, sample_weight=sample_weight)
    return model
