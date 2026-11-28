"""
predictor.py - predicts wait time in a queue

xgboost, uses the features from environment.FEATURES (queue length, job types, work, slowdown etc)
if there's no model file it just uses the recent avg wait instead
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
        # list of feature rows in, waits (ms) out, never negative
        X = np.asarray(rows, dtype=np.float32)
        y = self.booster.inplace_predict(X)
        return np.maximum(y, 0.0)


def train(X, y, sample_weight=None, **params):
    # just fit xgboost, params can be overridden
    defaults = dict(n_estimators=400, max_depth=6, learning_rate=0.05,
                    subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                    objective="reg:squarederror", n_jobs=-1)
    defaults.update(params)
    model = xgb.XGBRegressor(**defaults)
    model.fit(X, y, sample_weight=sample_weight)
    return model
