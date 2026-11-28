"""
train_predictor.py - trains the xgboost wait model and compares to 2 simple guesses
(queue len * mean service, and recent avg wait)

split by seed. 101,102 train, 103 test so the test is a simulation it hasnt seen

outputs: models/wait_xgb.json, results/predictor_metrics.json, results/predictor_test.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                        # noqa: E402
from environment import FEATURES          # noqa: E402
from predictor import MODEL_PATH, train   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def metrics(y, p, w):
    return dict(MAE_ms=float(mean_absolute_error(y, p, sample_weight=w)),
                RMSE_ms=float(np.sqrt(np.average((y - p) ** 2, weights=w))),
                R2=float(r2_score(y, p, sample_weight=w)))


def main():
    full = pd.read_csv(ROOT / "data" / "train.csv")
    # round 1 model only uses round 1 rows, final one uses everything
    for rnd in sorted(full["round"].unique()):
        fit(full[full["round"] <= rnd], int(rnd), final=(rnd == full["round"].max()))


def fit(df, rnd, final):
    tr = df[df.seed.isin(C.TRAIN_SEEDS[:2])]
    te = df[df.seed == C.TRAIN_SEEDS[2]]
    print(f"train rows {len(tr)}, test rows {len(te)}")

    model = train(tr[FEATURES].values, tr.wait.values, sample_weight=tr.weight.values)
    p = np.maximum(model.predict(te[FEATURES].values), 0)

    res = {
        "xgboost": metrics(te.wait.values, p, te.weight.values),
        "rule_queue_len_x_mean_service": metrics(te.wait.values, te.est_queue_len.values, te.weight.values),
        "fallback_recent_mean_wait": metrics(te.wait.values, te.est_recent_wait.values, te.weight.values),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "feature_importance_gain": {
            k: float(v) for k, v in
            model.get_booster().get_score(importance_type="gain").items()},
    }
    # xgboost calls them f0, f1.. so rename
    imp = res["feature_importance_gain"]
    if imp and all(k.startswith("f") and k[1:].isdigit() for k in imp):
        res["feature_importance_gain"] = {FEATURES[int(k[1:])]: v for k, v in imp.items()}

    MODEL_PATH.parent.mkdir(exist_ok=True)
    if final:
        model.get_booster().save_model(str(MODEL_PATH))
    if rnd == 1:      # keep round 1 copy to compare later
        model.get_booster().save_model(str(MODEL_PATH.with_name("wait_xgb_round1.json")))
    (ROOT / "results").mkdir(exist_ok=True)
    if final:
        with open(ROOT / "results" / "predictor_metrics.json", "w") as f:
            json.dump(res, f, indent=2)
    if rnd == 1:
        with open(ROOT / "results" / "predictor_metrics_round1.json", "w") as f:
            json.dump(res, f, indent=2)
    print(f"--- round {rnd} model ---")
    if not final:
        return
    out = te[["wait", "est_queue_len", "est_recent_wait", "service", "kind", "policy", "condition", "weight"]].copy()
    out["xgb"] = p
    out.to_csv(ROOT / "results" / "predictor_test.csv", index=False)

    for k in ("xgboost", "rule_queue_len_x_mean_service", "fallback_recent_mean_wait"):
        m = res[k]
        print(f"{k:32s} MAE={m['MAE_ms']:8.2f} ms  RMSE={m['RMSE_ms']:8.2f}  R2={m['R2']:.3f}")
    print("saved", MODEL_PATH)


if __name__ == "__main__":
    main()
