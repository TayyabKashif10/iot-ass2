"""
generate_training_data.py - produce historical "logs" for training the
waiting-time predictor (ass1 5.3 step 7: record feedback).

The simulator is run on TRAINING seeds (never used for evaluation), for the
conditions in config.TRAIN_CONDITIONS ("complex" is held out entirely), under
three policies, so that the logs cover light, balanced and overloaded queue states:
    random          : random single/split placements mixed with nearest-node
    nearest         : the baseline (creates long queues in hot zones)
    proposed_no_ml  : rule-based latency-aware scheduler (balanced queues)

For every operation we log the queue features seen at decision time and the
waiting time it actually experienced.  Output: data/train.csv

Two rounds (run in this order):
    python src/generate_training_data.py            # round 1 (3 policies above)
    python src/train_predictor.py                   # -> round-1 model
    python src/generate_training_data.py --round 2  # proposed scheduler + round-1 model
    python src/train_predictor.py                   # -> final model (round 1 + 2 data)
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                       # noqa: E402
from policies import make_policy         # noqa: E402
from predictor import MODEL_PATH, WaitPredictor   # noqa: E402
from simulator import run                # noqa: E402
from workload import make_workload       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ["random", "nearest", "proposed_no_ml"]


def job(args):
    policy, n, traffic, seed, condition = args
    C.apply_condition(condition)
    wl = make_workload(n, traffic, seed)
    # round 2 always uses the ROUND-1 model (the model whose mistakes we want to log)
    pred = WaitPredictor(MODEL_PATH.with_name("wait_xgb_round1.json")) if policy == "proposed" else None
    out = run(wl, make_policy(policy, pred, seed=seed), record_training=True)
    df = out["training"]
    df["policy"], df["fleet"], df["traffic"], df["seed"] = policy, n, traffic, seed
    df["condition"] = condition
    return df


def main():
    # --round 2 : feedback loop.  Run the PROPOSED scheduler with the round-1
    # model on the training seeds, log what actually happened, and append it
    # to the training set (ass1 5.3 step 7, "later retraining").
    rnd = 2 if "--round" in sys.argv and sys.argv[sys.argv.index("--round") + 1] == "2" else 1
    policies = POLICIES if rnd == 1 else ["proposed"]
    jobs = [(p, n, t, s, c) for p in policies for c in C.TRAIN_CONDITIONS for n in C.TRAIN_FLEETS
            for t in C.TRAFFIC_MODES for s in C.TRAIN_SEEDS]
    t0 = time.time()
    with Pool(6) as pool:
        parts = pool.map(job, jobs)
    df = pd.concat(parts, ignore_index=True)
    # keep the file manageable: drop most of the (uninformative) zero-wait rows
    zero = df.wait <= 0.0
    df["weight"] = 1.0
    keep0 = df[zero].sample(frac=0.3, random_state=0).copy()
    keep0["weight"] = 1.0 / 0.3                 # re-weight so the model stays unbiased
    df = pd.concat([df[~zero], keep0]).sort_index()
    df["round"] = rnd
    (ROOT / "data").mkdir(exist_ok=True)
    path = ROOT / "data" / "train.csv"
    if rnd == 2:
        old = pd.read_csv(path)
        df = pd.concat([old[old["round"] == 1], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"{len(df)} training rows from {len(jobs)} runs in {time.time() - t0:.0f} s")
    print(df.groupby(["policy", "traffic"]).wait.describe().round(1).to_string())


if __name__ == "__main__":
    main()
