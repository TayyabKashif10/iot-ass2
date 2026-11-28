"""
generate_training_data.py - makes the logs we train the wait predictor on

uses training seeds only (not the eval ones) and skips "complex" completely.
3 policies so we get easy, medium and overloaded queues:
    random, nearest, proposed_no_ml

logs queue features + the wait that really happened -> data/train.csv

two rounds, order matters:
    python src/generate_training_data.py
    python src/train_predictor.py
    python src/generate_training_data.py --round 2
    python src/train_predictor.py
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
    # round 2 uses the round 1 model, we want to see its mistakes
    pred = WaitPredictor(MODEL_PATH.with_name("wait_xgb_round1.json")) if policy == "proposed" else None
    out = run(wl, make_policy(policy, pred, seed=seed), record_training=True)
    df = out["training"]
    df["policy"], df["fleet"], df["traffic"], df["seed"] = policy, n, traffic, seed
    df["condition"] = condition
    return df


def main():
    # --round 2 = feedback thing. run proposed w/ round 1 model, log it, add to training set
    rnd = 2 if "--round" in sys.argv and sys.argv[sys.argv.index("--round") + 1] == "2" else 1
    policies = POLICIES if rnd == 1 else ["proposed"]
    jobs = [(p, n, t, s, c) for p in policies for c in C.TRAIN_CONDITIONS for n in C.TRAIN_FLEETS
            for t in C.TRAFFIC_MODES for s in C.TRAIN_SEEDS]
    t0 = time.time()
    with Pool(6) as pool:
        parts = pool.map(job, jobs)
    df = pd.concat(parts, ignore_index=True)
    # too many zero wait rows, throw most away
    zero = df.wait <= 0.0
    df["weight"] = 1.0
    keep0 = df[zero].sample(frac=0.3, random_state=0).copy()
    keep0["weight"] = 1.0 / 0.3                 # weight back up so its not biased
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
