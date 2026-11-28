"""
run_experiments.py - run scenarios x policies x seeds on identical workloads.

Outputs
    results/raw/<traffic>_<fleet>_s<seed>_<policy>.csv.gz   per-request logs
    results/runs.csv                                         one row of metrics per run

Usage (from the project root):
    .venv\\Scripts\\python src\\run_experiments.py                    # everything
    .venv\\Scripts\\python src\\run_experiments.py --policies nearest  # baseline only
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                                   # noqa: E402
from policies import make_policy                     # noqa: E402
from predictor import WaitPredictor                  # noqa: E402
from simulator import run                            # noqa: E402
from workload import make_workload                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"

ALL_POLICIES = ["nearest", "least_loaded", "round_robin", "proposed",
                "proposed_no_ml", "proposed_no_split", "proposed_no_mobility", "proposed_round1"]
COMPONENTS = ["sense", "upload", "schedule", "forward", "wait1", "proc1",
              "inter_fog", "wait2", "proc2", "ret", "handover"]


def summarize(log, util, meta):
    m = log[log.t_gen >= C.WARMUP_MS]
    route = m[m.kind == "route"]
    row = dict(meta)
    row.update(
        n_requests=len(m),
        mean_e2e=m.e2e.mean(), p50_e2e=m.e2e.median(),
        p95_e2e=m.e2e.quantile(0.95), p99_e2e=m.e2e.quantile(0.99),
        mean_e2e_route=route.e2e.mean(), p95_e2e_route=route.e2e.quantile(0.95),
        mean_e2e_inventory=m[m.kind == "inventory"].e2e.mean(),
        mean_completion=m.completion.mean(),
        miss_rate=m.missed.mean(), miss_rate_route=route.missed.mean(),
        split_frac=route.split.mean() if len(route) else 0.0,
        handover_frac=(m.handover > 0).mean(),
        risk_frac=m.deadline_risk.mean(),
        sched_wall_us=m.sched_wall_us.mean(),
    )
    for c in COMPONENTS:
        row[f"c_{c}"] = m[c].mean()
    if m.predicted.notna().any():
        p = m.dropna(subset=["predicted"])
        row["pred_abs_err"] = (p.predicted - p.e2e).abs().mean()
    for (node, svc), u in util.items():
        row[f"util_{node}_{svc}"] = u
    return row


def one_run(args):
    policy_name, n, traffic, seed, save_raw, condition = args
    C.apply_condition(condition)
    wl = make_workload(n, traffic, seed)
    pred = WaitPredictor()
    pol = make_policy(policy_name, pred, seed=seed)
    t0 = time.time()
    out = run(wl, pol)
    meta = dict(condition=condition, policy=policy_name, fleet=n, traffic=traffic, seed=seed,
                wall_s=time.time() - t0)
    if save_raw:
        out["log"].to_csv(RAW / f"{condition}_{traffic}_{n}_s{seed}_{policy_name}.csv.gz", index=False)
    return summarize(out["log"], out["util"], meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=ALL_POLICIES)
    ap.add_argument("--fleets", nargs="+", type=int, default=C.FLEET_SIZES)
    ap.add_argument("--traffic", nargs="+", default=C.TRAFFIC_MODES)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.EVAL_SEEDS)
    ap.add_argument("--conditions", nargs="+", default=list(C.CONDITIONS), choices=list(C.CONDITIONS))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs.csv"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-raw", action="store_true")
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(p, n, t, s, not a.no_raw, c) for c in a.conditions for t in a.traffic
            for n in a.fleets for s in a.seeds for p in a.policies]
    print(f"{len(jobs)} runs on {a.workers} workers ...", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one_run, jobs), 1):
            rows.append(r)
            print(f"[{i:3d}/{len(jobs)}] {r['condition']:9s} {r['traffic']:6s} n={r['fleet']:2d} seed={r['seed']} "
                  f"{r['policy']:22s} mean={r['mean_e2e']:8.1f} ms  p95={r['p95_e2e']:8.1f} ms  "
                  f"miss={100*r['miss_rate']:5.1f}%", flush=True)
    order = ["condition", "traffic", "fleet", "policy", "seed"]
    df = pd.DataFrame(rows).sort_values(order)
    # merge with existing results so that runs can be added incrementally
    out = Path(a.out)
    if out.exists():
        old = pd.read_csv(out)
        key = ["condition", "policy", "fleet", "traffic", "seed"]
        old = old.merge(df[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([old, df]).sort_values(order)
    df.to_csv(out, index=False)
    print(f"saved {out}  ({time.time() - t0:.0f} s)")
    show = df.groupby(["condition", "traffic", "fleet", "policy"])[["mean_e2e", "p95_e2e", "miss_rate"]].mean()
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
