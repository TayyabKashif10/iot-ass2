"""
run_migration_experiments.py - migration experiments: scenarios x traffic x fleet x seeds x migration approaches

initial placement is always the latency-aware scheduler (LatencyAware, 'proposed'); only the migration
approach changes. same structure as run_experiments.py, its summarize() is reused.

writes results/migration/runs.csv (one row per run), raw/ (every request), events/ (every migration),
trace/ (monitor samples, seed 1, 50 robots, main approaches only)

usage from project root:
    .venv\\Scripts\\python src\\migration\\run_migration_experiments.py --workers 6
    .venv\\Scripts\\python src\\migration\\run_migration_experiments.py --approaches proposed --scenarios mixed --dt 10 50 100 200
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import pandas as pd                                   # noqa: E402

import config as C                                    # noqa: E402
import mig_config as M                                # noqa: E402
from dynamic_load import make_dynamic_workload        # noqa: E402
from extension import make_extension                  # noqa: E402
from monitor import NodeMonitor                       # noqa: E402
from policies import make_policy                      # noqa: E402
from predictor import WaitPredictor                   # noqa: E402
from run_experiments import summarize                 # noqa: E402  (same metric set)
from simulator import run                             # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / "results" / "migration"
RAW, EVT, TRC = OUT / "raw", OUT / "events", OUT / "trace"
RAW_COLS = ["rid", "robot", "kind", "t_gen", "e2e", "missed", "deadline", "A", "B", "A_final", "B_final",
            "wait1", "proc1", "wait2", "proc2", "n_mig", "mig_delay", "mig_transfer", "mig_path"]
KEY = ["scenario", "approach", "fleet", "traffic", "seed", "dt"]


def run_name(scenario, traffic, n, seed, approach, dt):
    tag = "" if dt == M.DT_MONITOR_MS else f"_dt{int(dt)}"
    return f"{scenario}_{traffic}_{n}_s{seed}_{approach}{tag}"


def migration_metrics(log, events):
    m = log[log.t_gen >= C.WARMUP_MS]
    mig = m[m.n_mig > 0]
    ev = events[events.t >= C.WARMUP_MS] if len(events) else events
    return dict(
        mig_per_1000=1000.0 * m.n_mig.sum() / len(m),
        frac_migrated=(m.n_mig > 0).mean(),
        c_mig_delay=m.mig_delay.mean(),
        mig_delay_migrated=mig.mig_delay.mean() if len(mig) else 0.0,
        e2e_migrated=mig.e2e.mean() if len(mig) else float("nan"),
        miss_migrated=mig.missed.mean() if len(mig) else float("nan"),
        n_events=len(ev),
        frac_running=(ev.phase == "running").mean() if len(ev) else 0.0,
        pingpong=int(ev.pingpong.sum()) if len(ev) else 0,
        state_kb=ev.size_kb.mean() if len(ev) else 0.0,
        est_gain=(ev.t_stay - ev.t_mig).mean() if len(ev) and ev.t_mig.notna().any() else float("nan"),
    )


def one_run(args):
    approach, scenario, n, traffic, seed, dt, save_raw = args
    C.apply_condition(M.BASE_CONDITION)
    wl = make_dynamic_workload(n, traffic, seed, scenario)
    pol = make_policy(M.INITIAL_POLICY, WaitPredictor(), seed=seed)
    want_trace = save_raw and seed == 1 and n == max(C.FLEET_SIZES) and approach in M.MAIN_APPROACHES \
        and dt == M.DT_MONITOR_MS
    ext = make_extension(approach, dt=dt, trace=want_trace)
    t0 = time.time()
    out = run(wl, pol, extension=ext)
    wall = time.time() - t0
    log = out["log"]
    events = pd.DataFrame(ext.migrator.events, columns=[
        "t", "rid", "kind", "stage", "svc", "src", "dst", "phase", "progress", "size_kb", "ckpt", "transfer",
        "restore", "t_stay", "t_mig", "score", "risk", "pingpong", "n_mig"])
    meta = dict(scenario=scenario, approach=approach, fleet=n, traffic=traffic, seed=seed, dt=dt,
                condition=M.BASE_CONDITION, policy=M.INITIAL_POLICY, wall_s=wall,
                monitor_samples=ext.monitor.n_samples, decisions=ext.migrator.n_decisions)
    row = summarize(log, out["util"], meta)
    row.update(migration_metrics(log, events))
    if save_raw:
        name = run_name(scenario, traffic, n, seed, approach, dt)
        log[RAW_COLS].to_csv(RAW / f"{name}.csv.gz", index=False)
        events.to_csv(EVT / f"{name}.csv.gz", index=False)
        if want_trace:
            pd.DataFrame(ext.monitor.trace, columns=NodeMonitor.TRACE_COLS).to_csv(TRC / f"{name}.csv.gz",
                                                                                   index=False)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approaches", nargs="+", default=list(M.APPROACHES), choices=list(M.APPROACHES))
    ap.add_argument("--scenarios", nargs="+", default=list(M.ALL_SCENARIOS), choices=list(M.ALL_SCENARIOS))
    ap.add_argument("--fleets", nargs="+", type=int, default=C.FLEET_SIZES)
    ap.add_argument("--traffic", nargs="+", default=C.TRAFFIC_MODES)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.EVAL_SEEDS)
    ap.add_argument("--dt", nargs="+", type=float, default=[M.DT_MONITOR_MS], help="monitoring period(s), ms")
    ap.add_argument("--out", default=str(OUT / "runs.csv"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-raw", action="store_true")
    a = ap.parse_args()

    for d in (RAW, EVT, TRC):
        d.mkdir(parents=True, exist_ok=True)
    jobs = [(p, s, n, t, sd, dt, not a.no_raw) for s in a.scenarios for t in a.traffic for n in a.fleets
            for sd in a.seeds for dt in a.dt for p in a.approaches
            # static (no dynamic load) is only a reference: no ablations there
            if not (s == "static" and p not in M.MAIN_APPROACHES)]
    print(f"{len(jobs)} runs on {a.workers} workers ...", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one_run, jobs), 1):
            rows.append(r)
            print(f"[{i:3d}/{len(jobs)}] {r['scenario']:9s} {r['traffic']:6s} n={r['fleet']:2d} seed={r['seed']} "
                  f"dt={r['dt']:5.0f} {r['approach']:24s} mean={r['mean_e2e']:8.1f} ms  p95={r['p95_e2e']:8.1f} ms  "
                  f"miss={100*r['miss_rate']:5.1f}%  mig/1000={r['mig_per_1000']:6.1f}", flush=True)
    order = ["scenario", "traffic", "fleet", "approach", "dt", "seed"]
    df = pd.DataFrame(rows).sort_values(order)
    out = Path(a.out)
    if out.exists():                       # keep old rows, so runs can be added later (like run_experiments)
        old = pd.read_csv(out)
        old = old.merge(df[KEY], on=KEY, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([old, df]).sort_values(order)
    df.to_csv(out, index=False)
    print(f"saved {out}  ({time.time() - t0:.0f} s)")
    show = df.groupby(["scenario", "traffic", "fleet", "approach", "dt"])[
        ["mean_e2e", "p95_e2e", "miss_rate", "mig_per_1000"]].mean()
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
