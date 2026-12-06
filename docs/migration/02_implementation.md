# 2. Python implementation and working procedure

## 2.1 Design principle: an extension, not a rewrite

The migration module lives in its own package, **`src/migration/`**. The existing code is reused as it is. Two existing files received **small, optional hook points**. With the hooks unused, the static-placement system runs exactly as before, and the static-placement results reproduce bit for bit (see 03 §3.1).

```
src/                          (static-placement simulator, reused)
  config.py  workload.py  environment.py*  simulator.py*  policies.py  predictor.py  run_experiments.py ...
src/migration/                (migration module, new)
  mig_config.py      dynamic_load.py    engine.py      monitor.py     detectors.py
  node_selection.py  migrator.py        extension.py
  run_migration_experiments.py   analyze_migration.py   demo_migration.py   check_migration.py
pipeline_migration.sh
                              * = small optional hook only (03 §3.1)
```

The module plugs in through one argument:

```python
from simulator import run                      # fog simulator
from policies import make_policy               # placement scheduler (initial placement)
from dynamic_load import make_dynamic_workload # migration module
from extension import make_extension           # migration module

wl  = make_dynamic_workload(50, "burst", seed=1, scenario="mixed")
out = run(wl, make_policy("proposed", predictor), extension=make_extension("proposed"))
```

`extension=None`, the default, is the static-placement system. `make_extension("none")` is the static-placement system on the preemptive execution engine without migration. `make_extension("basic")` and `make_extension("proposed")` are the two migration approaches.

## 2.2 Modules of `src/migration/`

| File | Role | Reuses from the existing code |
|---|---|---|
| `mig_config.py` | Every migration parameter: Δt, detector thresholds, cost weights, task-state sizes, checkpoint and restore times, scenario definitions, and the approach registry (`APPROACHES`). `config.py` is not changed | the base condition via `config.apply_condition` |
| `dynamic_load.py` | Dynamic load (1.5). `make_dynamic_workload()` builds the normal base workload, then wraps each node's slowdown in a `DynamicLoadProfile` (base slowdown × load factor, with `next_change()`) | `workload.make_workload`, `SlowdownProfile` |
| `engine.py` | `PreemptibleQueue`, a **subclass** of the non-preemptive `ServiceQueue`. It runs a task *progressively*, integrating the remaining work exactly across every change of the slowdown, so a spike in the middle of a job slows it down. It can be interrupted while waiting or running, keeping the progress, and keeps the counters the monitor reads. `TaskState` holds one stage of one request | `ServiceQueue` (features, reservations, status reports), `Job` |
| `monitor.py` | `NodeMonitor`: a SimPy process sampling every Δt (utilisation, queue length, backlog, efficiency EWMA, response time) and keeping a short history for trends and stability risk | |
| `detectors.py` | `TrendDetector` (proposed) and `ThresholdDetector` (basic) turn samples into overload flags (1.2) | |
| `node_selection.py` | `CostModel` holds the stay and move estimates M1–M2. `ProposedSelector` implements M3–M5. `BasicSelector` picks the least loaded node | `LatencyAware._waits` (XGBoost), `LatencyAware._return_estimate` (mobility), `inter_fog_ms`, `node_online` |
| `migrator.py` | `Migrator.execute_stage()` runs one stage on the engine and resumes it elsewhere after a migration. `on_tick()` makes the decisions after every monitor sample. `_procedure()` performs the migration (1.4) | |
| `extension.py` | `MigrationExtension` implements the 4 simulator hooks and wires the monitor, detector, selector and migrator together | `FogCluster` |
| `run_migration_experiments.py` | Runs scenarios × traffic × fleets × seeds × approaches (and Δt values) in parallel. Writes `results/migration/runs.csv`, plus per-request (`raw/`), per-migration (`events/`) and monitor (`trace/`) logs | `run_experiments.summarize` (same metric set) |
| `analyze_migration.py` | Tables (`results/migration/summary.md`, CSVs) and figures (`docs/migration/figures/m*.png`) | |
| `demo_migration.py` | Step-by-step trace of one overload and one migration, for the screenshots (`results/migration/demo_output.txt`, `m05` Gantt chart) | |
| `check_migration.py` | Automatic sanity checks (2.5) | |

## 2.3 The four hook points (`simulator.run`)

| Hook | Called | The migration module's implementation |
|---|---|---|
| `make_cluster(env, seed, workload)` | instead of `FogCluster(env, seed)` | `FogCluster(env, seed, queue_cls=PreemptibleQueue)`, plus monitor and migrator objects |
| `start(env, cluster, workload, policy)` | before `env.run()` | starts the monitor process and registers the migrator as a listener on it. Binds the placement policy's estimators to the cost model |
| `execute_stage(req, key, node, svc, work, noise, next_node, ap0)` | instead of `ServiceQueue.execute()` for O1 and O2 | `Migrator.execute_stage()`, which returns `(wait, proc, final_node)`. The simulator uses `final_node` for the inter-fog transfer and the return |
| `annotate(rec, req, a, b)` | before a request's log row is saved | adds `n_mig`, `mig_delay`, `mig_ckpt`, `mig_transfer`, `mig_restore`, `A_final`, `B_final`, `mig_path` |

## 2.4 Working procedure of one request with migration

Steps 1–5 are the static-placement procedure (`../02_implementation.md` §2.4). Steps 6–9 are new.

1. **Sense and upload** over the robot's current AP.
2. **Initial placement:** `LatencyAware` estimates all 16 (or 4) placements (Eq. 1), picks the minimum (Eq. 3), and reserves capacity on A and B.
3. **Forward** to A.
4. **Arrive at the node:** `Migrator.execute_stage()` creates a `TaskState` and calls `PreemptibleQueue.serve()`. The task waits for the worker, then runs in steps between slowdown changes:
   ```
   rate = speed / (slowdown(t) · noise)   # work-ms per ms
   ```
   This gives exactly the non-preemptive processing time when the slowdown stays constant.
5. **Monitor** (every Δt, in parallel): sample all queues → update efficiency, backlog and trends → `TrendDetector` sets the flags.
6. **Decide** (`Migrator.on_tick`, right after each sample): for each task on a flagged queue, back of the queue first, `ProposedSelector.choose()` computes `T_stay` and the candidate table, and applies M3–M5.
7. **Migrate** (if M5 holds):
   - move the reservation to n*
   - interrupt the stage process: `serve()` returns `"preempted"` with the progress kept
   - run `_procedure()`: checkpoint, then transfer, then restore
   - `serve()` again on n* with the remaining work
8. **Continue:** if O1 moved, its result goes from the new node to B. If O2 moved, the result returns from the new node to the robot's *current* AP, with a handover penalty if the AP changed.
9. **Log:** every latency component plus the migration delay is logged per request, and every migration as an event (time, task, source → target, waiting or running, progress, KB moved, cost terms, estimated `T_stay` and `T_mig`, ping-pong flag).

## 2.5 Correctness checks (`check_migration.py`, run by the pipeline)

| # | Check | Result |
|---|---|---|
| 1 | engine gives the same processing time as the non-preemptive `ServiceQueue.execute()` under a constant slowdown (3 node/service types) | identical to 1e-9 ms |
| 1b | a ×4 slowdown that starts mid-job slows the rest of the job (20 ms at ×1 + 20 ms of work at ×4 = 100 ms) | 100.000 ms |
| 2 | interrupt + resume on an identical node keeps all progress | 10.00 + 53.00 = 63.000 ms (uninterrupted 63.000 ms) |
| 3 | `none` with and without the monitor gives identical latencies (the monitor only observes) | max difference 0 ms |
| 4 | the same seed twice gives identical logs | identical |
| 5 | `e2e` = sum of components + migration delay, for every approach | max error ≈ 1e-11 ms |
| 6 | every approach serves the same requests | same request ids |

There is also the static-placement regression check: static-placement runs are bit-identical after the hook edits (03 §3.1).
