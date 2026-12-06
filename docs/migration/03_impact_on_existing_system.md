# 3. Impact on the existing (Assignment 2) system

This section isolates the migration module. It covers what it changes in the A2 system, what it does *not* change, and how its results relate to the A2 results. All numbers come from `results/migration/summary.md`.

## 3.1 Code: what was touched in A2

Only two A2 files were edited, with 29 lines added and 9 removed. Both edits are optional hooks:

| File | Change | Effect when the module is not used |
|---|---|---|
| `src/environment.py` | `FogCluster.__init__(env, seed, queue_cls=None)`: the queue class can be replaced | none: the default is A2's `ServiceQueue` |
| `src/simulator.py` | `run(..., extension=None)` plus 4 hook calls: `make_cluster`, `start`, `execute_stage` (for O1 and O2), `annotate` | none: every hook sits behind `if ext is None`, which keeps the original A2 lines word for word |

Not touched: `config.py`, `workload.py`, `policies.py` (the A2 scheduler), `predictor.py`, the trained XGBoost model, `run_experiments.py`, `analyze.py` and `demo.py`. The migration module *reads* the A2 config and *calls* A2 functions (2.2). It never modifies them.

**Regression proof.** After the edits, A2 runs were repeated (`run_experiments.py --conditions degraded --fleets 50 --traffic burst --seeds 1 --policies nearest proposed`) and compared with the stored A2 `results/runs.csv`. **Every metric matched with a difference of exactly 0.0**: mean, p50, p95 and p99 latency, misses, every latency component, utilisation of all 8 services, and prediction error. The A2 results and docs therefore remain valid as they are.

## 3.2 Execution engine: the one modelling difference

The A2 `ServiceQueue.execute()` fixes a job's processing time when the job *starts*: `work / speed × slowdown(t_start) × noise`. That was fine for A2, where only placement mattered. It is wrong for A3: a load spike that begins during a job would never reach it, and no node could become overloaded *while executing your task*, which the assignment requires.

The A3 `PreemptibleQueue` (a subclass) therefore runs a job progressively. Its rate, `speed / (slowdown(t) × noise)`, is re-evaluated at every change of the slowdown, so the result is exact rather than time-stepped. Two consequences:
- The engine reproduces A2's processing time **exactly** when the slowdown is constant during the job (check 1 in 2.5, equal to 1e-9 ms).
- The effect of the new engine on the A2 scheduler is **negligible**. In the same A2 setting (no dynamic load, no migration), the A3 engine gives the A2 mean latency to within 0.1 ms (table 3.4, first two columns: 79.0 vs 79.1, 82.6 vs 82.6, 86.7 vs 86.7, 93.8 vs 93.8 ms).

**All A3 approaches, including "no migration", run on this engine.** The comparison between them is therefore apples to apples, and none of the gain comes from the engine change.

## 3.3 Behaviour: what the module changes at run time

| Aspect | Assignment 2 | Assignment 3 with the migration module |
|---|---|---|
| initial placement | `LatencyAware` picks (A, B) | **unchanged**: the same `LatencyAware` |
| after placement | the task stays on A and B until done | a monitor checks the nodes every 25 ms, and tasks on overloaded nodes may be moved |
| reaction to a node that slows down | indirect only: *new* requests avoid it once finished jobs reveal the slowdown (recent service ratio) | *direct*: queued and running tasks are moved within 1–3 monitoring periods (25–75 ms) of the first slow measurement |
| information used | queue features, recent service ratio, utilisation reports every 1 s | the same, plus measured efficiency, backlog and trends every 25 ms |
| latency identity | `e2e = Σ components` | `e2e = Σ components + migration delay`, and the migration delay is counted in every result |
| scheduler's view of moved tasks | – | the reservation moves with the task, so A2's queue features (used by XGBoost) stay correct |

The two layers complement each other. A2 protects new requests from nodes that are *known* to be slow. A3 rescues the requests that were placed *before* the slowdown was known. This is why the gain depends on how fast the load changes (3.5).

## 3.4 Results: how A3 relates to the A2 numbers

All values are mean end-to-end latency in ms, for A2 condition `heavy_mix` with the A2 proposed scheduler, averaged over 5 seeds:

| Traffic, fleet | A2 result (A2 engine) | A3 engine, no dynamic load, no migration | A3 engine, no dynamic load, **proposed migration** | mixed dynamic load, no migration | mixed dynamic load, **proposed migration** |
|---|---|---|---|---|---|
| normal, 30 | 79.0 | 79.1 | 78.8 | 147.4 | 106.1 |
| burst, 30 | 82.6 | 82.6 | 82.4 | 147.3 | 110.6 |
| normal, 50 | 86.7 | 86.7 | 86.1 | 194.6 | 124.8 |
| burst, 50 | 93.8 | 93.8 | 93.1 | 212.5 | 136.5 |

![Impact on the A2 system](figures/m12_impact_on_ass2.png)

Reading the table from left to right:
1. **New engine:** no change (≤ 0.1 ms).
2. **Migration with no dynamic load:** no harm, in fact 0.2–0.7 ms better. Even in A2's own setting, the hidden ×1.0–1.8 slowdown changes every ~8 s, and the module catches a few of those changes. Basic migration, by contrast, makes A2 *worse* with no dynamic load (81.7–97.7 ms vs 79.1–93.8 ms), because it moves tasks on single noisy samples.
3. **Dynamic load:** it hurts A2 badly. The mixed scenario adds 65–119 ms to the mean, because A2 alone cannot help tasks already placed on a node that suddenly slows down.
4. **Migration under dynamic load:** it removes 57–65 % of that added latency in the mixed scenario, and 43–68 % across all scenarios (see the next table).

## 3.5 How much of the dynamic-load damage the module repairs

The A3 engine without dynamic load (`static`) is the reference. The table shows the extra mean latency each scenario causes when there is no migration, and the share of it that proposed migration removes:

| Traffic, fleet | Random background | Sudden spikes | Gradual ramps | Mixed |
|---|---|---|---|---|
| normal, 30 | +34.1 ms → 62 % recovered | +16.6 ms → 62 % | +11.3 ms → 44 % | +68.4 ms → 60 % |
| burst, 30 | +33.2 ms → 63 % | +17.6 ms → 62 % | +11.5 ms → 43 % | +64.7 ms → 57 % |
| normal, 50 | +42.9 ms → 68 % | +18.2 ms → 67 % | +11.4 ms → 45 % | +107.9 ms → 65 % |
| burst, 50 | +49.1 ms → 68 % | +17.9 ms → 66 % | +12.4 ms → 47 % | +118.7 ms → 64 % |

The module recovers the most where the load changes **abruptly**: random background tasks and sudden spikes. It recovers the least for **gradual ramps**. A ramp gives the A2 scheduler time to notice the slowdown from finished jobs and steer new work away, so fewer tasks get caught, and the remaining damage comes from capacity that is lost cluster-wide. Migration cannot create capacity. It can only move work away from where capacity was lost.

## 3.6 Cost of the module

| | No migration | Basic | Proposed |
|---|---|---|---|
| simulation wall-clock per 300 s run | 11.9 s | 12.2 s | 14.9 s |
| stay-or-move evaluations per run | 0 | 3,018 | 5,382 |
| migrations per 1000 requests (average of the 4 scenarios) | 0 | 320 | 83 |
| mean migration delay of a migrated request | – | 5.7–5.9 ms | 4.7–5.1 ms |

- About 3 s of the proposed approach's extra wall-clock comes from the per-task cost evaluation, which includes an XGBoost call. That is about 0.5 ms of real time per evaluation, smaller than the 25 ms monitoring period.
- In a deployment, the monitor would also send a small status message every Δt. At 25 ms this is the dominant overhead, and the Δt study (04 §4.6) shows how to trade it off.
- Migration itself costs about 5 ms per move: 0.7–0.9 ms checkpoint, about 3 ms transfer of about 70 KB over the 1 Gbps inter-fog link, and about 0.7 ms restore. That is small against the 88 ms a migrated request saves on average (281 → 193 ms, 04 §4.4).
