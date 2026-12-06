# Latency-Aware Task Migration Among Fog Nodes

This folder documents the **migration module** that extends the latency-aware fog placement scheduler (documented in `../00_README.md`). The placement scheduler still selects the initial fog node(s) for every request. The new module then monitors the nodes while tasks execute. When a node becomes overloaded, it moves the affected tasks, with their state, to the next-best node, so that the end-to-end latency stays as low as possible. The PDF report can be written from these files.

## The answer: how much does migration help?

**Across 16 test cases, the proposed migration technique reduced mean end-to-end latency, including the migration delay, by 16.8 % on average compared with no migration (the static latency-aware placement alone). It reduced it by 8.4 % compared with a basic migration approach.** The 16 cases are 4 dynamic-load scenarios × 2 traffic patterns × 2 fleet sizes, with 5 seeds each, on top of the static-placement system with the heavy task mix.

| Compared with | Mean-latency reduction (average of 16 cases) | Range |
|---|---|---|
| **No migration** (static latency-aware placement; the task stays on its node) | **16.8 %** (p95: 18.3 %) | 5.2–35.1 % |
| **Basic migration** (threshold trigger, move to the least-loaded node) | **8.4 %** (p95: 10.7 %) | 4.3–15.5 % |

- **Best in every run:** proposed migration was faster than both alternatives in all 80 paired runs.
- **Deadline misses** fell by about half: 13.8 % → 7.1 % of requests on average, and 25.2 % → 14.0 % under mixed load.
- **It repairs most of the damage the dynamic load does:** 43–68 % of the latency the load adds (03 §3.5).
- **Efficient:** it moves 3–6× fewer tasks than basic migration (83 against 320 per 1000 requests), at about 5 ms per migration.
- **No harm when nothing happens:** without dynamic load it is 0.2–0.7 ms *faster* than static placement. Basic migration makes static placement *slower* (03 §3.4).

![Latency reduction](figures/m01_latency_reduction.png)

| Scenario | What it represents | vs no migration | vs basic | Deadline misses (none → proposed) |
|---|---|---|---|---|
| Random background tasks | batch jobs arrive at random on any node, each one takes about 80 % of its CPU for about 3 s | 20.5 % | 8.2 % | 15.3 % → 6.9 % |
| Sudden spikes | a random node becomes ×3–6 slower for 2–8 s, about every 12 s | 10.8 % | 5.6 % | 8.3 % → 3.8 % |
| Gradual ramps | a random node ramps up to ×5 over 6 s, holds, then recovers | 5.3 % | 6.0 % | 6.3 % → 3.7 % |
| Mixed | all three at once | 30.5 % | 13.8 % | 25.2 % → 14.0 % |
| **All 16 cases** | | **16.8 %** | **8.4 %** | |

**Suggested one-sentence answer for the report:** *The proposed latency-aware migration reduced mean end-to-end latency, including the migration delay, by 16.8 % compared with no migration and by 8.4 % compared with basic threshold migration, halved deadline misses, and moved 3–6× fewer tasks than the basic approach.*

## What produces the gain, and how it relates to static placement

- **Fast monitoring plus a cost-based stay-or-move decision.** Every 25 ms the monitor measures each node's efficiency (actual ÷ rated processing rate). For every task on an overloaded node, the module compares the remaining latency of staying with the full latency of moving. That includes transfer of input + state, the wait and processing at the candidate, and the return to the robot's predicted AP. A stability penalty is added for nodes close to overload. This decision produces nearly all of the gain (ablation, 04 §4.7).
- **It complements latency-aware placement, it does not replace it.** The placement scheduler keeps *new* requests away from nodes that are *known* to be slow. Migration rescues the requests that were placed *before* the slowdown was known. The gain is therefore largest under abrupt load changes and smallest under gradual ones, where the placement scheduler adapts by itself.
- **Isolated:** two existing files got optional hooks (29 lines). With the module off, the static-placement system reproduces bit for bit. The preemptive execution engine changes the static-placement results by ≤ 0.1 ms (03).

## Document index

| File | Contents (maps to the report section) |
|---|---|
| `01_technique_summary.md` | **Proposed migration technique**: overload detection, migration decision, next-best-node selection, migration procedure, dynamic load |
| `02_implementation.md` | Python implementation: the `src/migration/` modules, the hook architecture, the working procedure, the correctness checks |
| `03_impact_on_existing_system.md` | **What the module changes in the static-placement system and what it does not**, the regression proof, the engine difference, how the results relate to static placement, the cost |
| `04_experiments_results.md` | Setup, all results and figures, a migration traced step by step, paired per-request analysis, Δt sensitivity, ablation, limitations |
| `05_conclusion.md` | Conclusion |
| `screenshots_todo.md` | Which code and outputs to screenshot for the report |
| `figures/` | 12 figures (m01–m12, PNG) |
| `../../results/migration/summary.md` | Auto-generated tables (the source of every number here) |

## How to reproduce (from the project root)

```bash
bash pipeline.sh             # only if starting from zero: base pipeline, creates the XGBoost model in models/
bash pipeline_migration.sh   # migration: checks, 620 runs, Δt sweep, demo, analysis (about 30 min on 6 workers)
```

The individual steps:
```bash
.venv/Scripts/python src/migration/check_migration.py          # correctness checks (PASS/FAIL)
.venv/Scripts/python src/migration/demo_migration.py           # one overload + migration traced step by step
.venv/Scripts/python src/migration/run_migration_experiments.py --workers 6 --scenarios mixed --approaches none basic proposed
.venv/Scripts/python src/migration/analyze_migration.py        # tables + figures
```

Results go to `results/migration/`: `runs.csv`, `summary.md`, per-request logs in `raw/`, per-migration logs in `events/`, monitor traces in `trace/`. The static-placement results in `results/` are not touched.
