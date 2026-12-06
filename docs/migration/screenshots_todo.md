# Screenshots to take for the Assignment-3 PDF report

## Code (key parts of the migration module)
| # | File and section | Why |
|---|---|---|
| 1 | `src/simulator.py`: the `extension` hook lines (`make_cluster`, `execute_stage`, `annotate`, `start`) | shows that migration is an **added module** plugged into the A2 simulator |
| 2 | `src/migration/dynamic_load.py`: `DynamicLoadProfile`, `_random_bg`, `_sudden`, `_gradual` | requirement 2, dynamic load with a fixed seed |
| 3 | `src/migration/engine.py`: `PreemptibleQueue.serve()` | progressive execution, freeze/checkpoint of a running task |
| 4 | `src/migration/monitor.py`: `NodeMonitor.sample()`, `stability_risk()` | requirement 3, periodic monitoring every Δt |
| 5 | `src/migration/detectors.py`: `TrendDetector.update()` | requirement 3, the overload definition |
| 6 | `src/migration/node_selection.py`: `CostModel.stay()`, `CostModel.candidates()`, `ProposedSelector.choose()` | **requirement 4, next-best-node selection** (M1–M5) |
| 7 | `src/migration/migrator.py`: `on_tick()`, `execute_stage()`, `_procedure()` | migration decision and procedure |
| 8 | `src/migration/mig_config.py`: `SCENARIOS`, `APPROACHES` | the scenarios and approaches compared |

## Execution and output
| # | Command (from the project root) | What to capture |
|---|---|---|
| A | `.venv\Scripts\python src\migration\check_migration.py` | the PASS lines (engine == A2, progress kept, identity) |
| B | `.venv\Scripts\python src\migration\demo_migration.py` | Part 2 (monitor samples → `NODE-OVERLOADED`), Part 3 (stay vs candidate table, rule → MIGRATE), Part 4 (procedure, same request with and without migration), Part 5. The text is also in `results/migration/demo_output.txt` |
| C | `.venv\Scripts\python src\migration\run_migration_experiments.py --workers 6 --scenarios mixed --fleets 30 --traffic normal --seeds 1 --approaches none basic proposed --no-raw --out results\migration\screenshot_runs.csv` | progress lines plus the summary table (about 30 s) |
| D | `$env:PYTHONIOENCODING="utf-8"; .venv\Scripts\python src\migration\analyze_migration.py` | the headline and the per-case table at the start |

Command C writes to a separate file, so the main results are not changed.

## Figures (in `docs/migration/figures/`)
- **Must include:**
  - m01 (reduction vs no migration and vs basic)
  - m02 (mean latency)
  - m05 (Gantt chart of one migrated request)
  - m06 (timeline: load → monitored efficiency → latency → migrations)
  - m11 (ablation)
  - m12 (impact on the A2 system)
- **Good to include:**
  - m03 (p95), m04 (deadline misses)
  - m07 (migration overhead)
  - m08 (paired requests)
  - m10 (Δt sensitivity)
- **Optional:** m09 (CDF)
