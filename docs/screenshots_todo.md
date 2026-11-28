# Screenshots to take for the PDF report

## Code (the assignment requires "screenshots of the implemented Python code")
| # | File and section | Why |
|---|---|---|
| 1 | `src/config.py`: `FOG_NODES`, `TASK_TYPES`, `HEAVY_TASK_TYPES`, `CONDITIONS` | system parameters and operating conditions |
| 2 | `src/environment.py`: `tx_ms`, `upload_ms`, `forward_ms`, `inter_fog_ms`, `return_ms` | Eq. 2 and the network model |
| 3 | `src/environment.py`: `ServiceQueue.features()` and `execute()` | monitoring, ML features, fog execution |
| 4 | `src/simulator.py`: `handle(req)` | the request path, i.e. Eq. 1 stage by stage |
| 5 | `src/policies.py`: `node_online`, `home_node`, `NearestNode` | the baseline |
| 6 | `src/policies.py`: `LatencyAware.estimate_candidates()`, `select()`, `decide()` | **the proposed technique** (Eq. 1 and Eq. 3, deadline check) |
| 7 | `src/predictor.py` and `src/train_predictor.py` (`fit`) | the XGBoost predictor |
| 8 | `src/run_experiments.py`: `summarize()` | the metrics |

## Execution and output (the assignment requires "screenshots of program execution and output")
| # | Command | What to capture |
|---|---|---|
| A | `.venv\Scripts\python src\demo.py` | Part 1 (Table 3 replay, "check passed") and one or two request traces from Part 2, where the baseline takes about 2 s and the proposed scheduler about 80 ms (the text is also in `results/demo_output.txt`) |
| B | `.venv\Scripts\python src\train_predictor.py` | XGBoost against rule-based MAE and R² (takes about 1 min) |
| C | `.venv\Scripts\python src\run_experiments.py --workers 6 --conditions degraded --fleets 50 --seeds 1 --policies nearest least_loaded proposed --no-raw --out results\screenshot_runs.csv` | progress lines plus the summary table |
| D | `$env:PYTHONIOENCODING="utf-8"; .venv\Scripts\python src\analyze.py` | the headline lines and the per-case table printed at the start |

Command C writes to a separate file, so the main results are not changed.

## Figures (from `docs/figures/`, already embedded in 00 and 05)
- **Must include:**
  - fig01 (headline reduction)
  - fig02 (mean), fig03 (p95), fig04 (deadline misses)
  - fig05 (latency over time)
  - fig07 (breakdown) and fig08 (utilisation), which explain *why*
  - fig09 (ablation)
- **Good to include:**
  - fig06 (CDF)
  - fig10 (ML effect)
  - fig11 (predictor accuracy)
  - fig13 (load sensitivity)
- **Optional:** fig12 (feature importance)
