# CS335 Assignment 2: Latency-Aware Fog Scheduling (Python implementation)

This folder documents the implementation of the scheduler proposed in Assignment 1, *Predictive, Mobility-Aware Fog Scheduling for Autonomous Warehouse Robot Fleets* (`ass1.pdf`). The PDF report can be written from these files.

## The answer: how much did the optimization help?

**Across 16 test cases, the proposed latency-aware scheduler reduced mean end-to-end latency by 68.2 % on average compared with the nearest-node baseline.** The range was 28.9–99.0 %. The 16 cases are 4 warehouse operating conditions × 2 traffic patterns × 2 fleet sizes, with 5 seeds each.

| Compared with | Mean-latency reduction (average of 16 cases) |
|---|---|
| **Nearest node** (the baseline of Assignment 1) | **68.2 %** (p95 latency: **78.3 %**) |
| Round robin | 36.6 % |
| Least loaded (the strongest simple alternative) | 23.3 % |

- **Deadline misses** fell from 12.7–56.5 % of requests (baseline) to **0.2–5.6 %**.
- **Mean latency** under the proposed scheduler stayed between **62 and 99 ms** in every case. The baseline ranged from 87 ms to 9.6 s.
- **Best method in every case:** the proposed scheduler had the lowest mean latency, p95 latency and deadline-miss rate in all 16.

![Latency reduction](figures/fig01_latency_reduction.png)

| Condition | What it represents | Reduction vs nearest | vs least loaded | Deadline misses (nearest → proposed) |
|---|---|---|---|---|
| Heavy task mix | 10 % heavy LiDAR remap jobs mixed with route and inventory requests | 65.9 % | 22.5 % | 34.3 % → 1.6 % |
| Degraded node | the hotspot node F2 slows ×3 for 20 s of every minute (background job) | 80.4 % | 24.2 % | 30.1 % → 0.7 % |
| Node failure | F2 is unavailable from 100 s to 200 s | 45.6 % | 20.7 % | 22.4 % → 0.5 % |
| Complex | heavy mix + F3 degraded + F2 failure | 81.0 % | 25.7 % | 41.1 % → 3.1 % |
| **All 16 cases** | | **68.2 %** | **23.3 %** | |

**Suggested one-sentence answer for the report:** *The proposed latency-aware scheduler reduced mean end-to-end latency by 68 % on average (p95: 78 %) compared with nearest-node selection. It cut deadline misses from up to 57 % to below 6 %, and stayed 23 % faster than a least-loaded scheduler.*

**Caveat.** In 4 of the 16 cases, the nearest-node baseline **saturates**: its queue grows for the whole run and its mean latency reaches seconds. The 97–99 % reductions in those cases mean "the baseline collapses while the proposed scheduler stays below 100 ms". They are not precise improvement factors. See 05 §5.2.

## What produces the gain

- **Latency-aware selection plus split placement.** Perception goes to the GPU node, coordination to a lightly loaded node, and long or degraded queues are avoided. This produces nearly all of the gain (fig07, fig08).
- **Split placement alone is worth about 5 points of the 68 %.** Without it, deadline misses rise from 1.5 % to 7.2 %.
- **The ML wait predictor adds about ±1 %** over a rule-based estimate. It helps most with the heavy task mix, and only after the feedback-retraining round.
- **Mobility awareness** has no measurable effect at these robot speeds.

## Document index

| File | Contents (maps to the report section) |
|---|---|
| `01_technique_summary.md` | Brief summary of the Assignment-1 technique |
| `02_implementation.md` | Python implementation, module by module, and the working procedure |
| `03_baseline.md` | Baseline definition and baseline results (established first) |
| `04_proposed.md` | Proposed scheduler, ML predictor training (two rounds), Table 3 replay, live demo |
| `05_experiments_results.md` | Experimental setup, all results and figures, analysis, ablation, limitations |
| `06_conclusion.md` | Conclusion |
| `screenshots_todo.md` | Which code and outputs to screenshot for the report |
| `figures/` | 13 figures (PNG, 160 dpi) |
| `../results/summary.md` | Auto-generated tables (the source of every number here) |

## How to reproduce (from the project root `e:\courses\iot\ass2`)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
bash pipeline.sh       # Git Bash: runs everything from scratch, about 30 min on a 16-thread laptop
```
`pipeline.sh` runs, in order:
1. the baseline
2. ML training data, round 1, then training
3. the feedback round 2, then retraining
4. all other policies
5. `demo.py`
6. `analyze.py`

Individual steps can be run on their own, for example `python src/run_experiments.py --workers 6 --conditions degraded --policies nearest proposed`. Use `--workers 6`, because more workers ran out of memory. The GPU is not needed: XGBoost trains in under a minute on the CPU.
