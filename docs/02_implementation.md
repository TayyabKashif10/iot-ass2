# 2. Python implementation and working procedure

## 2.1 Approach and tools

- **Language:** Python 3.11, in a local virtual environment (`.venv`). The pinned dependencies in `requirements.txt` are simpy 4.1.2, numpy, pandas, matplotlib, xgboost 3.2.0 and scikit-learn.
- **Simulator:** a discrete-event simulation of the warehouse IoT system, written with **SimPy**. Ass1 §6 suggested iFogSim2, a Java simulator. We implemented the equivalent model directly in Python for three reasons:
  1. The assignment requires a Python implementation.
  2. It avoids a Java build and a cross-language data pipeline.
  3. The same simulator produces the ML training data, just as iFogSim2 would have.

  iFogSim2 remains an option for future validation.
- **Fairness:** everything random that does not depend on the policy is generated once per (condition, traffic, fleet size, seed): robot trajectories, request arrivals, request sizes, service-time noise and the hidden node background load. Every policy is therefore evaluated on *exactly the same input* (common random numbers). Any difference in latency comes from the placement decisions alone.
- **Units:** milliseconds, kilobytes and Mbps throughout.

## 2.2 Modules (`src/`)

| File | Role |
|---|---|
| `config.py` | All parameters in one place: geometry, APs, fog nodes, links, task types, traffic, durations, seeds, and the four **operating conditions** (`CONDITIONS`, `apply_condition()`) |
| `workload.py` | Pre-generates robot **mobility** (piecewise-linear moves along a 90 m corridor, with pauses), each node's hidden **background slowdown**, and the **request stream** (Poisson arrivals, plus a hotspot and bursts in burst traffic) |
| `environment.py` | Network delay model (Eq. 2: `T = S/B` plus propagation, Wi-Fi contention), and the fog nodes. Each node has two FIFO services, `perc` (O1) and `map` (O2), each with one worker, plus monitoring: committed jobs, recent service ratio, recent waits, utilisation reported every 1 s |
| `simulator.py` | SimPy process for one request, following Eq. 1 stage by stage. Logs every latency component and, optionally, training rows |
| `predictor.py` | Loads and runs the XGBoost waiting-time model (`models/wait_xgb.json`) |
| `policies.py` | node availability (`node_online`, `feasible_nodes`); `NearestNode` (baseline, falls back to the nearest *available* node when its own node has failed), `LeastLoaded`, `RoundRobin`, `RandomPlacement` (training data only) and **`LatencyAware`** (proposed), with ablation flags |
| `generate_training_data.py` | Runs the simulator on *training* seeds and logs (queue features → actual wait) |
| `train_predictor.py` | Trains XGBoost, evaluates it on a held-out seed against two non-ML estimators, and saves the model and metrics |
| `run_experiments.py` | Runs conditions × traffic × fleet sizes × seeds × policies in parallel; writes `results/runs.csv` and per-request logs in `results/raw/` |
| `demo.py` | Step-by-step demonstration of the procedure (Table 3 replay plus live decisions), for screenshots |
| `analyze.py` | Tables (`results/summary.md`, CSVs) and all figures (`docs/figures/`) |
| `../pipeline.sh` | Runs the whole pipeline from scratch |

## 2.3 System model used in the simulation

**Infrastructure (ass1 Table 4: 3 APs, 4 heterogeneous fog nodes):**

| Node | Perception speed | Map speed | Notes | Nearest for |
|---|---|---|---|---|
| F1 | 1.0 (CPU) | 1.0 | | AP1 zone (0–30 m) |
| F2 | 1.0 (CPU) | 1.0 | | AP2 zone (30–60 m) |
| F3 | 0.7 (older CPU) | 0.9 | | AP3 zone (60–90 m) |
| F4 | **3.0 (GPU)** | 1.2 | server room, one hop further; map service **not preloaded** (+20 ms setup per O2) | none |

- **Background load:** each node has a hidden, time-varying slowdown factor (uniform 1.0–1.8, changing every ~8 s) that represents other services sharing the server. The scheduler cannot see it directly. It can only infer it from recently observed service times and the noisy utilisation reports.
- **Network:**
  - Wi-Fi: 30 Mbps effective per AP, shared by the robots in the zone (`B / (1 + n/20)`), plus an exponential access delay with a 2 ms mean.
  - Wired AP→node: 1–5 ms depending on the pair, 1 Gbps.
  - Inter-fog: 2 ms (+1 ms to F4), 1 Gbps.
  - A handover penalty of 30 ms applies if the robot's AP at return time differs from its AP at submission.

**Requests:**

| Type | Share (base mix) | Share (heavy mix) | Upload | O1 (perception) | O2 | Result | Deadline |
|---|---|---|---|---|---|---|---|
| route (obstruction → new route) | 60 % | 55 % | 30 KB | 35 ms nominal, 10 KB result | 25 ms | 4 KB | 150 ms |
| inventory update | 40 % | 35 % | 2 KB | none | 6 ms | 1 KB | 400 ms |
| remap (LiDAR scan → 3-D obstacle model → local map rebuild) | none | 10 % | 120 KB | 120 ms nominal, 40 KB result | 60 ms | 20 KB | 400 ms |

Nominal work is the time on a speed-1.0 node. Each request's work varies by ×0.8–1.2, and its actual service time is `work / speed × slowdown(t) × lognormal noise (σ = 0.25)`. Sensing and edge preparation take 5 ms.

**Traffic:** 0.6 requests/s per robot, with fleets of 30 and 50 robots (ass1 Table 4).
- *normal*: robots roam the whole corridor.
- *burst* ("bursts near a busy aisle", ass1 Table 4): 50 % of the robots work inside AP2's zone. Every 60 s, a 15 s blocked-aisle incident doubles their request rate.

**Operating conditions** (ass1 Table 4: task mix, "overloaded/unavailable fog nodes"). Each is a small set of parameter overrides in `config.CONDITIONS`:

| Condition | Definition |
|---|---|
| `heavy_mix` | heavy task mix (table above): 10 % LiDAR remap jobs |
| `degraded` | node **F2**, which serves the busy aisle, runs a heavy background job (backup, re-indexing) for 20 s of every 60 s and is **×3 slower** meanwhile |
| `failure` | node **F2 is unavailable** for new tasks from 100 s to 200 s; already-queued tasks still drain. The baseline then uses the nearest *available* node (lowest wired delay) |
| `complex` | all combined: heavy task mix, node **F3** degraded and node **F2** failure |

**Run length:** 300 s of simulated time per run. Requests generated in the first 10 s are excluded as warm-up, and the simulation runs until every request has completed.

**Scheduling cost (T_schedule):** modelled as 2 ms for the proposed scheduler and 0.5 ms for the simple baselines. The proposed scheduler's real Python decision time was measured at about 0.8–0.9 ms (see 05).

## 2.4 Working procedure of one request (ass1 §5.3, implemented in `simulator.py` and `policies.py`)

1. **Monitor:** every fog service keeps its committed jobs, its last 10 service ratios and waits, and a utilisation figure reported every 1 s (`environment.ServiceQueue`).
2. **Receive request:** the robot spends 5 ms on sensing and edge preparation, then uploads over the Wi-Fi of its *current* AP, with contention from the robots in that zone.
3. **Generate candidates:** keep the feasible nodes (all 4 in this setup), then form 4 single-node and 12 split placements for route requests, or 4 single-node placements for inventory requests.
4. **Estimate and compare (Eq. 1):** for each placement, sum the time already elapsed (sense + upload), T_schedule, the forward delay, the *predicted wait* (XGBoost, one batched call for all 8 queues) and *processing estimate* (nominal × recently observed slowdown) for O1 on A and O2 on B, the inter-fog transfer, and the return delay to the *predicted* AP plus any predicted handover.
5. **Select and dispatch (Eq. 3):** take the argmin and raise a deadline-risk flag if its prediction exceeds the deadline. Capacity is reserved on the chosen queues (the job counts as "committed" at once, so later decisions see it), and the request is forwarded.
6. **Execute and deliver:** O1 runs on A, the 10 KB intermediate result is sent to B, and O2 runs on B. The result goes to the robot's *actual* current AP, with a 30 ms penalty if that AP changed.
7. **Record feedback:** every component is logged, and the observed waits become training data (`generate_training_data.py`).

Every logged request satisfies `e2e = sense + upload + schedule + forward + wait1 + proc1 + inter_fog + wait2 + proc2 + return + handover`. This identity was checked, with a maximum numerical error of 1e-10 ms.
