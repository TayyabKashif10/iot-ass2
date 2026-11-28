# 1. Summary of the technique proposed in Assignment 1

**System.** A warehouse runs a fleet of autonomous mobile robots. These robots carry cameras, LiDAR and odometry, plus an embedded controller. They connect to the warehouse network over Wi-Fi through 3 access points (APs). Several heterogeneous local **fog servers** sit behind a wired backbone, and a cloud service stores history and trains models offline. When a robot detects an event, such as a blocked aisle, it sends a request with two consecutive operations:

- **O1, perception:** interpret the reduced sensor data (a GPU helps).
- **O2, coordination:** update the shared map or inventory, or compute a new route.

**Baseline (ass1 §1.2).** The robot sends the whole request to the *nearest compatible fog node*, meaning the one serving its current Wi-Fi zone. That node runs O1 and O2 and returns the result.

**Why the baseline is insufficient (ass1 §1.3).** Proximity is not response time. Robots cluster in busy aisles, so one node builds a long queue while others sit idle. Nodes also differ in CPU/GPU capability and in which services they have loaded. And a robot may move to another AP while its request is being processed.

**Proposed technique (ass1 §3).** An online scheduler predicts the end-to-end latency of every feasible placement and picks the fastest:

```
T_total(p) = T_sense/edge + T_upload + T_forward + T_queue + T_process + T_inter-fog + T_return + T_schedule   (Eq. 1)
T_transmission ≈ S / B                                                                                    (Eq. 2)
p* = argmin_{p in P} T_total(p)                                                                           (Eq. 3)
```

- Placements are **single-node** (robot → A runs O1 and O2 → robot) or **split** (robot → A runs O1 → B runs O2 → robot). A split is chosen only when the queue and processing time it saves outweighs the extra inter-fog transfer.
- **Queue waiting time** is predicted by a small **XGBoost** regressor. Its inputs are queue length, queued work, utilisation, request type, and recent arrival and service times. When the model is unavailable, the scheduler falls back to the recent mean wait.
- **Execution and communication** are estimated from recent measurements and data sizes. Model setup cost is added when a service is not preloaded on a node.
- **Mobility:** the robot's planned route predicts which AP will receive the result, and the handover penalty that comes with a change of AP.
- **Deadline check:** if even p* is predicted to miss the deadline, a deadline-risk alert is raised. The request is not delayed.
- **Feedback:** the actual waits, processing times and delays are logged and used to retrain the predictor (ass1 §5.3 step 7).

**Selection criteria (ass1 Table 2):** queue and workload, processing capability, network delay, inter-fog communication cost, robot mobility, and capacity and deadline.

**Evaluation plan (ass1 §6, Eq. 4):** compare against nearest-node (primary), least-loaded and round-robin. Also run ablations that disable the ML prediction, the split and mobility awareness. Metrics are mean and p95 end-to-end latency, task completion time, deadline-miss rate, utilisation and scheduling overhead, with

```
Latency reduction (%) = (Baseline mean latency − Proposed mean latency) / Baseline mean latency × 100   (Eq. 4)
```
