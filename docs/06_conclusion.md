# 6. Conclusion

We implemented the predictive, latency-aware fog scheduler from Assignment 1 in Python. The system is simulated with SimPy: robots, Wi-Fi APs, a wired backbone and four heterogeneous fog nodes, each with separate perception and coordination queues. For every IoT request, the scheduler estimates the end-to-end latency (Eq. 1) of all 16 single-node and split placements. It uses an XGBoost waiting-time predictor and mobility-aware return estimates, picks the minimum (Eq. 3), and checks the deadline.

We evaluated it in 16 cases: four realistic operating conditions (heavy task mix, a periodically degraded node, a node failure, all combined) × normal/burst traffic × 30/50 robots. On identical workloads, compared with the original nearest-compatible-node design:

- **Mean end-to-end latency fell by 68.2 % on average** (28.9–99.0 %), and **p95 latency by 78.3 %**.
- **Deadline misses fell** from 12.7–56.5 % of requests to **0.2–5.6 %**.
- The proposed scheduler's mean latency stayed between **62 and 99 ms** in every case. The baseline ranged from 87 ms to 9.6 s, and saturated completely in the hardest cases.
- It also beat the other simple strategies: **23.3 % faster than least-loaded** and **36.6 % faster than round robin**. It had the lowest mean latency, p95 latency and miss rate in every case.
- A scheduling decision takes **under 1 ms**, which is negligible next to the latency it saves.

The gains come from two effects. First, the scheduler avoids overloaded, degraded or failed nodes. Second, it splits perception and coordination so each runs on suitable hardware: perception on the GPU node, coordination on a lightly loaded node nearby.

The ablation shows that latency-aware selection with split placement is what matters. Split placement alone accounts for 5 points of the gain and a five-fold reduction in deadline misses. The ML wait predictor is far more accurate than a rule-based estimate, but adds only about ±1 % end to end. It helps most with a heavy task mix, and only after the feedback-retraining loop that Assignment 1 describes. Mobility awareness had no measurable effect at these robot speeds and cell sizes.

Overall, the results support the claim of Assignment 1: selecting fog nodes by **predicted end-to-end response time instead of proximity** substantially and robustly reduces IoT request latency. The improvement is largest exactly when the simple design breaks down.
