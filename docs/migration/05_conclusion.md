# 5. Conclusion

We extended the static-placement fog scheduler with a **latency-aware task migration module**. It is an added layer: the placement scheduler (`LatencyAware` with the XGBoost wait predictor) still places every request.

The module has four parts:
1. **Monitoring:** a monitor samples each fog node every 25 ms (utilisation, queue length, backlog, measured efficiency, response time).
2. **Overload detection:** a trend-based detector flags nodes whose efficiency falls below half their rated capacity or is falling fast, and queues that are congested or building up.
3. **Migration decision and next-best-node selection:** for every task on an overloaded node, a cost model reuses the end-to-end latency model. It compares staying with moving to each candidate. The comparison accounts for the candidate's load and queue, its capacity and efficiency, the inter-fog transfer of the input and the task state, the remaining work, the return to the robot's predicted AP, and a stability penalty for candidates close to overload. The task moves only if this saves at least 15 % (and 8 ms).
4. **Migration procedure:** reserve on the target, freeze, checkpoint, transfer, restore, and continue with the remaining work. The migration delay is included in all reported latencies.

We evaluated it on time-varying load (random background tasks, sudden spikes, gradual ramps, all combined), with fixed seeds, 30/50 robots and normal/burst traffic. All approaches saw identical requests and identical load, and ran on the same execution engine. Compared with no migration (the static latency-aware placement alone) and with a basic threshold-triggered, least-loaded migration:

- **Mean end-to-end latency fell by 16.8 % on average vs no migration** (5.2–35.1 %) **and by 8.4 % vs basic migration** (4.3–15.5 %). p95 latency fell by 18.3 % and 10.7 % respectively.
- Proposed migration was faster than both alternatives in **every one of the 80 paired runs**.
- **Deadline misses roughly halved** (13.8 % → 7.1 % on average).
- It removed **43–68 % of the latency that the dynamic load adds**, and up to 68 % for abrupt load changes.
- It moved **3–6× fewer tasks** than basic migration, at about 5 ms per migration (checkpoint, about 70 KB transfer, restore). Ping-pong stayed at a handful per run.
- Migrated requests improved from 281 to 193 ms on average.
- Without dynamic load, the module does no harm. The static-placement results are unchanged when the module is off, and the new engine reproduces them to within 0.1 ms.

The ablation shows that the **cost-based stay-or-move decision is what matters**: every variant of it gains about 17 %, against 9.4 % for basic migration. The stability penalty and the benefit margin cost about 0.2–0.4 points of latency, but avoid about a quarter of all migrations. Monitoring faster helps with diminishing returns (31.3 % at 10 ms, 30.5 % at 25 ms, 22.4 % at 200 ms).

The gain depends on *how* the load changes. It is largest when load changes abruptly, because tasks placed a moment earlier get caught on a node that suddenly slows down, and only migration can rescue them. It is smallest when load rises gradually, because the placement scheduler then has time to steer new work away by itself. Migration therefore **complements**, rather than replaces, latency-aware initial placement. Together they keep the system's latency close to what it would be without the disturbance.
