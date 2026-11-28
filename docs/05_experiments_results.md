# 5. Performance evaluation and analysis

## 5.1 Setup
- **Cases:** 4 operating conditions (heavy task mix, degraded node, node failure, complex; see 02 §2.3) × 2 traffic patterns (normal, burst) × 2 fleet sizes (30, 50 robots), giving **16 cases**.
- **Seeds:** 5 evaluation seeds (1–5) per case. These are separate from the ML training seeds (101–103).
- **Run length:** 300 s simulated per run, minus 10 s warm-up. That is 5,299 to 9,892 measured requests per run.
- **Policies** (all on identical workloads):

  | Policy | Kind |
  |---|---|
  | nearest node | **primary baseline** (ass1 §1.2) |
  | least loaded | baseline (ass1 §6) |
  | round robin | baseline (ass1 §6) |
  | **proposed** | the technique |
  | without ML, without split, without mobility | ablations (ass1 §6) |
  | ML before feedback retraining | analysis of the feedback loop |

  That is 8 policies × 16 cases × 5 seeds = 640 runs.
- **Metrics** (ass1 §6):
  - end-to-end latency, from sensor event to result at the robot: mean, p95 and p99
  - task completion time, from submission to the end of fog processing
  - deadline-miss rate
  - per-service utilisation
  - latency breakdown by component
  - scheduling overhead
  - prediction error
- **Headline metric:** the latency reduction of Eq. 4, computed per seed against the same seed's baseline run, then averaged.

Every number below comes from `results/summary.md`, which `src/analyze.py` generates.

## 5.2 Main result

![Latency reduction](figures/fig01_latency_reduction.png)

**Average over the 16 cases:** the proposed scheduler lowers mean latency by **68.2 % vs nearest node** (range 28.9–99.0 %), **36.6 % vs round robin** and **23.3 % vs least loaded**. p95 latency falls by **78.3 %** vs nearest node.

| Condition | Traffic, fleet | Nearest | Least loaded | Round robin | **Proposed** | vs nearest (± std) | vs least loaded | Misses nearest → proposed |
|---|---|---|---|---|---|---|---|---|
| Heavy task mix | normal, 30 | 131.6 | 104.8 | 109.0 | **79.0** | 39.9 % ± 2.7 | 24.6 % | 19.9 % → 0.6 % |
| Heavy task mix | burst, 30 | 288.5 | 107.8 | 113.0 | **82.6** | 71.2 % ± 3.0 | 23.4 % | 34.2 % → 0.9 % |
| Heavy task mix | normal, 50 | 195.4 | 110.8 | 120.6 | **86.7** | 53.6 % ± 9.2 | 21.8 % | 30.7 % → 1.7 % |
| Heavy task mix | burst, 50 | 9,628.6 † | 118.0 | 134.2 | **93.8** | 99.0 % ± 0.1 | 20.5 % | 52.2 % → 3.1 % |
| Degraded node | normal, 30 | 166.0 | 86.4 | 91.7 | **63.7** | 60.7 % ± 6.2 | 26.3 % | 19.8 % → 0.3 % |
| Degraded node | burst, 30 | 365.6 | 86.8 | 91.4 | **65.0** | 81.1 % ± 4.7 | 25.1 % | 28.6 % → 0.4 % |
| Degraded node | normal, 50 | 396.7 | 88.6 | 97.9 | **67.7** | 82.7 % ± 2.2 | 23.6 % | 25.2 % → 0.7 % |
| Degraded node | burst, 50 | 2,500.8 † | 91.3 | 101.2 | **71.2** | 97.1 % ± 0.5 | 22.1 % | 46.7 % → 1.3 % |
| Node failure | normal, 30 | 87.2 | 80.0 | 81.5 | **62.0** | 28.9 % ± 1.5 | 22.5 % | 12.7 % → 0.2 % |
| Node failure | burst, 30 | 101.1 | 81.4 | 83.2 | **64.2** | 36.4 % ± 3.7 | 21.1 % | 19.1 % → 0.3 % |
| Node failure | normal, 50 | 101.3 | 83.0 | 85.3 | **66.0** | 34.7 % ± 2.8 | 20.4 % | 20.6 % → 0.4 % |
| Node failure | burst, 50 | 419.6 | 86.9 | 89.8 | **70.6** | 82.3 % ± 4.5 | 18.7 % | 37.1 % → 1.2 % |
| Complex | normal, 30 | 229.4 | 113.5 | 182.5 | **81.9** | 63.1 % ± 8.3 | 27.8 % | 26.5 % → 1.2 % |
| Complex | burst, 30 | 344.6 | 116.1 | 176.3 | **86.2** | 74.1 % ± 5.1 | 25.7 % | 39.1 % → 2.0 % |
| Complex | normal, 50 | 804.5 † | 121.6 | 467.1 | **91.0** | 88.5 % ± 1.5 | 25.2 % | 42.4 % → 3.4 % |
| Complex | burst, 50 | 6,136.0 † | 130.6 | 449.0 | **99.3** | 98.3 % ± 0.4 | 24.0 % | 56.5 % → 5.6 % |

Latencies are mean end-to-end values in ms over 5 seeds.

† **Saturated baseline:** the hot node receives more work than it can process, so its queue grows for the whole run and mean latency reaches seconds. In these 4 cases the 88–99 % reduction should be read as *"the baseline collapses while the proposed scheduler stays below 100 ms"*, not as a precise factor. Excluding them, the average reduction over the other 12 cases is still **59.1 %** vs nearest and 23.4 % vs least loaded.

**Absolute latency, tail latency and deadline misses for all four methods:**

![Mean latency](figures/fig02_mean_latency.png)
![p95 latency](figures/fig03_p95_latency.png)
![Deadline misses](figures/fig04_deadline_misses.png)

- The proposed scheduler has the **lowest mean latency, p95 latency and deadline-miss rate in all 16 cases**.
- Its mean latency stays in a narrow band of **62–99 ms**. The other methods range from 80–131 ms (least loaded) and 82–467 ms (round robin) to 87 ms–9.6 s (nearest node).
- Its p95 latency is 108–261 ms. For comparison, least loaded reaches 152–371 ms.
- Its deadline misses are **0.2–5.6 %**, against 5.6–15.9 % for least loaded and 12.7–56.5 % for nearest node.
- Variance across seeds is small: the std of the per-seed reduction is ≤ 9.2 points, so the result is consistent between runs.

## 5.3 Robustness over time and under load

![Latency over time](figures/fig05_latency_over_time.png)

**Latency over time** (fig05, normal traffic, 50 robots):
- **Nearest node:** spikes to 1–3 s every time F2 or F3 is degraded (yellow bars) and during the F2 outage (grey band).
- **Round robin:** suffers the same spikes in the complex condition, because it keeps feeding the degraded node.
- **Least loaded:** stays flat, but about 25 % above the proposed scheduler.
- **Proposed:** stays flat at about 60–100 ms throughout. It notices the degradation through the observed slowdown and the predicted waits, and routes around it within seconds.

![CDF](figures/fig06_latency_cdf.png)

The **latency distribution** (fig06, burst traffic, 50 robots) shows that the proposed scheduler improves the whole distribution, not just the mean. Almost all of its requests finish before the 150 ms route deadline (dashed line). Under nearest node, 37–57 % of requests miss their deadline.

![Load sensitivity](figures/fig13_load_sensitivity.png)

**Sensitivity to load** (fig13): going from 30 to 50 robots, the baseline's mean latency grows by up to 33× (heavy mix, burst traffic), while the proposed scheduler's grows by only 6–15 %.

## 5.4 Why it helps

![Breakdown](figures/fig07_latency_breakdown.png)
![Utilisation](figures/fig08_node_utilisation.png)

Mean ms per request at 50 robots, burst traffic (full table in `results/summary.md`):

| Condition | Policy | O1 wait | O1 processing | O2 wait | O2 processing |
|---|---|---|---|---|---|
| Degraded node | Nearest node | **2,374.7** | 36.8 | 32.3 | 30.3 |
| Degraded node | Least loaded | 0.4 | 30.9 | 1.6 | 29.1 |
| Degraded node | **Proposed** | 2.2 | **10.0** | 3.1 | 23.5 |
| Heavy task mix | Nearest node | **9,500.4** | 44.9 | 16.8 | 30.2 |
| Heavy task mix | Least loaded | 2.4 | 40.6 | 4.0 | 33.4 |
| Heavy task mix | **Proposed** | 3.4 | **17.3** | 3.8 | 28.9 |

Two mechanisms explain the gain:
1. **Avoiding overloaded and degraded queues.** The baseline piles the hotspot onto F2: 93–97 % average perception utilisation, so far above 100 % during bursts. The predicted waits and the observed slowdown steer requests away, cutting O1 queue waits from seconds to about 2–4 ms (fig08). This mechanism produces the very large reductions in the burst and degraded cases.
2. **Matching operations to hardware with split placement.** Perception runs on the GPU node F4: about 10 ms instead of about 30 ms, or 17 ms instead of 41–45 ms with heavy tasks. Coordination runs on a lightly loaded CPU node, avoiding F4's map setup cost. 85–100 % of eligible requests are split. This costs about 2 ms of inter-fog transfer and a few ms of extra network delay, because F4 is further away: network and edge time is 27–41 ms per request under the proposed scheduler against 21–37 ms under the baseline. It saves 20–28 ms of processing.

   This is the trade-off described in ass1: *a node that is physically farther away can sometimes finish a task sooner*. It is also why the proposed scheduler beats least-loaded by about 23 %: least-loaded fixes mechanism 1 but not mechanism 2.

## 5.5 Ablation study

![Ablation](figures/fig09_ablation.png)

Mean-latency reduction vs nearest node, averaged over the 4 cases of each condition (%):

| Variant | Heavy mix | Degraded | Failure | Complex | **All** | Deadline misses (avg) |
|---|---|---|---|---|---|---|
| **Full proposed** | 65.9 | 80.4 | 45.6 | 81.0 | **68.2** | **1.45 %** |
| w/o ML (rule-based wait estimate) | 65.5 | 80.6 | 45.3 | 81.0 | 68.1 | 1.48 % |
| w/o split placement | 61.4 | 76.5 | 35.3 | 78.7 | 63.0 | 7.19 % |
| w/o mobility awareness | 65.9 | 80.4 | 45.6 | 81.0 | 68.2 | 1.45 % |
| ML before feedback retraining | 65.7 | 80.1 | 45.0 | 80.8 | 67.9 | 2.11 % |

What each row shows:
- **The latency-aware selection itself is the main contributor.** Predicting the whole of Eq. 1 for every placement and taking the argmin delivers most of the 68 %, whichever wait estimator is used.
- **Split placement is the most important single component.** Removing it costs 5 points on average (10 points under node failure) and multiplies deadline misses by 5 (1.5 % → 7.2 %).
- **The ML wait predictor adds little end to end: ±1 %** (fig10 and `results/summary.md`).

  | Condition | ML gain over the rule-based estimate |
  |---|---|
  | heavy task mix | +1.1 to +1.4 % (fewer deadline misses, e.g. 3.7 % → 3.1 %) |
  | node failure | +0.2 to +0.7 % |
  | complex | −0.1 to +0.6 % |
  | degraded node | −0.6 to −1.3 % |

  - *Why it helps with the heavy mix:* when jobs of very different sizes share a queue, queue length is a poor proxy for wait, and the per-type features matter. This is what ass1 §3.2 predicted.
  - *Why it hurts under degradation:* when a node suddenly becomes 3× slower, the model, trained mostly on normal states, adapts more slowly than the simple rule.
  - *Why the end-to-end effect is small overall:* the latency-aware scheduler keeps every queue short, so a few milliseconds of wait-prediction error rarely changes which placement wins.
- **The feedback-retraining round matters.** Without it, the ML version is *worse* than the rule-based one (2.1 % vs 1.5 % misses; see 04 §4.2).
- **Mobility awareness had no measurable effect.** Robots move at 1.5 m/s through 30 m zones, while a request takes about 60–100 ms, so at most 0.3 % of requests see an AP change during their lifetime. Return paths also differ by only a few ms between nodes. Mobility prediction would matter with faster robots, smaller cells or longer tasks.

![ML effect](figures/fig10_ml_effect.png)

## 5.6 Prediction quality and overhead
- **End-to-end prediction:** the mean absolute error between the predicted total for p* and the measured end-to-end latency is 6.2–13.2 ms, about 10 % of the latency.
- **Deadline-risk alerts:** raised for at most 3 % of requests, in the hardest case.
- **Scheduling overhead:** the measured Python decision time is **0.85 ms** on average per request (0.80–0.90 ms). That covers 16 candidates and one batched XGBoost call on 8 queues. It is below the 2 ms modelled as T_schedule, so the reported gains already account for scheduling cost.

## 5.7 Limitations / threats to validity
- The results come from a **simulation** with illustrative parameters, not a physical warehouse. Absolute numbers depend on those parameters: GPU speed-up, Wi-Fi rate, load, degradation factor. The *trends* are the transferable part:
  - gains grow with load and with node degradation;
  - they come from queue avoidance plus hardware matching.
- The 4 cases where the baseline saturates inflate the average. Excluding them, the reduction is still 59.1 % (see 5.2).
- Part of the gain comes from the GPU node, which the baseline by definition never uses. Least-loaded, which does use it, is the fairer comparison: the proposed scheduler beats it by 23 %.
- The scheduler is centralised and knows its own dispatches exactly. Stale status (beyond the 1 s utilisation report), wireless interference and failure of the scheduler itself were not simulated.
- The ML model is trained and evaluated in the same simulator, on different seeds and with one condition held out. That is easier than real deployment. Tree models also do not extrapolate beyond the load range seen in training.
- O2 waits are predicted from the queue state at decision time, although O2 arrives later. That is an approximation, and the feedback round reduces its effect.
