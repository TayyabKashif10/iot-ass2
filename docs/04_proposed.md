# 4. Proposed technique: implementation details

## 4.1 Scheduler (`policies.LatencyAware`)

```
decide(request, context):
    nodes   = feasible_nodes(request)                         # online + capable
    queues  = perc queue of every node + map queue of every node
    rows    = queue.features(...) for every queue             # monitoring info
    W       = XGBoost.predict(rows)                           # step 1: waiting times (1 batched call)
    P       = nominal_work / speed x recent_slowdown + setup  # step 2: processing estimate
    for A in nodes:
        for B in (nodes if route request and split allowed else [A]):
            T = elapsed(sense+upload) + T_schedule + forward(AP, A)
              + W_perc[A] + P_perc[A] + inter_fog(A, B, O1 result size)
              + W_map[B]  + P_map[B]
              + return(B, predicted_AP) + predicted_handover    # step 3: mobility
    p* = argmin T                                             # Eq. 3
    deadline_risk = T(p*) > deadline
    reserve capacity on the chosen queues; dispatch
```

- **Mobility awareness.** The robot's planned route (up to 5 s ahead) gives the AP it will be on at the predicted completion time. The return delay is estimated through that AP, and a 30 ms handover is predicted if it differs from the current AP.
- **Ablation flags (ass1 §6):**
  - `wait_estimator="queue_len"`: rule-based wait, queue length × recent mean service time.
  - `allow_split=False`: single-node placements only.
  - `mobility_aware=False`: assumes the robot stays on its current AP.
- **Fallback.** If no model file exists, the wait estimate becomes the recent mean observed wait (ass1 §3.2).

## 4.2 Waiting-time predictor (XGBoost)

**Features**, per fog service queue, measured at decision time (`environment.FEATURES`, 12 features):
- the number of committed jobs, and how many of them are route, inventory and remap jobs
- the nominal work still queued (ms)
- the recently observed slowdown (actual/nominal over the last 10 jobs)
- the utilisation in the last status report
- arrivals in the last 1 s
- the service speed, the service type (perc or map) and the stage of the operation (O1 or O2)
- the nominal service time of the new job

**Target:** the waiting time the operation actually experienced in that queue.

**Training data** (`generate_training_data.py`):
- **Seeds:** *training seeds 101–103* only, which are never used for evaluation.
- **Coverage:** fleets of 10/30/50 robots × normal/burst traffic × the conditions `heavy_mix`, `degraded` and `failure`. The `complex` condition is **deliberately held out** of training, so it tests generalisation to an unseen combination.
- **Round 1** (162 runs): three policies, chosen so the queue states range from light to overloaded:
  - random placements, single or split, mixed 40 % with nearest-node
  - nearest-node
  - the rule-based latency-aware scheduler
- **Round 2 (feedback loop, ass1 §5.3 step 7)** (54 runs): the proposed scheduler, using the round-1 model, ran on the training seeds, and its logged outcomes were added.
- **Size reduction:** most zero-wait rows were dropped (70 % of them), and the rest re-weighted by 1/0.3 so the model stays unbiased. That leaves 919,574 rows.

**Model:** XGBoost regressor with 400 trees, depth 6 and learning rate 0.05 (`hist`, weighted squared error). It was trained on seeds 101–102 (611,819 rows) and **tested on the held-out seed 103** (307,755 rows).

| Wait estimator (held-out seed 103) | MAE, all rows | MAE, waits < 500 ms | R² |
|---|---|---|---|
| **XGBoost (final model)** | **33.6 ms** | **5.4 ms** | **0.958** |
| Queue length × recent mean service (rule) | 180.9 ms | 140.4 ms | 0.545 |
| Recent mean wait (ass1 fallback) | 57.2 ms | 11.2 ms | 0.919 |

The all-rows MAE is large because the test set contains saturated nearest-node queues with waits of several seconds. The < 500 ms column covers the range that matters for scheduling. In both columns XGBoost is **2–26× more accurate** than the non-learned estimates (`figures/fig11_predictor_accuracy.png`). Equal queue lengths do not imply equal waits, because jobs differ in size and node speed varies (ass1 §3.2). The model captures this; the rule does not. The most important features are the queued work and the recent slowdown (`figures/fig12_feature_importance.png`).

![Predictor accuracy](figures/fig11_predictor_accuracy.png)

**Why the second (feedback) round is needed.** The round-1 model is already accurate offline (R² 0.959). Inside the control loop, however, it is *worse* than the rule-based estimate (`figures/fig10_ml_effect.png`). The proposed policy creates balanced, mostly-split queue states that were rare in the round-1 training data, a distribution shift. In those states the model underestimates O2 waits, so too many O2 jobs go to the same map services. Retraining with the proposed policy's own logs fixes this:

| Average over the 16 cases | Mean e2e | p95 | Deadline misses |
|---|---|---|---|
| ML, round-1 model | 78.1 ms | 177.7 ms | 2.1 % |
| ML, round-2 (final) model | **76.9 ms** | **174.7 ms** | **1.5 %** |
| rule-based (no ML), for reference | 77.2 ms | 175.2 ms | 1.5 % |

The difference is largest in the hardest case, complex, burst traffic, 50 robots: deadline misses are 7.9 % with the round-1 model against 5.6 % with the final one. Lesson for the report: an accurate offline model is not automatically a good model inside the control loop. The feedback loop that ass1 proposes is what makes it work.

## 4.3 Verification against the ass1 worked example (Table 3)

`demo.py` part 1 passes the hypothetical numbers from ass1 Table 3 (deadline 160 ms, 10 ms common overhead) through the scheduler's `select()` function:

```
A -> A  total 216  misses deadline
A -> B  total 146  meets deadline   <- p*
B -> B  total 198  misses deadline
improvement vs A -> A: 32.4 %
```
This matches ass1 exactly (output saved in `results/demo_output.txt`).

## 4.4 Live demonstration

`demo.py` part 2 runs the first 40 s of the **degraded** condition (30 robots, burst traffic). Node F2, which serves the busy aisle, is 3× slower from 20 s to 40 s. For real requests it prints all 16 candidate placements with each predicted component, the chosen p* and the latency actually measured. An example (request #544, robot on AP2, t = 30.7 s, during the degradation):

| placement | wait1 | proc1 | inter | wait2 | proc2 | return | predicted total |
|---|---|---|---|---|---|---|---|
| **F4→F1** (p*) | 0.0 | 18.0 | 3.1 | 0.0 | 25.0 | 7.4 | **85.9** |
| F4→F3 | 0.0 | 18.0 | 3.1 | 0.0 | 30.6 | 7.4 | 91.5 |
| F1→F1 | 0.1 | 55.1 | 0 | 0.0 | 25.0 | 7.4 | 120.0 |
| F2→F2 (what the baseline does) | | | | | | | 180.0 (worst of 16) |

The measured result was **78.9 ms**. The baseline sent the *same* request to the degraded F2. There it waited **2,029 ms** in the perception queue and needed 135 ms of processing, for **2,252 ms** in total. Over those 40 s, the proposed scheduler averaged 63.6 ms against 679.3 ms for the baseline.

The typical decision is: **perception on the GPU node F4, coordination on a lightly loaded CPU node near the robot** (split placement). That is the split-node option of ass1 §3.1. F4's map service is not preloaded, so it is rarely used for O2. Degraded or failed nodes are avoided automatically, because their observed slowdown, or their absence, enters the latency estimate.
