# 1. Summary of the proposed migration technique

## 1.1 Problem it addresses in static placement

In the static-placement system, the latency-aware scheduler (`LatencyAware`, `../04_proposed.md`) chooses a placement **once**, when the request arrives. It picks a node A for O1 (perception) and a node B for O2 (coordination), using the node conditions at that moment. The task then stays where it was put.

In a real fog cluster, node conditions change while a task is queued or executing. A background batch job starts, a load spike hits, a queue builds up, and the node that was the best choice becomes overloaded. Its effective processing rate drops, and every task already on it slows down.

The placement scheduler only learns that a node became slow from jobs that *finish* there. It therefore keeps placing new work on the node for a while, and it can do nothing for the tasks already on it.

The **migration module** is an *added layer*. The placement scheduler still makes every initial placement. The module then watches the nodes while tasks run. When a node becomes overloaded, it decides for each affected task whether moving it pays off. If so, it moves the task, with its state, to the next-best node, where it finishes.

```
                    ┌────── static placement (unchanged) ──────┐   ┌──────── migration module (added) ────────┐
request ──► sense ──► upload ──► LatencyAware picks (A, B) ──►  O1 on A ──► O2 on B ──► return to robot
                                                                 ▲             ▲
                                    every Δt:  monitor ──► detect overload ──► stay or move? ──► migrate
```

## 1.2 Node monitoring and overload detection

Every **Δt = 25 ms** the monitor samples each node and each of its two service queues:

| Quantity | Definition |
|---|---|
| utilisation `u` | busy time of the service's worker in the last window ÷ Δt |
| queue length `n` | tasks present at the service (waiting + running) |
| backlog `B` | time to clear the tasks present at the current efficiency, including tasks migrating in |
| **efficiency `ε`** | measured processing rate ÷ rated capacity = work done in the window ÷ (busy-on-work time × rated speed). 1.0 = the node runs at its rated speed; 0.2 = it is 5× slower than it should be |
| response time | recent mean wait + service time of finished jobs |

Efficiency is measured per **node**, because both services share its CPU, and only when the node was busy for at least 20 % of the window. It is smoothed with an EWMA (α = 0.8). If the node is idle, the old value is stale, so it drifts back to a prior of 0.75 with a time constant of 500 ms. A node that has recovered therefore becomes a candidate target again.

**Overload definition (proposed `TrendDetector`).** A *node* is overloaded, with declining performance, when either holds:
1. **Low efficiency:** `ε < 0.5`, meaning it processes at less than half its rated capacity.
2. **Falling trend (early warning):** `ε` fell by ≥ 0.15 per sample over the last 3 samples and is already below 0.75.

A node flag clears only when `ε > 0.6` and is no longer falling (hysteresis).

A *service queue* is overloaded when either holds:
3. **Congestion:** `u ≥ 0.9` with `n ≥ 3` tasks present.
4. **Rising backlog:** `B ≥ 100 ms` and the backlog rose in each of the last 2 samples.

The detector is deliberately only a *trigger*. Whether a task is actually moved is decided per task, by the cost comparison below. A false alarm therefore costs one evaluation, not a migration.

**Basic detector (`ThresholdDetector`)**, used by the basic migration approach: it uses the latest raw sample only, with no smoothing, trend or hysteresis. A node is overloaded if `ε_raw < 0.5`, and a queue if `u ≥ 0.9` and `n ≥ 3`.

## 1.3 Migration decision and next-best-node selection

For every task present on an overloaded queue (waiting or running, back of the queue first), the migrator compares the remaining latency of *staying* with that of *moving* to each candidate node `n`. The end-to-end latency model (Eq. 1) is reused for every term:

```
T_stay      = ahead_c / ε_c + left / ε_c + down(c)                                          (M1)

T_mig(n)    = T_ckpt + T_transfer(c → n) + T_restore
              + W_n + setup_n + R / (speed_n · ε_n) + down(n)                                (M2)

T_transfer  = inter_fog_delay(c, n) + (input_KB + state_KB) · 8 / bandwidth                (Eq. 2)

risk_n      = clip( 0.5·(1 − ε_n)/(1 − 0.5) + 0.3·decline_n + 0.2·max(0, u_n − 0.7)/0.3 , 0, 1)
score(n)    = T_mig(n) · (1 + κ · risk_n),   κ = 1                                          (M3)

n*          = argmin_n score(n)      over online nodes that are not overloaded themselves    (M4)
migrate  ⇔  T_stay − score(n*) > max(0.15 · T_stay, 8 ms)                                   (M5)
```

The terms of these equations:
- `R`: the task's remaining work.
- `ahead_c`: the work of the tasks before it on its current node c.
- `left`: its own remaining time.
- `W_n`: the predicted wait at the candidate. It is the maximum of the **XGBoost wait predictor** (`LatencyAware._waits`, with the reservation already counted) and the candidate's current backlog.
- `setup_n`: the setup cost on the target. The F4 map service is not preloaded and pays 20 ms again.
- `down(·)`: the downstream cost.
  - For **O1**, the transfer of its result to the O2 node B.
  - For the **last stage**, the return to the robot's **predicted** AP plus any handover (the mobility model, `LatencyAware._return_estimate`).

How the cost covers every selection criterion:

| Required criterion | Where it enters |
|---|---|
| current load and queue at the candidate | `W_n` (XGBoost features: jobs, queued work, arrivals, utilisation; plus the backlog) |
| processing capacity | `speed_n · ε_n` (rated speed × monitored efficiency), `setup_n` |
| network delay and bandwidth from the current node | `T_transfer` (inter-fog delay + size / bandwidth) |
| network delay to the end user | `down(n)`: return to the predicted AP, Wi-Fi contention and handover |
| amount of remaining work | `R`, and the remaining time `left` on the current node |
| size of the task state | `state_KB` in `T_transfer`: 0 for a waiting task, 20–250 KB for a running one, depending on type and stage |
| expected stability of the candidate | `risk_n` penalty (low efficiency, falling trend, high utilisation). Overloaded candidates are excluded |

The **margin** in M5 (15 % or 8 ms) stops migrations whose predicted gain is within the estimation error. Further guards:
- at most 2 migrations per task stage
- a 200 ms cooldown
- a node flagged as overloaded is never a target, so no ping-pong back to the node the task just left

**Basic migration (for comparison):** the classic reactive approach. When the threshold detector fires, every task on that queue is moved, at most once, to the node with the fewest committed jobs. It ignores the network, the task state, the remaining work and stability, and it makes no benefit check. It uses the same transfer mechanics as the proposed approach, so the comparison is fair.

## 1.4 Migration procedure

1. **Reserve:** the task's reservation (`Job`) moves from the source queue to the target at once. Later decisions, by the migrator and by the placement scheduler, already see it.
2. **Freeze:** the task's execution is interrupted. A *waiting* task leaves the queue. A *running* task keeps its progress (checkpoint, no lost work), and the worker is released.
3. **Checkpoint:** `T_ckpt` = 1.5 ms, for running tasks only.
4. **Transfer:** input data plus state over the inter-fog link (Eq. 2).
5. **Restore:** `T_restore` = 1.0 ms for a running task, or 0.3 ms re-admission for a waiting task. The task then joins the target queue and continues with its remaining work.
6. **Continue:** downstream steps use the final node. The O1 result goes from the new node to B, and the result returns from the node where O2 finished.

The end-to-end latency identity is extended: **`e2e = sense + upload + schedule + forward + wait1 + proc1 + inter_fog + wait2 + proc2 + return + handover + migration delay`**. Migration delay = checkpoint + transfer + restore. It is included in every reported latency.

## 1.5 Dynamic load

Each node's hidden base slowdown (×1.0–1.8, changing every ~8 s) is multiplied by a **load factor** made of three event types. They are generated from a fixed seed (`[seed, 777, k]`), separately from the base workload, so robots, requests and the base slowdown are exactly as in the static-placement experiments. Every approach sees the same load.

| Scenario | Events |
|---|---|
| `random_bg` | **background tasks arrive at random** on each node (Poisson, about 1 per 17 s per node, exponential duration with a 3 s mean). Each takes about 80 % of the CPU, so the node runs ×5 slower per active task (processor sharing) |
| `sudden` | **sudden spikes**: about every 12 s, a random node becomes ×3–6 slower for 2–8 s |
| `gradual` | **gradual ramps**: about every 15 s, a random node ramps from ×1 to ×5 over 6 s, holds for 4 s, then ramps down over 2 s |
| `mixed` | all three together. Overlapping events multiply, so the total load factor is capped at ×8: a node never drops below 1/8 of its capacity |
| `static` (reference) | no dynamic load: measures the headroom, and checks that migration does no harm when nothing happens |

These changes are short and sharp on purpose. Changes that are faster than the placement scheduler's feedback are what catches already-placed tasks. Slow changes are handled well by static placement alone, because it simply stops placing work on the slow node (see 04 §4.5).
