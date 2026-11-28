# 3. Baseline: nearest-compatible-node execution (established first)

## Definition (ass1 §1.2): `policies.NearestNode`
The request goes to the fog node that serves the robot's **current Wi-Fi zone** (AP1→F1, AP2→F2, AP3→F3), and that node runs **both** O1 and O2. If that node is unavailable (the failure condition), the request goes to the nearest *available* node, the one with the lowest wired delay from the AP. The GPU server F4 is not "nearest" to any AP, so the baseline never uses it. There is no prediction, splitting or mobility awareness.

The baseline was run first, on its own (`run_experiments.py --policies nearest`), to check the simulator and to establish reference numbers before the optimisation was added.

## Baseline results (5 seeds, 300 s each)

| Condition | Traffic, fleet | Requests/run | Mean e2e | p95 e2e | Deadline misses | Perception utilisation of F2 (hot node) |
|---|---|---|---|---|---|---|
| Heavy task mix | normal, 30 | 5,299 | 131.6 ms | 405.1 ms | 19.9 % | 36 % |
| Heavy task mix | burst, 30 | 5,944 | 288.5 ms | 1,165 ms | 34.2 % | 66 % |
| Heavy task mix | normal, 50 | 8,780 | 195.4 ms | 651.9 ms | 30.7 % | 60 % |
| Heavy task mix | burst, 50 | 9,892 | **9,629 ms** | 33,687 ms | **52.2 %** | **97 %** |
| Degraded node | normal, 30 | 5,299 | 166.0 ms | 585.3 ms | 19.8 % | 40 % |
| Degraded node | burst, 30 | 5,944 | 365.6 ms | 2,001 ms | 28.6 % | 65 % |
| Degraded node | normal, 50 | 8,780 | 396.7 ms | 2,572 ms | 25.2 % | 61 % |
| Degraded node | burst, 50 | 9,892 | **2,501 ms** | 10,732 ms | **46.7 %** | **93 %** |
| Node failure | normal, 30 | 5,299 | 87.2 ms | 184.9 ms | 12.7 % | 16 % |
| Node failure | burst, 30 | 5,944 | 101.1 ms | 241.9 ms | 19.1 % | 29 % |
| Node failure | normal, 50 | 8,780 | 101.3 ms | 239.1 ms | 20.6 % | 26 % |
| Node failure | burst, 50 | 9,892 | 419.6 ms | 2,319 ms | 37.1 % | 48 % |
| Complex | normal, 30 | 5,299 | 229.4 ms | 746.1 ms | 26.5 % | 23 % (F3: 47 %) |
| Complex | burst, 30 | 5,944 | 344.6 ms | 1,587 ms | 39.1 % | 43 % |
| Complex | normal, 50 | 8,780 | **804.5 ms** | 4,119 ms | 42.4 % | 39 % (F3: 72 %) |
| Complex | burst, 50 | 9,892 | **6,136 ms** | 27,125 ms | **56.5 %** | 68 % |

Utilisation is averaged over the whole run, so a 93–97 % average means the node is far above 100 % during bursts and degradation windows. The GPU node F4 stays at **0 %** utilisation in every case.

## Observations (these motivate the optimisation, as argued in ass1 §1.3)
1. **Hotspot overload.** In burst traffic, most robots are in the AP2 zone, so F2 receives most of the work. Under heavy tasks or degradation it saturates, and queue waits grow to seconds. At 50 robots in burst traffic, the mean O1 queue wait is 9.5 s (heavy mix) and 2.4 s (degraded node), even though F1 and F3 are lightly used.
2. **Blind to node state.** The baseline keeps sending work to F2 while it is 3× slower (degraded), and to whichever node it falls back on when F2 fails. That fallback is F1, which then overloads. The timeline (`figures/fig05_latency_over_time.png`) shows a latency spike every time a node degrades or fails.
3. **Unused fast hardware.** The F4 GPU would run perception about 3× faster, but it is never chosen because it is not nearest to anyone.
4. **The network is not the bottleneck.** Upload, forwarding and return together take only about 21 ms. Queueing and processing dominate (`figures/fig07_latency_breakdown.png`).

Two simple alternatives from ass1 §6 were also run, with the same single-node execution:
- **Least loaded:** the node with the fewest committed jobs. Mean latency 80–131 ms.
- **Round robin:** cycles through the nodes. Mean latency 82–467 ms; it does badly in the complex condition, because it keeps feeding the degraded node.

Least loaded removes the hotspot, but it neither sends perception to the GPU in a targeted way nor splits O1 and O2.
