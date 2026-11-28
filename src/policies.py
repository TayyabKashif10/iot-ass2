"""
policies.py - fog-node selection policies.

Baselines
    NearestNode   : the basic design of ass1 Section 1.2 (primary baseline)
    LeastLoaded   : node with the fewest committed jobs (ass1 Section 6)
    RoundRobin    : cycle through the nodes            (ass1 Section 6)
    RandomPlacement : only used to generate diverse ML training data

Proposed
    LatencyAware  : predicts the end-to-end latency (Eq. 1) of every feasible
                    single-node and split placement and picks the minimum
                    (Eq. 3), then checks the deadline.  Flags allow the
                    ablations of ass1 Section 6:
                       wait_estimator = "ml" | "queue_len"   (no-ML ablation)
                       allow_split    = True | False          (no-split ablation)
                       mobility_aware = True | False          (no-mobility ablation)

A placement is a pair (A, B): O1 (perception) runs on A, O2 (coordination)
runs on B.  A == B is a single-node placement.  Inventory requests only have
O2, which runs on A (so A == B).
"""
import time
from dataclasses import dataclass, field

import numpy as np

import config as C
from environment import forward_ms, inter_fog_ms, return_ms
from workload import zone_of


@dataclass
class Decision:
    placement: tuple                 # (A, B)
    kind: str                        # "simple" or "proposed" -> modelled T_schedule
    predicted_ms: float = float("nan")
    deadline_risk: bool = False
    candidates: list = field(default_factory=list)
    wall_us: float = 0.0             # real Python time spent deciding


def node_online(node, now):
    """A node is offline for new tasks while it is inside its failure window."""
    if node == C.FAILED_NODE:
        lo, hi = C.FAIL_WINDOW_MS
        return not (lo <= now < hi)
    return True


def feasible_nodes(req, now):
    """Nodes that are online and can run the request's operations.
    (All nodes host both services in our scenario; F4 pays a map setup cost.)"""
    return [n for n in C.NODE_IDS if node_online(n, now)]


def home_node(ap, now=0.0):
    """Nearest AVAILABLE compatible node for an AP (baseline rule, ass1 1.2):
    the zone's own node, or - if it is offline - the node with the lowest
    wired delay from that AP."""
    n = next(n for n, s in C.FOG_NODES.items() if s["home_ap"] == ap)
    if node_online(n, now):
        return n
    others = [m for m in C.NODE_IDS if node_online(m, now)]
    return min(others, key=lambda m: C.AP_TO_FOG_DELAY_MS[ap][m])


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class NearestNode:
    name = "nearest"

    def decide(self, req, ctx):
        n = home_node(ctx.ap, ctx.now)
        return Decision((n, n), "simple")


class LeastLoaded:
    name = "least_loaded"

    def decide(self, req, ctx):
        load = {n: len(ctx.cluster.q(n, "perc").jobs) + len(ctx.cluster.q(n, "map").jobs)
                for n in feasible_nodes(req, ctx.now)}
        n = min(load, key=load.get)
        return Decision((n, n), "simple")


class RoundRobin:
    name = "round_robin"

    def __init__(self):
        self.i = 0

    def decide(self, req, ctx):
        nodes = feasible_nodes(req, ctx.now)
        n = nodes[self.i % len(nodes)]
        self.i += 1
        return Decision((n, n), "simple")


class RandomPlacement:
    """Mix of nearest-node and random (possibly split) placements, used only to
    produce a wide variety of queue states for training the predictor."""
    name = "random"

    def __init__(self, seed, p_nearest=0.4):
        self.rng = np.random.default_rng(seed)
        self.p_nearest = p_nearest

    def decide(self, req, ctx):
        if self.rng.random() < self.p_nearest:
            n = home_node(ctx.ap, ctx.now)
            return Decision((n, n), "simple")
        nodes = feasible_nodes(req, ctx.now)
        a = nodes[self.rng.integers(len(nodes))]
        b = nodes[self.rng.integers(len(nodes))] if req.has_o1 else a
        return Decision((a, b), "simple")


# ---------------------------------------------------------------------------
# Proposed technique
# ---------------------------------------------------------------------------
def select(candidates, deadline_ms):
    """Eq. 3: p* = argmin_p T_total(p); then the deadline-risk check (ass1 3.1)."""
    best = min(candidates, key=lambda c: c["total"])
    return best, best["total"] > deadline_ms


class LatencyAware:
    HORIZON_MS = 5000.0     # how far ahead the robot's planned route is known

    def __init__(self, predictor=None, wait_estimator="ml", allow_split=True,
                 mobility_aware=True, name="proposed"):
        if wait_estimator == "ml" and (predictor is None or not predictor.available):
            wait_estimator = "recent_wait"          # ass1 fallback
        self.predictor = predictor
        self.wait_estimator = wait_estimator
        self.allow_split = allow_split
        self.mobility_aware = mobility_aware
        self.name = name

    # ---- step 1: predict fog waiting time for a set of queues ---------------
    def _waits(self, queues, rows):
        if self.wait_estimator == "ml":
            return list(self.predictor.predict(rows))
        if self.wait_estimator == "queue_len":      # rule-based: queue length x mean service
            out = []
            for q, f in zip(queues, rows):
                ms = q.recent_mean_service() or f[-1]
                out.append(f[0] * ms)
            return out
        return [q.recent_mean_wait() for q in queues]  # "recent_wait" fallback

    # ---- step 3: predict where the robot will be when the result returns -----
    def _return_estimate(self, req, ctx, node_b, t_done, pops):
        if self.mobility_aware:
            t_look = min(t_done, ctx.now + self.HORIZON_MS)
            ap_ret = zone_of(ctx.workload.trajectories[req.robot].position(t_look))
        else:
            ap_ret = ctx.ap
        ret = return_ms(node_b, ap_ret, req.result_kb, pops[ap_ret], C.WIFI_ACCESS_DELAY_MS)
        handover = C.HANDOVER_PENALTY_MS if ap_ret != ctx.ap else 0.0
        return ret, handover, ap_ret

    def estimate_candidates(self, req, ctx):
        nodes = feasible_nodes(req, ctx.now)
        cl = ctx.cluster
        # predicted wait + processing on every relevant queue (one batched ML call)
        if req.has_o1:
            qs = [cl.q(n, "perc") for n in nodes] + [cl.q(n, "map") for n in nodes]
            works = [req.o1_ms] * len(nodes) + [req.o2_ms] * len(nodes)
            stages = [1] * len(nodes) + [2] * len(nodes)
        else:
            qs = [cl.q(n, "map") for n in nodes]
            works, stages = [req.o2_ms] * len(nodes), [1] * len(nodes)
        rows = [q.features(s, w) for q, s, w in zip(qs, stages, works)]
        waits = self._waits(qs, rows)
        # step 2: processing estimate = nominal time x recently observed slowdown
        procs = [f[-1] * f[4] for f in rows]
        k = len(nodes)
        if req.has_o1:
            W1, P1 = dict(zip(nodes, waits[:k])), dict(zip(nodes, procs[:k]))
            W2, P2 = dict(zip(nodes, waits[k:])), dict(zip(nodes, procs[k:]))
        else:
            W1 = P1 = {n: 0.0 for n in nodes}
            W2, P2 = dict(zip(nodes, waits)), dict(zip(nodes, procs))

        pops = {ap: ctx.workload.zone_population(ap, ctx.now) for ap in C.ACCESS_POINTS}
        cands = []
        for a in nodes:
            bs = nodes if (req.has_o1 and self.allow_split) else [a]
            for b in bs:
                c = dict(placement=(a, b),
                         elapsed=ctx.elapsed,                       # sense + upload (already happened)
                         schedule=C.SCHEDULE_MS["proposed"],
                         forward=forward_ms(ctx.ap, a, req.upload_kb),
                         wait1=W1[a], proc1=P1[a],
                         inter_fog=inter_fog_ms(a, b, req.o1_result_kb) if req.has_o1 else 0.0,
                         wait2=W2[b], proc2=P2[b])
                partial = sum(v for key, v in c.items() if key not in ("placement", "elapsed"))
                ret, ho, ap_ret = self._return_estimate(req, ctx, b, ctx.now + partial, pops)
                c.update(ret=ret, handover=ho, ap_pred=ap_ret)
                c["total"] = c["elapsed"] + partial + ret + ho
                cands.append(c)
        return cands

    def decide(self, req, ctx):
        t0 = time.perf_counter()
        cands = self.estimate_candidates(req, ctx)
        best, risk = select(cands, req.deadline_ms)
        wall = (time.perf_counter() - t0) * 1e6
        return Decision(best["placement"], "proposed", best["total"], risk,
                        cands if ctx.keep_candidates else [], wall)


def make_policy(name, predictor=None, seed=0):
    """Factory used by the experiment scripts."""
    if name == "nearest":
        return NearestNode()
    if name == "least_loaded":
        return LeastLoaded()
    if name == "round_robin":
        return RoundRobin()
    if name == "random":
        return RandomPlacement(seed)
    if name == "proposed":
        return LatencyAware(predictor, name=name)
    if name == "proposed_round1":       # model before the feedback-retraining round
        from predictor import MODEL_PATH, WaitPredictor
        return LatencyAware(WaitPredictor(MODEL_PATH.with_name("wait_xgb_round1.json")), name=name)
    if name == "proposed_no_ml":
        return LatencyAware(predictor, wait_estimator="queue_len", name=name)
    if name == "proposed_no_split":
        return LatencyAware(predictor, allow_split=False, name=name)
    if name == "proposed_no_mobility":
        return LatencyAware(predictor, mobility_aware=False, name=name)
    raise ValueError(name)
