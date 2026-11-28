"""
policies.py - how we pick the fog node

baselines: nearest (main one), least loaded, round robin, random (only for training data)

proposed: LatencyAware. guesses total latency for every option (single node or split),
picks the smallest, then checks the deadline. flags for the ablations:
    wait_estimator, allow_split, mobility_aware

placement = (A, B), O1 on A and O2 on B. same node if A == B.
inventory has no O1 so A == B always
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
    kind: str                        # simple or proposed (changes schedule time)
    predicted_ms: float = float("nan")
    deadline_risk: bool = False
    candidates: list = field(default_factory=list)
    wall_us: float = 0.0             # real time it took in python


def node_online(node, now):
    # offline only inside the failure window
    if node == C.FAILED_NODE:
        lo, hi = C.FAIL_WINDOW_MS
        return not (lo <= now < hi)
    return True


def feasible_nodes(req, now):
    # all online nodes (every node can do everything here)
    return [n for n in C.NODE_IDS if node_online(n, now)]


def home_node(ap, now=0.0):
    # baseline rule: own node of the zone, or if its down the closest one by delay
    n = next(n for n, s in C.FOG_NODES.items() if s["home_ap"] == ap)
    if node_online(n, now):
        return n
    others = [m for m in C.NODE_IDS if node_online(m, now)]
    return min(others, key=lambda m: C.AP_TO_FOG_DELAY_MS[ap][m])


# ---------------------------------------------------------------------------
# baselines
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
    # nearest + random placements mixed, only so training data has lots of different queue states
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
# the proposed one
# ---------------------------------------------------------------------------
def select(candidates, deadline_ms):
    # eq 3, min total. then risk = over the deadline
    best = min(candidates, key=lambda c: c["total"])
    return best, best["total"] > deadline_ms


class LatencyAware:
    HORIZON_MS = 5000.0     # how far ahead we know where the robot goes

    def __init__(self, predictor=None, wait_estimator="ml", allow_split=True,
                 mobility_aware=True, name="proposed"):
        if wait_estimator == "ml" and (predictor is None or not predictor.available):
            wait_estimator = "recent_wait"          # no model so use fallback
        self.predictor = predictor
        self.wait_estimator = wait_estimator
        self.allow_split = allow_split
        self.mobility_aware = mobility_aware
        self.name = name

    # step 1: predict waits
    def _waits(self, queues, rows):
        if self.wait_estimator == "ml":
            return list(self.predictor.predict(rows))
        if self.wait_estimator == "queue_len":      # simple rule, queue len * mean service
            out = []
            for q, f in zip(queues, rows):
                ms = q.recent_mean_service() or f[-1]
                out.append(f[0] * ms)
            return out
        return [q.recent_mean_wait() for q in queues]  # fallback

    # step 3: guess where the robot will be when result is back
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
        # waits + processing for all queues, one ML call for everything
        if req.has_o1:
            qs = [cl.q(n, "perc") for n in nodes] + [cl.q(n, "map") for n in nodes]
            works = [req.o1_ms] * len(nodes) + [req.o2_ms] * len(nodes)
            stages = [1] * len(nodes) + [2] * len(nodes)
        else:
            qs = [cl.q(n, "map") for n in nodes]
            works, stages = [req.o2_ms] * len(nodes), [1] * len(nodes)
        rows = [q.features(s, w) for q, s, w in zip(qs, stages, works)]
        waits = self._waits(qs, rows)
        # step 2: proc = nominal * recent slowdown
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
                         elapsed=ctx.elapsed,                       # already happened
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
    # make a policy by name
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
    if name == "proposed_round1":       # old model, before retraining
        from predictor import MODEL_PATH, WaitPredictor
        return LatencyAware(WaitPredictor(MODEL_PATH.with_name("wait_xgb_round1.json")), name=name)
    if name == "proposed_no_ml":
        return LatencyAware(predictor, wait_estimator="queue_len", name=name)
    if name == "proposed_no_split":
        return LatencyAware(predictor, allow_split=False, name=name)
    if name == "proposed_no_mobility":
        return LatencyAware(predictor, mobility_aware=False, name=name)
    raise ValueError(name)
