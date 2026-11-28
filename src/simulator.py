"""
simulator.py - discrete-event simulation (SimPy) of the warehouse IoT system.

The life of one request (ass1 Eq. 1 and Table 1):

    sense/edge -> Wi-Fi upload -> scheduling decision -> forward to node A
    -> queue + O1 perception on A -> inter-fog transfer A->B (if split)
    -> queue + O2 coordination on B -> return to the robot's CURRENT AP
    (+ handover penalty if the robot changed AP meanwhile)

Every component is measured and logged, so that the end-to-end latency is
exactly the sum of its parts.
"""
from types import SimpleNamespace

import pandas as pd
import simpy

import config as C
from environment import FogCluster, forward_ms, inter_fog_ms, return_ms, upload_ms


def run(workload, policy, record_training=False, keep_candidates=False, until=None):
    """Simulate `workload` under `policy`.

    Returns a dict with:
        log       : DataFrame, one row per request (latency components etc.)
        util      : dict (node, service) -> utilisation
        training  : DataFrame of (features, actual wait) rows if record_training
        decisions : list of (request, Decision) if keep_candidates
    """
    env = simpy.Environment()
    cluster = FogCluster(env, workload.seed)
    rows, train_rows, decisions = [], [], []
    reqs = workload.requests if until is None else [r for r in workload.requests if r.t_gen < until]
    state = dict(done=0)

    def handle(req):
        traj = workload.trajectories[req.robot]
        rec = dict(rid=req.rid, robot=req.robot, kind=req.kind, t_gen=req.t_gen,
                   hotspot=req.robot in workload.hotspot_robots, deadline=req.deadline_ms)
        # 1) sensing + edge preparation on the robot
        yield env.timeout(C.SENSE_EDGE_MS)
        rec["sense"] = C.SENSE_EDGE_MS
        # 2) Wi-Fi upload through the current AP (contention = robots in zone)
        ap0 = workload.robot_ap(req.robot, env.now)
        up = upload_ms(req.upload_kb, workload.zone_population(ap0, env.now), req.access_up)
        yield env.timeout(up)
        rec["upload"] = up
        # 3) scheduling decision at the local gateway/scheduler
        ctx = SimpleNamespace(now=env.now, ap=ap0, cluster=cluster, workload=workload,
                              elapsed=env.now - req.t_gen, keep_candidates=keep_candidates)
        d = policy.decide(req, ctx)
        a, b = d.placement
        if not req.has_o1:
            b = a
        if keep_candidates:
            decisions.append((req, d))
        # reserve capacity on the chosen queue(s); remember features for training
        stages = ([(a, "perc", 1, req.o1_ms), (b, "map", 2, req.o2_ms)] if req.has_o1
                  else [(a, "map", 1, req.o2_ms)])
        feats = {}
        for node, svc, st, work in stages:
            q = cluster.q(node, svc)
            if record_training:
                f = q.features(st, work)
                # two simple non-ML estimates, kept only to compare against ML
                rule = f[0] * (q.recent_mean_service() or f[-1])
                feats[st] = f + [rule, q.recent_mean_wait()]
        for node, svc, st, work in stages:
            cluster.q(node, svc).commit((req.rid, st), req.kind, work)
        sched = C.SCHEDULE_MS[d.kind]
        yield env.timeout(sched)
        # 4) forward AP -> gateway -> backbone -> node A
        fw = forward_ms(ap0, a, req.upload_kb)
        yield env.timeout(fw)
        rec.update(schedule=sched, forward=fw, A=a, B=b, split=(a != b),
                   predicted=d.predicted_ms, deadline_risk=d.deadline_risk,
                   sched_wall_us=d.wall_us, ap_submit=ap0)
        # 5) O1 perception on A, inter-fog transfer, O2 coordination on B
        w1 = p1 = ifog = 0.0
        if req.has_o1:
            w1, p1 = yield env.process(cluster.q(a, "perc").execute(
                (req.rid, 1), req.o1_ms, req.noise_o1, workload.slowdown[a]))
            ifog = inter_fog_ms(a, b, req.o1_result_kb)
            if ifog:
                yield env.timeout(ifog)
        st2 = 2 if req.has_o1 else 1
        w2, p2 = yield env.process(cluster.q(b, "map").execute(
            (req.rid, st2), req.o2_ms, req.noise_o2, workload.slowdown[b]))
        t_done_fog = env.now
        # 6) return result to the robot's CURRENT access point
        ap_r = workload.robot_ap(req.robot, env.now)
        ret = return_ms(b, ap_r, req.result_kb, workload.zone_population(ap_r, env.now),
                        req.access_down)
        ho = C.HANDOVER_PENALTY_MS if ap_r != ap0 else 0.0
        yield env.timeout(ret + ho)
        rec.update(wait1=w1, proc1=p1, inter_fog=ifog, wait2=w2, proc2=p2,
                   ret=ret, handover=ho, ap_return=ap_r)
        rec["e2e"] = env.now - req.t_gen
        rec["completion"] = t_done_fog - (req.t_gen + C.SENSE_EDGE_MS)   # submission -> fog done
        rec["missed"] = rec["e2e"] > req.deadline_ms
        rows.append(rec)
        # 7) feedback: actual waits become training data for the predictor
        if record_training:
            waits = {1: w1, 2: w2} if req.has_o1 else {1: w2}
            for node, svc, st, _ in stages:
                train_rows.append(feats[st] + [waits[st], node, svc, req.kind])
        state["done"] += 1
        if state["done"] == len(reqs):
            cluster.active = False

    def source():
        for req in reqs:
            yield env.timeout(max(0.0, req.t_gen - env.now))
            env.process(handle(req))

    env.process(source())
    env.run()

    log = pd.DataFrame(rows).sort_values("rid").reset_index(drop=True)
    horizon = max(env.now, 1.0)
    util = {k: q.busy_ms / horizon for k, q in cluster.queues.items()}
    out = dict(log=log, util=util, decisions=decisions, sim_end=env.now)
    if record_training:
        from environment import FEATURES
        out["training"] = pd.DataFrame(
            train_rows, columns=FEATURES + ["est_queue_len", "est_recent_wait",
                                            "wait", "node", "service", "kind"])
    return out
