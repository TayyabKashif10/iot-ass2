"""
simulator.py - the simpy simulation

what happens to one request:
    sense -> wifi upload -> scheduling -> forward to A -> O1 on A
    -> (move to B if split) -> O2 on B -> back to robot (+ handover penalty if it moved)

every part is logged so e2e = sum of the parts

migration: run(..., extension=obj) plugs in the migration module (src/migration/).
extension=None (default) = exactly the static-placement code path, nothing changes.
the extension needs: make_cluster(env, seed, workload), start(env, cluster, workload, policy),
execute_stage(...) -> (wait, proc, final_node), annotate(rec, req)
"""
from types import SimpleNamespace

import pandas as pd
import simpy

import config as C
from environment import FogCluster, forward_ms, inter_fog_ms, return_ms, upload_ms


def run(workload, policy, record_training=False, keep_candidates=False, until=None, extension=None):
    # returns dict: log (one row per request), util, training (if asked), decisions (if asked)
    env = simpy.Environment()
    ext = extension
    cluster = FogCluster(env, workload.seed) if ext is None else ext.make_cluster(env, workload.seed, workload)
    rows, train_rows, decisions = [], [], []
    reqs = workload.requests if until is None else [r for r in workload.requests if r.t_gen < until]
    state = dict(done=0)

    def handle(req):
        traj = workload.trajectories[req.robot]
        rec = dict(rid=req.rid, robot=req.robot, kind=req.kind, t_gen=req.t_gen,
                   hotspot=req.robot in workload.hotspot_robots, deadline=req.deadline_ms)
        # 1) sensing
        yield env.timeout(C.SENSE_EDGE_MS)
        rec["sense"] = C.SENSE_EDGE_MS
        # 2) wifi upload
        ap0 = workload.robot_ap(req.robot, env.now)
        up = upload_ms(req.upload_kb, workload.zone_population(ap0, env.now), req.access_up)
        yield env.timeout(up)
        rec["upload"] = up
        # 3) scheduler picks nodes
        ctx = SimpleNamespace(now=env.now, ap=ap0, cluster=cluster, workload=workload,
                              elapsed=env.now - req.t_gen, keep_candidates=keep_candidates)
        d = policy.decide(req, ctx)
        a, b = d.placement
        if not req.has_o1:
            b = a
        if keep_candidates:
            decisions.append((req, d))
        # reserve on the queues, save features for training
        stages = ([(a, "perc", 1, req.o1_ms), (b, "map", 2, req.o2_ms)] if req.has_o1
                  else [(a, "map", 1, req.o2_ms)])
        feats = {}
        for node, svc, st, work in stages:
            q = cluster.q(node, svc)
            if record_training:
                f = q.features(st, work)
                # 2 non-ML guesses, only to compare with
                rule = f[0] * (q.recent_mean_service() or f[-1])
                feats[st] = f + [rule, q.recent_mean_wait()]
        for node, svc, st, work in stages:
            cluster.q(node, svc).commit((req.rid, st), req.kind, work)
        sched = C.SCHEDULE_MS[d.kind]
        yield env.timeout(sched)
        # 4) forward to A
        fw = forward_ms(ap0, a, req.upload_kb)
        yield env.timeout(fw)
        rec.update(schedule=sched, forward=fw, A=a, B=b, split=(a != b),
                   predicted=d.predicted_ms, deadline_risk=d.deadline_risk,
                   sched_wall_us=d.wall_us, ap_submit=ap0)
        # 5) O1 on A, transfer, O2 on B
        w1 = p1 = ifog = 0.0
        st2 = 2 if req.has_o1 else 1
        if req.has_o1:
            if ext is None:
                w1, p1 = yield env.process(cluster.q(a, "perc").execute(
                    (req.rid, 1), req.o1_ms, req.noise_o1, workload.slowdown[a]))
            else:   # migration: stage can be migrated, a = node where O1 actually finished
                w1, p1, a = yield env.process(ext.execute_stage(
                    req, (req.rid, 1), a, "perc", req.o1_ms, req.noise_o1, next_node=b, ap0=ap0))
            ifog = inter_fog_ms(a, b, req.o1_result_kb)
            if ifog:
                yield env.timeout(ifog)
        if ext is None:
            w2, p2 = yield env.process(cluster.q(b, "map").execute(
                (req.rid, st2), req.o2_ms, req.noise_o2, workload.slowdown[b]))
        else:       # migration: b = node where O2 actually finished
            w2, p2, b = yield env.process(ext.execute_stage(
                req, (req.rid, st2), b, "map", req.o2_ms, req.noise_o2, next_node=None, ap0=ap0))
        t_done_fog = env.now
        # 6) send result back, to wherever robot is now
        ap_r = workload.robot_ap(req.robot, env.now)
        ret = return_ms(b, ap_r, req.result_kb, workload.zone_population(ap_r, env.now),
                        req.access_down)
        ho = C.HANDOVER_PENALTY_MS if ap_r != ap0 else 0.0
        yield env.timeout(ret + ho)
        rec.update(wait1=w1, proc1=p1, inter_fog=ifog, wait2=w2, proc2=p2,
                   ret=ret, handover=ho, ap_return=ap_r)
        rec["e2e"] = env.now - req.t_gen
        rec["completion"] = t_done_fog - (req.t_gen + C.SENSE_EDGE_MS)   # until fog finished
        rec["missed"] = rec["e2e"] > req.deadline_ms
        if ext is not None:
            ext.annotate(rec, req, a, b)     # migration columns (n_mig, mig_delay, final nodes ...)
        rows.append(rec)
        # 7) feedback, real waits -> training data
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
    if ext is not None:
        ext.start(env, cluster, workload, policy)    # monitor + migrator processes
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
