"""
check_migration.py - sanity checks for the migration module (prints PASS/FAIL per check)

    .venv\\Scripts\\python src\\migration\\check_migration.py

1. engine: PreemptibleQueue gives the same processing time as the non-preemptive ServiceQueue.execute()
   when the slowdown is constant during the job
2. engine: interrupt in the middle + resume on an identical node (no transfer cost)
   -> same total processing time, no work lost (checkpoint)
3. extension 'none' with and without the monitor -> identical latencies (monitor only observes)
4. determinism: the same seed twice -> identical logs
5. latency identity: e2e = sense + upload + schedule + forward + wait1 + proc1 + inter_fog
                           + wait2 + proc2 + return + handover + migration delay
6. every approach sees the same requests (same rids)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np                                  # noqa: E402
import simpy                                        # noqa: E402

import config as C                                  # noqa: E402
import mig_config as M                              # noqa: E402
from dynamic_load import make_dynamic_workload      # noqa: E402
from engine import PreemptibleQueue, TaskState      # noqa: E402
from environment import ServiceQueue                # noqa: E402
from extension import make_extension                # noqa: E402
from policies import make_policy                    # noqa: E402
from predictor import WaitPredictor                 # noqa: E402
from simulator import run                           # noqa: E402

COMP = ["sense", "upload", "schedule", "forward", "wait1", "proc1", "inter_fog", "wait2", "proc2",
        "ret", "handover", "mig_delay"]
ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


class Const:
    # constant slowdown profile
    def __init__(self, v):
        self.v = v

    def at(self, t):
        return self.v

    def next_change(self, t):
        return float("inf")


class Step:
    # slowdown v1 until t1, then v2
    def __init__(self, v1, t1, v2):
        self.v1, self.t1, self.v2 = v1, t1, v2

    def at(self, t):
        return self.v1 if t < self.t1 else self.v2

    def next_change(self, t):
        return self.t1 if t < self.t1 else float("inf")


def engine_checks():
    rng = np.random.default_rng(0)
    for node, svc in [("F1", "perc"), ("F4", "map"), ("F3", "perc")]:
        work, noise, slow = 35.0, 1.17, 1.6
        env = simpy.Environment()
        q = ServiceQueue(env, node, svc, rng)
        q.commit((0, 1), "route", work)
        res = {}

        def old():
            res["old"] = yield env.process(q.execute((0, 1), work, noise, Const(slow)))
        env.process(old())
        env.run()
        env = simpy.Environment()
        p = PreemptibleQueue(env, node, svc, rng)
        p.commit((0, 1), "route", work)
        t = TaskState(req=None, key=(0, 1), svc=svc, stage=1, node=node, work_left=work, work_total=work,
                      noise=noise, next_node=None, ap0="AP1")

        def new():
            res["new"] = yield from p.serve(t, Const(slow))
        env.process(new())
        env.run()
        check(f"1. engine == ServiceQueue.execute() ({node} {svc})", abs(res["old"][1] - res["new"][2]) < 1e-9,
              f"old {res['old'][1]:.6f} ms, new {res['new'][2]:.6f} ms")

    # slowdown jumps x4 in the middle of the job -> progressive engine feels it, the non-preemptive one does not
    env = simpy.Environment()
    p = PreemptibleQueue(env, "F1", "perc", rng)
    p.commit((0, 1), "route", 40.0)
    t = TaskState(req=None, key=(0, 1), svc="perc", stage=1, node="F1", work_left=40.0, work_total=40.0,
                  noise=1.0, next_node=None, ap0="AP1")
    out = {}

    def jump():
        out["r"] = yield from p.serve(t, Step(1.0, 20.0, 4.0))
    env.process(jump())
    env.run()
    check("1b. overload mid-job slows the running job", abs(out["r"][2] - (20 + 20 * 4)) < 1e-9,
          f"20 ms at x1 + 20 ms of work at x4 = {out['r'][2]:.3f} ms (expected 100)")

    # interrupt at 10 ms, resume on an identical node
    env = simpy.Environment()
    a = PreemptibleQueue(env, "F1", "perc", rng)
    b = PreemptibleQueue(env, "F2", "perc", rng)
    a.commit((0, 1), "route", 35.0)
    t = TaskState(req=None, key=(0, 1), svc="perc", stage=1, node="F1", work_left=35.0, work_total=35.0,
                  noise=1.2, next_node=None, ap0="AP1")
    tot = {}

    def stage():
        st, w, p1, cause = yield from a.serve(t, Const(1.5))
        a.transfer_out(t.key)
        b.transfer_in(t.key, "route", t.work_left)
        st2, w2, p2, _ = yield from b.serve(t, Const(1.5))
        tot["v"] = (st, p1, st2, p2)

    proc = env.process(stage())

    def killer():
        yield env.timeout(10.0)
        proc.interrupt("go")
    env.process(killer())
    env.run()
    st, p1, st2, p2 = tot["v"]
    check("2. interrupt + resume keeps progress", st == "preempted" and st2 == "done"
          and abs(p1 + p2 - 35.0 * 1.5 * 1.2) < 1e-9,
          f"{p1:.2f} + {p2:.2f} = {p1 + p2:.3f} ms (uninterrupted {35 * 1.5 * 1.2:.3f} ms)")


def sim_checks():
    C.apply_condition(M.BASE_CONDITION)
    pred = WaitPredictor()
    wl = make_dynamic_workload(30, "burst", 1, "mixed")
    until = 40_000
    r = lambda ap, **kw: run(wl, make_policy("proposed", pred), extension=make_extension(ap, **kw),  # noqa: E731
                             until=until)["log"]
    a, b = r("none", monitor=True), r("none", monitor=False)
    check("3. monitor only observes", np.allclose(a.e2e.values, b.e2e.values, atol=1e-9, rtol=0),
          f"max diff {np.abs(a.e2e.values - b.e2e.values).max():.2e} ms")
    p1, p2 = r("proposed"), r("proposed")
    sim_cols = [c for c in p1.columns if c != "sched_wall_us"]      # that one is real wall-clock time
    check("4. deterministic", p1[sim_cols].equals(p2[sim_cols]),
          f"{(p1.n_mig > 0).sum()} migrated requests in both runs")
    worst = 0.0
    rids = None
    same = True
    for ap in M.APPROACHES:
        log = p1 if ap == "proposed" else r(ap)
        worst = max(worst, float((log[COMP].sum(axis=1) - log.e2e).abs().max()))
        rids = set(log.rid) if rids is None else rids
        same &= set(log.rid) == rids
    check("5. latency identity incl. migration delay", worst < 1e-8, f"max error {worst:.1e} ms")
    check("6. same requests for every approach", same, f"{len(rids)} requests")


if __name__ == "__main__":
    engine_checks()
    sim_checks()
    print("ALL PASSED" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)
