"""
engine.py - progressive, preemptible execution of a task on a fog service queue

ServiceQueue.execute() looks at the slowdown once when the job starts and then sleeps
for the whole processing time, so a load spike in the middle of a job never hits it.
PreemptibleQueue (a subclass, ServiceQueue unchanged) instead:
  * integrates the remaining work exactly over the piecewise-constant slowdown
    rate = speed / (slowdown(t) * noise)   [work-ms per ms]
    -> same result as ServiceQueue.execute() when the slowdown is constant
  * can be interrupted (simpy.Interrupt) while waiting (leaves the queue) or while running
    (progress is kept = checkpoint), so the migrator can move it
  * keeps counters the monitor reads: busy time, work done, who is present / running
"""
from dataclasses import dataclass, field

import simpy

from environment import Job, ServiceQueue

EPS = 1e-9


@dataclass
class TaskState:
    # one stage (O1 or O2) of one request while it is at a fog node
    req: object
    key: tuple                 # (rid, stage)
    svc: str                   # perc or map
    stage: int
    node: str                  # node it is on now
    work_left: float           # remaining work, in ms on a speed-1.0 node (before slowdown/noise)
    work_total: float
    noise: float
    next_node: str             # O2 node if this is O1, None if this is the last stage
    ap0: str                   # AP where the request was submitted
    setup_left: float = 0.0
    phase: str = "queued"      # queued / running / migrating
    proc: object = None        # simpy process of the stage
    n_mig: int = 0
    last_mig_t: float = -1e18
    left_nodes: list = field(default_factory=list)
    wait_total: float = 0.0
    proc_total: float = 0.0
    mig_ckpt: float = 0.0
    mig_transfer: float = 0.0
    mig_restore: float = 0.0
    path: list = field(default_factory=list)

    @property
    def progress(self):
        return 1.0 - self.work_left / self.work_total if self.work_total > 0 else 1.0


class PreemptibleQueue(ServiceQueue):

    def __init__(self, env, node, service, rng):
        super().__init__(env, node, service, rng)
        self.present = {}          # key -> TaskState, in arrival order (dicts keep order)
        self.running = None        # TaskState running now
        self.work_done_total = 0.0 # work-ms finished (counts partial progress)
        self.busy_work_total = 0.0 # time spent on work (not setup)
        self._seg = None           # (t0, rate) of the step running now, rate 0 = setup
        self.inbound = {}          # key -> nominal ms of tasks being migrated here (not arrived yet)

    # ---- counters, the monitor reads these ------------------------------------------
    def counters(self, now):
        # (busy_ms, busy_work_ms, work_done) up to now, including the step in progress
        busy, bw, wd = self.busy_ms, self.busy_work_total, self.work_done_total
        if self._seg is not None:
            t0, rate = self._seg
            busy += now - t0
            if rate > 0:
                bw += now - t0
                wd += rate * (now - t0)
        return busy, bw, wd

    def _account(self, elapsed, work):
        self.busy_ms += elapsed
        if work > 0 or (self._seg and self._seg[1] > 0):
            self.busy_work_total += elapsed
            self.work_done_total += work

    # ---- reservations (Job objects, what the placement scheduler sees) ------------------
    def transfer_out(self, key):
        return self.jobs.pop(key, None)

    def transfer_in(self, key, kind, work_ms):
        # reserve the remaining work here (setup included, paid again on the new node)
        self.jobs[key] = Job(key, kind, self.nominal(work_ms), self.env.now)
        self.inbound[key] = self.nominal(work_ms)

    # ---- execution ----------------------------------------------------------------------
    def serve(self, task, profile):
        # generator, run inside the stage process with `yield from`
        # returns (status, wait, proc, cause): status "done" or "preempted"
        env = self.env
        t_arrive = env.now
        task.node, task.phase = self.node, "queued"
        task.setup_left = self.setup_ms
        self.inbound.pop(task.key, None)
        self.present[task.key] = task
        req = self.res.request()
        try:
            yield req
        except simpy.Interrupt as i:
            if req.triggered:
                self.res.release(req)
            else:
                req.cancel()
            del self.present[task.key]
            return "preempted", env.now - t_arrive, 0.0, i.cause
        wait = env.now - t_arrive
        t_start = env.now
        job = self.jobs[task.key]
        job.t_start = t_start
        task.phase = "running"
        self.running = task
        try:
            if task.setup_left > 0:                   # map not preloaded (F4)
                t0 = env.now
                self._seg = (t0, 0.0)
                try:
                    yield env.timeout(task.setup_left)
                finally:
                    el = env.now - t0
                    task.setup_left = max(0.0, task.setup_left - el)
                    self._account(el, 0.0)
                    self._seg = None
            while task.work_left > EPS:
                t = env.now
                rate = self.speed / (profile.at(t) * task.noise)
                need = task.work_left / rate
                step = min(need, profile.next_change(t) - t)
                last = step >= need
                self._seg = (t, rate)
                try:
                    yield env.timeout(step)
                finally:
                    el = env.now - t
                    done = task.work_left if (last and el >= step) else min(task.work_left, rate * el)
                    self._account(el, done)
                    task.work_left -= done
                    self._seg = None
        except simpy.Interrupt as i:
            proc = env.now - t_start
            self.res.release(req)
            self.running = None
            del self.present[task.key]
            return "preempted", wait, proc, i.cause
        proc = env.now - t_start
        self.res.release(req)
        self.running = None
        del self.present[task.key]
        # same feedback as ServiceQueue.execute()
        self.recent_ratio.append(proc / job.nominal_ms)
        self.recent_service.append(proc)
        self.recent_wait.append(wait)
        self.jobs.pop(task.key, None)
        return "done", wait, proc, None

    # ---- estimates used by the migrator ---------------------------------------------------
    def live_left(self, task):
        # (setup_left, work_left) right now, including the step in progress
        s, w = task.setup_left, task.work_left
        if task is self.running and self._seg is not None:
            t0, rate = self._seg
            el = self.env.now - t0
            if rate > 0:
                w = max(0.0, w - rate * el)
            else:
                s = max(0.0, s - el)
        return s, w

    def time_left(self, task, eff):
        # how long the task still needs on this queue's worker at efficiency eff
        s, w = self.live_left(task)
        return s + w / (self.speed * max(eff, 1e-3))

    def ahead_ms(self, task, eff):
        # time until the worker is free for `task` (running job + the ones before it)
        tot = 0.0
        if self.running is not None and self.running is not task:
            tot += self.time_left(self.running, eff)
        for k, t in self.present.items():
            if t is task:
                break
            if t is not self.running:
                tot += self.time_left(t, eff)
        return tot

    def backlog_ms(self, eff):
        # tasks present + tasks on their way here (migration in flight)
        return (sum(self.time_left(t, eff) for t in self.present.values())
                + sum(self.inbound.values()) / max(eff, 1e-3))
