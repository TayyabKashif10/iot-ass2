"""
environment.py - fog nodes, queues and network delays

every node has 2 services (perc and map), each one has its own fifo queue + 1 worker.
so perc queue can be short while map queue is long, like in the worked placement example (demo.py part 1)
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import simpy

import config as C


# ---------------------------------------------------------------------------
# network delays (eq 2: time = size / bandwidth)
# ---------------------------------------------------------------------------
def tx_ms(size_kb, mbps):
    # KB * 8 = kilobits, / Mbps gives ms
    return size_kb * 8.0 / mbps


def wifi_mbps(n_in_zone):
    # more robots in zone = slower
    return C.WIFI_THROUGHPUT_MBPS / (1.0 + n_in_zone / C.WIFI_CONTENTION_K)


def upload_ms(size_kb, n_in_zone, access_delay):
    return access_delay + tx_ms(size_kb, wifi_mbps(n_in_zone))


def forward_ms(ap, node, size_kb):
    # AP to node over the wire
    return C.AP_TO_FOG_DELAY_MS[ap][node] + tx_ms(size_kb, C.BACKBONE_MBPS)


def inter_fog_ms(a, b, size_kb):
    # send O1 result a -> b, free if same node
    if a == b:
        return 0.0
    extra = C.INTER_FOG_EXTRA_F4_MS if "F4" in (a, b) else 0.0
    return C.INTER_FOG_DELAY_MS + extra + tx_ms(size_kb, C.INTER_FOG_MBPS)


def return_ms(node, ap, size_kb, n_in_zone, access_delay):
    # way back, goes to the AP the robot is at NOW (might have moved)
    return (C.AP_TO_FOG_DELAY_MS[ap][node] + tx_ms(size_kb, C.BACKBONE_MBPS)
            + access_delay + tx_ms(size_kb, wifi_mbps(n_in_zone)))


# ---------------------------------------------------------------------------
# the queue stuff
# ---------------------------------------------------------------------------
@dataclass
class Job:
    key: tuple          # (request id, stage)
    kind: str           # route or inventory
    nominal_ms: float   # expected time, setup included
    t_commit: float
    t_start: float = None


FEATURES = ["n_jobs", "n_route", "n_inventory", "work_ms", "slowdown_recent",
            "util_reported", "arrivals_1s", "speed", "is_map", "stage", "n_remap",
            "job_nominal_ms"]
# careful!! policies.py uses indexes directly: 0 = n_jobs, 4 = slowdown_recent, -1 = job_nominal_ms. dont reorder


class ServiceQueue:
    # one queue (perc or map) on one node + the stats it reports

    def __init__(self, env, node, service, rng):
        self.env, self.node, self.service = env, node, service
        spec = C.FOG_NODES[node]
        self.speed = spec["perc_speed"] if service == "perc" else spec["map_speed"]
        self.setup_ms = spec["map_setup_ms"] if service == "map" else 0.0
        self.res = simpy.Resource(env, capacity=1)
        self.jobs = {}                       # committed but not done
        self.recent_ratio = deque(maxlen=10) # actual / nominal
        self.recent_service = deque(maxlen=10)
        self.recent_wait = deque(maxlen=10)
        self.arrivals = deque()              # for arrival rate feature
        self.busy_ms = 0.0
        self.util_reported = 0.0
        self._last_busy = 0.0
        self._rng = rng

    # expected time, scheduler knows this
    def nominal(self, work_ms):
        return work_ms / self.speed + self.setup_ms

    # scheduler stuff
    def commit(self, key, kind, work_ms):
        # reserve a spot (step 5)
        now = self.env.now
        self.jobs[key] = Job(key, kind, self.nominal(work_ms), now)
        self.arrivals.append(now)

    def features(self, stage, work_ms):
        # features for the ML model, snapshot of the queue
        now = self.env.now
        while self.arrivals and self.arrivals[0] < now - 1000.0:
            self.arrivals.popleft()
        n_route = n_inv = n_remap = 0
        work = 0.0
        for j in self.jobs.values():
            if j.kind == "route":
                n_route += 1
            elif j.kind == "inventory":
                n_inv += 1
            else:
                n_remap += 1
            if j.t_start is None:
                work += j.nominal_ms
            else:
                work += max(0.0, j.nominal_ms - (now - j.t_start))
        slow = float(np.mean(self.recent_ratio)) if self.recent_ratio else 1.0
        return [n_route + n_inv + n_remap, n_route, n_inv, work, slow, self.util_reported,
                len(self.arrivals), self.speed, 1.0 if self.service == "map" else 0.0,
                float(stage), n_remap, self.nominal(work_ms)]

    def recent_mean_service(self):
        return float(np.mean(self.recent_service)) if self.recent_service else None

    def recent_mean_wait(self):
        return float(np.mean(self.recent_wait)) if self.recent_wait else 0.0

    # actually running jobs (simpy)
    def execute(self, key, work_ms, noise, slowdown_profile):
        # wait in line, run, return (wait, proc)
        t_arrive = self.env.now
        with self.res.request() as req:
            yield req
            t_start = self.env.now
            job = self.jobs[key]
            job.t_start = t_start
            proc = (work_ms / self.speed) * slowdown_profile.at(t_start) * noise + self.setup_ms
            yield self.env.timeout(proc)
        wait = t_start - t_arrive
        self.busy_ms += proc
        self.recent_ratio.append(proc / job.nominal_ms)
        self.recent_service.append(proc)
        self.recent_wait.append(wait)
        del self.jobs[key]
        return wait, proc

    def report_status(self):
        # utilisation since last report, plus some noise
        u = (self.busy_ms - self._last_busy) / C.STATUS_PERIOD_MS
        self._last_busy = self.busy_ms
        self.util_reported = float(np.clip(u + self._rng.normal(0, 0.05), 0.0, 1.5))


class FogCluster:
    # holds all the queues

    def __init__(self, env, seed, queue_cls=None):
        # queue_cls: the migration module passes its own queue type, default is the normal one
        rng = np.random.default_rng([seed, 4242])
        self.env = env
        queue_cls = queue_cls or ServiceQueue
        self.queues = {(n, s): queue_cls(env, n, s, rng)
                       for n in C.NODE_IDS for s in ("perc", "map")}
        self.active = True
        env.process(self._status_loop())

    def q(self, node, service):
        return self.queues[(node, service)]

    def _status_loop(self):
        while self.active:
            yield self.env.timeout(C.STATUS_PERIOD_MS)
            for q in self.queues.values():
                q.report_status()
