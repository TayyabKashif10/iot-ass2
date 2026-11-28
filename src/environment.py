"""
environment.py - fog nodes, their service queues, and the network delay model.

Each fog node runs two services, each with its own FIFO queue and one worker:
    "perc" : perception (operation O1)
    "map"  : coordination / map / inventory (operation O2)
So a node can have a short perception queue but a long map queue, which is
exactly the situation in the ass1 Table 3 example.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import simpy

import config as C


# ---------------------------------------------------------------------------
# Network delay model  (Eq. 2 of ass1: T_transmission ~= S / B)
# ---------------------------------------------------------------------------
def tx_ms(size_kb, mbps):
    """Transmission time in ms of size_kb kilobytes over an mbps link."""
    return size_kb * 8.0 / mbps


def wifi_mbps(n_in_zone):
    """Effective per-robot Wi-Fi throughput under contention."""
    return C.WIFI_THROUGHPUT_MBPS / (1.0 + n_in_zone / C.WIFI_CONTENTION_K)


def upload_ms(size_kb, n_in_zone, access_delay):
    return access_delay + tx_ms(size_kb, wifi_mbps(n_in_zone))


def forward_ms(ap, node, size_kb):
    """AP -> gateway -> wired backbone -> fog node."""
    return C.AP_TO_FOG_DELAY_MS[ap][node] + tx_ms(size_kb, C.BACKBONE_MBPS)


def inter_fog_ms(a, b, size_kb):
    """Transfer of the intermediate O1 result from node a to node b (0 if a == b)."""
    if a == b:
        return 0.0
    extra = C.INTER_FOG_EXTRA_F4_MS if "F4" in (a, b) else 0.0
    return C.INTER_FOG_DELAY_MS + extra + tx_ms(size_kb, C.INTER_FOG_MBPS)


def return_ms(node, ap, size_kb, n_in_zone, access_delay):
    """Fog node -> backbone -> robot's CURRENT AP -> Wi-Fi downlink."""
    return (C.AP_TO_FOG_DELAY_MS[ap][node] + tx_ms(size_kb, C.BACKBONE_MBPS)
            + access_delay + tx_ms(size_kb, wifi_mbps(n_in_zone)))


# ---------------------------------------------------------------------------
# Fog service queue
# ---------------------------------------------------------------------------
@dataclass
class Job:
    key: tuple          # (request id, stage)
    kind: str           # request type: "route" | "inventory"
    nominal_ms: float   # expected service time at nominal speed (incl. setup)
    t_commit: float
    t_start: float = None


FEATURES = ["n_jobs", "n_route", "n_inventory", "work_ms", "slowdown_recent",
            "util_reported", "arrivals_1s", "speed", "is_map", "stage", "n_remap",
            "job_nominal_ms"]
# NOTE: policies.py relies on index 0 = n_jobs, 4 = slowdown_recent, -1 = job_nominal_ms


class ServiceQueue:
    """One FIFO service (perc or map) on one fog node, plus the monitoring
    information that the node reports to the scheduler."""

    def __init__(self, env, node, service, rng):
        self.env, self.node, self.service = env, node, service
        spec = C.FOG_NODES[node]
        self.speed = spec["perc_speed"] if service == "perc" else spec["map_speed"]
        self.setup_ms = spec["map_setup_ms"] if service == "map" else 0.0
        self.res = simpy.Resource(env, capacity=1)
        self.jobs = {}                       # committed, not yet finished
        self.recent_ratio = deque(maxlen=10) # actual / nominal service time
        self.recent_service = deque(maxlen=10)
        self.recent_wait = deque(maxlen=10)
        self.arrivals = deque()              # commit times (for arrival-rate feature)
        self.busy_ms = 0.0
        self.util_reported = 0.0
        self._last_busy = 0.0
        self._rng = rng

    # nominal service time of a job on this queue (known to the scheduler)
    def nominal(self, work_ms):
        return work_ms / self.speed + self.setup_ms

    # ---- scheduler-side bookkeeping ------------------------------------------
    def commit(self, key, kind, work_ms):
        """Scheduler reserves capacity for a job (ass1 5.3 step 5)."""
        now = self.env.now
        self.jobs[key] = Job(key, kind, self.nominal(work_ms), now)
        self.arrivals.append(now)

    def features(self, stage, work_ms):
        """Monitoring features describing this queue right now (ML inputs)."""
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

    # ---- execution (SimPy process) -------------------------------------------
    def execute(self, key, work_ms, noise, slowdown_profile):
        """Queue the job, wait for the worker, run it. Returns (wait, proc)."""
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
        """Periodic status report: utilisation over the last period (noisy)."""
        u = (self.busy_ms - self._last_busy) / C.STATUS_PERIOD_MS
        self._last_busy = self.busy_ms
        self.util_reported = float(np.clip(u + self._rng.normal(0, 0.05), 0.0, 1.5))


class FogCluster:
    """All fog nodes: queues[(node, service)]."""

    def __init__(self, env, seed):
        rng = np.random.default_rng([seed, 4242])
        self.env = env
        self.queues = {(n, s): ServiceQueue(env, n, s, rng)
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
