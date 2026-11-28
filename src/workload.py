"""
workload.py - pre-generates everything random that does NOT depend on the
scheduling policy:

  * robot trajectories (mobility along the corridor)
  * hidden background slowdown of every fog node over time
  * the stream of IoT requests (arrival time, type, size, noise draws)

Because these are generated once per (scenario, seed), every policy is
evaluated on exactly the same input ("common random numbers"), so the
difference in latency is caused only by the placement decisions.
"""
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

import config as C


# ---------------------------------------------------------------------------
# Robot mobility
# ---------------------------------------------------------------------------
class Trajectory:
    """Piecewise-linear 1-D position of a robot along the corridor."""

    def __init__(self, rng, duration_ms, x_range):
        lo, hi = x_range
        t, x = 0.0, rng.uniform(lo, hi)
        self.t0, self.t1, self.x0, self.x1 = [], [], [], []
        while t < duration_ms + 60_000:          # a little beyond the end of the run
            # dwell (picking items)
            dwell = rng.uniform(*C.DWELL_S) * 1000
            self._add(t, t + dwell, x, x)
            t += dwell
            # travel to the next pick location
            nx = rng.uniform(lo, hi)
            travel = abs(nx - x) / C.ROBOT_SPEED_MPS * 1000
            self._add(t, t + travel, x, nx)
            t, x = t + travel, nx

    def _add(self, t0, t1, x0, x1):
        self.t0.append(t0); self.t1.append(t1); self.x0.append(x0); self.x1.append(x1)

    def position(self, t):
        i = max(0, bisect_right(self.t0, t) - 1)
        t0, t1, x0, x1 = self.t0[i], self.t1[i], self.x0[i], self.x1[i]
        if t1 <= t0:
            return x1
        f = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
        return x0 + f * (x1 - x0)


def zone_of(x):
    """Index of the AP whose zone covers position x."""
    return C.ACCESS_POINTS[min(int(x // C.ZONE_WIDTH_M), len(C.ACCESS_POINTS) - 1)]


# ---------------------------------------------------------------------------
# Hidden background load of each fog node
# ---------------------------------------------------------------------------
class SlowdownProfile:
    """Piecewise-constant slowdown factor of one node (unknown to the scheduler)."""

    def __init__(self, rng, duration_ms, degraded=False):
        self.degraded = degraded
        self.times, self.values = [0.0], [rng.uniform(*C.SLOWDOWN_RANGE)]
        t = 0.0
        while t < duration_ms * 3:              # long enough to also cover draining
            t += rng.exponential(C.SLOWDOWN_MEAN_PERIOD_MS)
            self.times.append(t)
            self.values.append(rng.uniform(*C.SLOWDOWN_RANGE))

    def at(self, t):
        v = self.values[bisect_right(self.times, t) - 1]
        if self.degraded:
            lo, hi = C.DEGRADE_WINDOW_MS
            if lo <= (t % C.DEGRADE_PERIOD_MS) < hi:
                v *= C.DEGRADE_MULT
        return v


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
@dataclass
class Request:
    rid: int
    robot: int
    t_gen: float
    kind: str                 # "route" | "inventory"
    upload_kb: float
    o1_ms: float              # nominal perception work (0 for inventory)
    o1_result_kb: float
    o2_ms: float              # nominal coordination work
    result_kb: float
    deadline_ms: float
    noise_o1: float           # lognormal service-time noise factors
    noise_o2: float
    access_up: float          # Wi-Fi channel access delays (ms)
    access_down: float
    extra: dict = field(default_factory=dict)

    @property
    def has_o1(self):
        return self.o1_ms > 0


@dataclass
class Workload:
    n_robots: int
    traffic: str
    seed: int
    trajectories: list
    slowdown: dict
    requests: list
    hotspot_robots: set

    def robot_ap(self, robot, t):
        return zone_of(self.trajectories[robot].position(t))

    def zone_population(self, ap, t):
        return sum(1 for tr in self.trajectories if zone_of(tr.position(t)) == ap)


def in_burst(t):
    return (t % C.BURST_PERIOD_MS) >= (C.BURST_PERIOD_MS - C.BURST_LENGTH_MS)


def make_workload(n_robots, traffic, seed, duration_ms=C.SIM_DURATION_MS):
    rng = np.random.default_rng(seed)

    # --- mobility ------------------------------------------------------------
    n_hot = int(round(C.HOTSPOT_FRACTION * n_robots)) if traffic == "burst" else 0
    hotspot = set(range(n_hot))
    trajectories = []
    for r in range(n_robots):
        rng_r = np.random.default_rng([seed, r])
        x_range = C.HOTSPOT_ZONE if r in hotspot else (0.0, C.WAREHOUSE_LENGTH_M)
        trajectories.append(Trajectory(rng_r, duration_ms, x_range))

    # --- hidden node load ----------------------------------------------------
    slowdown = {n: SlowdownProfile(np.random.default_rng([seed, 999, i]), duration_ms,
                                   degraded=(n == C.DEGRADED_NODE))
                for i, n in enumerate(C.NODE_IDS)}

    # --- request arrivals (non-homogeneous Poisson by thinning) ---------------
    kinds = list(C.TASK_TYPES)
    probs = [C.TASK_TYPES[k]["prob"] for k in kinds]
    raw = []
    for r in range(n_robots):
        base = C.REQUEST_RATE_PER_S / 1000.0                    # per ms
        lam_max = base * (C.BURST_RATE_MULT if r in hotspot else 1.0)
        t = 0.0
        while True:
            t += rng.exponential(1.0 / lam_max)
            if t >= duration_ms:
                break
            lam = base * (C.BURST_RATE_MULT if (r in hotspot and in_burst(t)) else 1.0)
            if rng.random() < lam / lam_max:
                raw.append((t, r))
    raw.sort()

    requests = []
    for rid, (t, r) in enumerate(raw):
        kind = kinds[rng.choice(len(kinds), p=probs)]
        spec = C.TASK_TYPES[kind]
        j1, j2 = rng.uniform(*C.WORK_JITTER, size=2)
        n1, n2 = rng.lognormal(-0.5 * C.SERVICE_NOISE_SIGMA**2, C.SERVICE_NOISE_SIGMA, size=2)
        requests.append(Request(
            rid=rid, robot=r, t_gen=t, kind=kind,
            upload_kb=spec["upload_kb"],
            o1_ms=(spec["o1_ms"] or 0.0) * j1,
            o1_result_kb=spec["o1_result_kb"],
            o2_ms=spec["o2_ms"] * j2,
            result_kb=spec["result_kb"],
            deadline_ms=spec["deadline_ms"],
            noise_o1=n1, noise_o2=n2,
            access_up=rng.exponential(C.WIFI_ACCESS_DELAY_MS),
            access_down=rng.exponential(C.WIFI_ACCESS_DELAY_MS),
        ))
    return Workload(n_robots, traffic, seed, trajectories, slowdown, requests, hotspot)
