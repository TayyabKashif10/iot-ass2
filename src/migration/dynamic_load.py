"""
dynamic_load.py - time-varying load on the fog nodes (dynamic load scenarios)

the base workload already has a hidden slowdown per node (workload.SlowdownProfile, 1.0-1.8, changes every ~8 s).
here we multiply it with a load factor from 3 kinds of events:
    random_bg : background tasks arrive at random (poisson), each one adds +1.0 while it runs
    sudden    : a random node suddenly gets x3-x5 slower for 8-20 s
    gradual   : a random node ramps up to x4 over 15 s, holds 10 s, ramps down in 5 s

everything is piecewise constant, so the engine can integrate the work exactly (next_change()).
events use their own rng [seed, 777, k] -> the base workload itself is exactly the same as without dynamic load,
and every approach sees the same load (common random numbers)
"""
from bisect import bisect_right

import numpy as np

import config as C
import mig_config as M
from workload import make_workload


class DynamicLoadProfile:
    # base slowdown x load factor, with next_change() for the progressive engine

    def __init__(self, base, times, factors):
        self.base = base
        self.ftimes, self.factors = times, factors            # factor[i] valid from ftimes[i]
        # all change points (base slowdown + load factor + degraded window edges)
        pts = set(base.times) | set(times)
        if base.degraded:
            lo, hi = C.DEGRADE_WINDOW_MS
            k = 0
            while k * C.DEGRADE_PERIOD_MS < base.times[-1]:
                pts.update((k * C.DEGRADE_PERIOD_MS + lo, k * C.DEGRADE_PERIOD_MS + hi))
                k += 1
        self.changes = sorted(pts)

    def factor(self, t):
        return self.factors[bisect_right(self.ftimes, t) - 1]

    def at(self, t):
        return self.base.at(t) * self.factor(t)

    def next_change(self, t):
        i = bisect_right(self.changes, t)
        return self.changes[i] if i < len(self.changes) else float("inf")


# ---------------------------------------------------------------------------
# event generation
# ---------------------------------------------------------------------------
def _random_bg(rng, horizon):
    # per node: list of (start, end) of background tasks
    out = {n: [] for n in C.NODE_IDS}
    for n in C.NODE_IDS:
        t = 0.0
        while True:
            t += rng.exponential(1000.0 / M.BG_RATE_PER_S)
            if t >= horizon:
                break
            out[n].append((t, t + rng.exponential(M.BG_MEAN_DURATION_S * 1000.0)))
    return out


def _sudden(rng, horizon):
    # list of (node, start, end, mult)
    ev, t = [], 0.0
    while True:
        t += rng.exponential(M.SUDDEN_MEAN_GAP_S * 1000.0)
        if t >= horizon:
            break
        n = C.NODE_IDS[rng.integers(len(C.NODE_IDS))]
        ev.append((n, t, t + rng.uniform(*M.SUDDEN_DURATION_S) * 1000.0, rng.uniform(*M.SUDDEN_MULT)))
    return ev


def _gradual(rng, horizon):
    # ramp up, hold, ramp down, as small constant steps -> list of (node, start, end, mult)
    ev, t = [], 0.0
    step = M.GRADUAL_STEP_S * 1000.0
    while True:
        t += rng.exponential(M.GRADUAL_MEAN_GAP_S * 1000.0)
        if t >= horizon:
            break
        n = C.NODE_IDS[rng.integers(len(C.NODE_IDS))]
        up, hold, down = (M.GRADUAL_RAMP_S * 1000.0, M.GRADUAL_HOLD_S * 1000.0, M.GRADUAL_DOWN_S * 1000.0)
        k_up, k_dn = int(up // step), int(down // step)
        for i in range(k_up):                       # 1 -> peak
            ev.append((n, t + i * step, t + (i + 1) * step, 1.0 + (M.GRADUAL_PEAK - 1.0) * (i + 1) / k_up))
        ev.append((n, t + up, t + up + hold, M.GRADUAL_PEAK))
        for i in range(k_dn):                       # peak -> 1
            ev.append((n, t + up + hold + i * step, t + up + hold + (i + 1) * step,
                       M.GRADUAL_PEAK - (M.GRADUAL_PEAK - 1.0) * (i + 1) / (k_dn + 1)))
        t += up + hold + down
    return ev


def make_load_events(seed, scenario, horizon):
    # returns bg (node -> [(s,e)]) and mult (list of (node,s,e,mult)). same seed -> same events
    kinds = M.ALL_SCENARIOS[scenario]
    bg = {n: [] for n in C.NODE_IDS}
    mult = []
    for k, kind in enumerate(["random_bg", "sudden", "gradual"]):
        rng = np.random.default_rng([seed, 777, k])
        if kind not in kinds:
            continue
        if kind == "random_bg":
            bg = _random_bg(rng, horizon)
        elif kind == "sudden":
            mult += _sudden(rng, horizon)
        else:
            mult += _gradual(rng, horizon)
    return bg, mult


def factor_steps(node, bg, mult):
    # turn the events of one node into a step function (times, factors)
    segs = [(s, e) for s, e in bg[node]]
    ms = [(s, e, m) for n, s, e, m in mult if n == node]
    pts = sorted({0.0} | {x for s, e in segs for x in (s, e)} | {x for s, e, _ in ms for x in (s, e)})
    times, factors = [], []
    for t in pts:
        f = 1.0 + M.BG_FACTOR_EACH * sum(1 for s, e in segs if s <= t < e)
        for s, e, m in ms:
            if s <= t < e:
                f *= m
        f = min(f, M.MAX_LOAD_FACTOR)            # overlapping events: a node never drops below 1/8 capacity
        if factors and abs(factors[-1] - f) < 1e-12:
            continue
        times.append(t)
        factors.append(f)
    return times, factors


def make_dynamic_workload(n_robots, traffic, seed, scenario, duration_ms=C.SIM_DURATION_MS):
    # the normal base workload, then wrap each node's slowdown with the dynamic load
    wl = make_workload(n_robots, traffic, seed, duration_ms)
    bg, mult = make_load_events(seed, scenario, duration_ms + 60_000.0)
    for node in C.NODE_IDS:
        times, factors = factor_steps(node, bg, mult)
        wl.slowdown[node] = DynamicLoadProfile(wl.slowdown[node], times, factors)
    wl.scenario = scenario
    wl.load_events = dict(bg=bg, mult=mult)
    return wl
