"""
monitor.py - periodic node monitoring (monitoring every dt)

every dt ms, for every node and service queue:
    util       = busy time in the window / dt
    qlen       = tasks present (waiting + running)
    backlog_ms = time to clear the tasks present, at the current efficiency
    efficiency = measured processing rate / rated capacity
               = (work done in the window) / (busy-on-work time * speed)
                 -> 1.0 = runs at its rated speed, 0.25 = 4x slower than it should be
               measured per NODE (both services share the cpu), only if the node was busy
               long enough in the window. smoothed with an EWMA. if it is not measured (idle node)
               the old value gets stale and drifts back to a prior (0.75) with time constant 500 ms
    resp_ms    = recent mean response time (wait + service) of finished jobs
the detector (detectors.py) then turns these into overload flags
"""
from collections import deque

import numpy as np

import config as C
import mig_config as M


class NodeMonitor:

    def __init__(self, env, cluster, detector, dt=M.DT_MONITOR_MS, trace=False):
        self.env, self.cluster, self.detector, self.dt = env, cluster, detector, dt
        self.keys = list(cluster.queues)
        self._last = {k: (0.0, 0.0, 0.0) for k in self.keys}
        # node level
        self.eff = {n: 1.0 for n in C.NODE_IDS}                     # EWMA
        self.eff_raw = {n: None for n in C.NODE_IDS}                # this window (None = not measured)
        self.eff_hist = {n: deque(maxlen=M.HISTORY) for n in C.NODE_IDS}
        self.node_flag = {n: False for n in C.NODE_IDS}
        # queue level
        self.util = {k: 0.0 for k in self.keys}
        self.qlen = {k: 0 for k in self.keys}
        self.backlog = {k: 0.0 for k in self.keys}
        self.backlog_hist = {k: deque(maxlen=M.HISTORY) for k in self.keys}
        self.resp = {k: 0.0 for k in self.keys}
        self.queue_flag = {k: False for k in self.keys}
        self.n_samples = 0
        self.trace = [] if trace else None
        self._stale_k = 1.0 - float(np.exp(-dt / M.EFF_STALE_TAU_MS))
        self.listeners = []                                         # called after every sample

    # ---- the loop ---------------------------------------------------------------------
    def loop(self):
        while self.cluster.active:
            yield self.env.timeout(self.dt)
            self.sample()
            for f in self.listeners:
                f()

    def sample(self):
        now = self.env.now
        self.n_samples += 1
        work = {n: 0.0 for n in C.NODE_IDS}
        rated = {n: 0.0 for n in C.NODE_IDS}
        busyw = {n: 0.0 for n in C.NODE_IDS}
        for k in self.keys:
            q = self.cluster.queues[k]
            busy, bw, wd = q.counters(now)
            b0, bw0, wd0 = self._last[k]
            self._last[k] = (busy, bw, wd)
            self.util[k] = min(1.0, (busy - b0) / self.dt)
            work[k[0]] += wd - wd0
            rated[k[0]] += (bw - bw0) * q.speed
            busyw[k[0]] += bw - bw0
            self.qlen[k] = len(q.present)
            svc = list(q.recent_service)
            self.resp[k] = float(np.mean(svc) + q.recent_mean_wait()) if svc else 0.0
        for n in C.NODE_IDS:
            if busyw[n] >= M.MIN_BUSY_FRAC * self.dt and rated[n] > 0:
                raw = work[n] / rated[n]
                self.eff_raw[n] = raw
                self.eff[n] = M.EWMA_ALPHA * raw + (1 - M.EWMA_ALPHA) * self.eff[n]
            else:                       # not measured: the old value gets stale, drift back to the prior
                self.eff_raw[n] = None
                self.eff[n] += (M.EFF_PRIOR - self.eff[n]) * self._stale_k
            self.eff_hist[n].append(self.eff[n])
        for k in self.keys:
            self.backlog[k] = self.cluster.queues[k].backlog_ms(self.eff[k[0]])
            self.backlog_hist[k].append(self.backlog[k])
        self.detector.update(self)
        if self.trace is not None:
            for n in C.NODE_IDS:
                p, m = (n, "perc"), (n, "map")
                self.trace.append((now, n, self.eff[n], self.eff_raw[n], self.node_flag[n],
                                   self.util[p], self.util[m], self.backlog[p], self.backlog[m],
                                   self.queue_flag[p], self.queue_flag[m]))

    # ---- what the migrator asks ----------------------------------------------------------
    def is_overloaded(self, node, svc):
        return self.node_flag[node] or self.queue_flag[(node, svc)]

    def slope(self, node):
        # efficiency change per sample over the last 3 samples (negative = getting worse)
        h = self.eff_hist[node]
        if len(h) < 3:
            return 0.0
        return (h[-1] - h[-3]) / 2.0

    def stability_risk(self, node, svc):
        # 0 = stable, 1 = about to be overloaded (used as penalty by the proposed selector)
        e = self.eff[node]
        r = (M.RISK_W_EFF * max(0.0, 1.0 - e) / (1.0 - M.EFF_THRESHOLD)
             + M.RISK_W_TREND * min(1.0, max(0.0, -self.slope(node)) / M.RISK_TREND_SCALE)
             + M.RISK_W_UTIL * max(0.0, self.util[(node, svc)] - 0.7) / 0.3)
        return float(min(1.0, r))

    TRACE_COLS = ["t", "node", "eff", "eff_raw", "node_flag", "util_perc", "util_map",
                  "backlog_perc", "backlog_map", "flag_perc", "flag_map"]
