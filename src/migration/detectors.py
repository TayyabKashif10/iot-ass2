"""
detectors.py - when is a node overloaded? (overload detection)

ThresholdDetector (basic): looks at the latest sample only, no smoothing, no trend
    node overloaded  if  raw efficiency < 0.5 in this window
    queue overloaded if  util >= 0.9 and >= 3 tasks present

TrendDetector (proposed): a node is overloaded / its performance is declining when
    (i)   low efficiency : efficiency EWMA < 0.5  (processes at < 50 % of its rated capacity), or
    (ii)  falling trend  : efficiency fell by >= 0.15 per sample over the last 3 samples and is
                           already below 0.75 (early warning, before it is below the threshold)
    a service queue is overloaded when
    (iii) congestion     : util >= 0.9 with >= 3 tasks present, or
    (iv)  rising backlog : backlog >= 100 ms and it went up in each of the last 2 samples
    node flags clear only when efficiency is back above 0.6 and not falling (hysteresis)
the detector is only a trigger: the migrator still checks for every task if moving it pays off
"""
import config as C
import mig_config as M


class ThresholdDetector:
    name = "threshold"

    def update(self, mon):
        for n in C.NODE_IDS:
            raw = mon.eff_raw[n]
            mon.node_flag[n] = raw is not None and raw < M.BASIC_EFF
        for k in mon.keys:
            mon.queue_flag[k] = mon.util[k] >= M.BASIC_UTIL and mon.qlen[k] >= M.BASIC_QLEN


class TrendDetector:
    name = "trend"

    def update(self, mon):
        for n in C.NODE_IDS:
            e, s = mon.eff[n], mon.slope(n)
            low = e < M.EFF_THRESHOLD
            falling = s <= -M.EFF_FALL_RATE and e < M.EFF_WARN
            if mon.node_flag[n]:
                if e > M.EFF_CLEAR and s >= 0.0:
                    mon.node_flag[n] = False
            elif low or falling:
                mon.node_flag[n] = True
        for k in mon.keys:
            h = mon.backlog_hist[k]
            congested = mon.util[k] >= M.CONGEST_UTIL and mon.qlen[k] >= M.CONGEST_QLEN
            rising = (mon.backlog[k] >= M.CONGEST_BACKLOG_MS and len(h) > M.CONGEST_TREND_N
                      and all(h[-i] > h[-i - 1] for i in range(1, M.CONGEST_TREND_N + 1)))
            mon.queue_flag[k] = congested or rising


def make_detector(name):
    return {"threshold": ThresholdDetector, "trend": TrendDetector}[name]()
