"""
mig_config.py - all the numbers for the ass3 migration module go here

same units as ass2: ms, KB, Mbps. ass2's config.py is NOT changed, we only read from it
(and pick the base operating condition with C.apply_condition like ass2 does)
"""

# ---------------------------------------------------------------------------
# base system: ass2 condition the migration scenarios run on top of
# heavy_mix = 10 % big remap jobs (120 ms O1), the long tasks are the ones that get hit
# by an overload while running so migration matters most there
# ---------------------------------------------------------------------------
BASE_CONDITION = "heavy_mix"
INITIAL_POLICY = "proposed"          # initial placement = ass2 technique (requirement 1)

# ---------------------------------------------------------------------------
# monitoring (requirement 3)
# ---------------------------------------------------------------------------
DT_MONITOR_MS = 25.0                 # monitor every 25 ms (tasks take ~10-200 ms)
DT_SWEEP_MS = [10.0, 25.0, 50.0, 100.0, 200.0]
EWMA_ALPHA = 0.8                     # smoothing of the efficiency measurement (1 = no smoothing)
HISTORY = 8                          # samples kept per node / queue (for trends)
MIN_BUSY_FRAC = 0.2                  # need >=20 % of the window busy to measure efficiency
EFF_PRIOR = 0.75                     # idle node: efficiency estimate drifts back to this ...
EFF_STALE_TAU_MS = 500.0             # ... with this time constant (old measurements get stale)

# proposed detector (TrendDetector)
EFF_THRESHOLD = 0.5                  # efficiency = measured rate / rated capacity, below = overloaded
EFF_FALL_RATE = 0.15                 # early warning: efficiency falls >= 0.15 per sample ...
EFF_WARN = 0.75                      # ... and is already below 0.75
EFF_CLEAR = 0.6                      # hysteresis: node flag clears above this (and not falling)
CONGEST_UTIL = 0.9                   # congestion: worker busy >= 90 % of the window ...
CONGEST_QLEN = 3                     # ... with >= 3 tasks present
CONGEST_BACKLOG_MS = 100.0           # or backlog (time to clear the queue) >= 100 ms ...
CONGEST_TREND_N = 2                  # ... and rising over the last 2 samples

# basic detector (ThresholdDetector): one sample, fixed thresholds, no trend / smoothing
BASIC_UTIL = 0.9
BASIC_QLEN = 3
BASIC_EFF = 0.5

# ---------------------------------------------------------------------------
# migration decision + next-best-node selection (requirement 4)
# ---------------------------------------------------------------------------
KAPPA = 1.0                          # stability penalty weight: cost * (1 + kappa * risk)
RISK_W_EFF = 0.5                     # risk = a*(1-eff)/(1-theta) + b*decline + c*util excess
RISK_W_TREND = 0.3
RISK_W_UTIL = 0.2
RISK_TREND_SCALE = 0.1               # efficiency drop per sample that counts as "fully declining"
MARGIN = 0.15                        # migrate only if it saves >15 % of the stay time ...
MIN_GAIN_MS = 8.0                    # ... and at least 8 ms
MAX_MIGRATIONS = 2                   # per task (stage)
COOLDOWN_MS = 200.0                  # per task, between migrations

# ---------------------------------------------------------------------------
# task state + migration procedure costs
# ---------------------------------------------------------------------------
CHECKPOINT_MS = 1.5                  # freeze + serialise a running task
RESTORE_MS = 1.0                     # deserialise + resume on the target
REQUEUE_MS = 0.3                     # a task still waiting in the queue: just re-admit it
# extra state of a RUNNING task (intermediate results, KB), on top of its input data
STATE_KB = {
    ("route", 1): 60.0,              # perception feature maps
    ("route", 2): 20.0,              # partial route search
    ("inventory", 1): 5.0,
    ("remap", 1): 250.0,             # partial 3-D obstacle model
    ("remap", 2): 80.0,
}

# ---------------------------------------------------------------------------
# dynamic load scenarios (requirement 2). generated from their own rng stream
# [seed, 777, k] so the ass2 workload (robots, requests, base slowdown) is unchanged
# load factor multiplies the ass2 hidden slowdown of the node
# ---------------------------------------------------------------------------
# short, intense load changes: faster than the ass2 scheduler's feedback (it learns a node got slow
# only from jobs that finished there), so tasks already placed get caught by them
BG_RATE_PER_S = 0.06                 # random background tasks per node per second (~1 per 17 s)
BG_MEAN_DURATION_S = 3.0             # exponential duration
BG_FACTOR_EACH = 4.0                 # each one takes ~80 % of the cpu -> x5 slower (processor sharing)
SUDDEN_MEAN_GAP_S = 12.0             # sudden spikes, a random node somewhere in the cluster
SUDDEN_MULT = (3.0, 6.0)
SUDDEN_DURATION_S = (2.0, 8.0)
GRADUAL_MEAN_GAP_S = 15.0            # gradual ramps, a random node
GRADUAL_PEAK = 5.0
GRADUAL_RAMP_S = 6.0                 # x1 -> x5 in 6 s
GRADUAL_HOLD_S = 4.0
GRADUAL_DOWN_S = 2.0
GRADUAL_STEP_S = 0.5                 # ramp made of 0.5 s steps (piecewise constant)
MAX_LOAD_FACTOR = 8.0                # events can overlap (mixed); total factor is capped at x8

SCENARIOS = {
    "random_bg": ["random_bg"],
    "sudden": ["sudden"],
    "gradual": ["gradual"],
    "mixed": ["random_bg", "sudden", "gradual"],
}
REFERENCE_SCENARIO = {"static": []}  # no dynamic load at all, only to measure the headroom
ALL_SCENARIOS = dict(SCENARIOS, **REFERENCE_SCENARIO)

# ---------------------------------------------------------------------------
# approaches compared (requirement 5)
# ---------------------------------------------------------------------------
_P = dict(detector="trend", selector="proposed", kappa=KAPPA, margin=MARGIN,
          min_gain=MIN_GAIN_MS, max_mig=MAX_MIGRATIONS)
APPROACHES = {
    "none": dict(detector=None, selector=None),                          # ass2, task stays
    "basic": dict(detector="threshold", selector="basic", max_mig=1),    # reactive threshold + least loaded
    "proposed": dict(_P),
    "proposed_no_stability": dict(_P, kappa=0.0),                        # ablations
    "proposed_no_trend": dict(_P, detector="threshold"),
    "proposed_no_margin": dict(_P, margin=0.0, min_gain=0.0),
}
MAIN_APPROACHES = ["none", "basic", "proposed"]
