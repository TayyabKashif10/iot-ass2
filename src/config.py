"""
config.py - every scenario parameter lives here.

Time unit used throughout the code: milliseconds (ms).
Sizes: kilobytes (KB). Bandwidth: megabits per second (Mbps).

The numbers are illustrative (chosen to be plausible for a warehouse
Wi-Fi + wired backbone + local fog servers), not measured from a real site.
"""

# ---------------------------------------------------------------------------
# Warehouse geometry and Wi-Fi access points (3 APs, ass1 Table 4)
# ---------------------------------------------------------------------------
WAREHOUSE_LENGTH_M = 90.0          # robots move along a 90 m main corridor
ZONE_WIDTH_M = 30.0                # each AP covers one 30 m zone
ACCESS_POINTS = ["AP1", "AP2", "AP3"]

ROBOT_SPEED_MPS = 1.5              # robot travel speed
DWELL_S = (2.0, 8.0)               # pause at each pick location (uniform range, seconds)

# Wi-Fi link (shared by robots in the same zone -> contention)
WIFI_THROUGHPUT_MBPS = 30.0        # effective per-AP throughput with 1 robot
WIFI_CONTENTION_K = 20.0           # throughput / (1 + n_robots_in_zone / K)
WIFI_ACCESS_DELAY_MS = 2.0         # mean channel-access + propagation delay (exp. distributed)
HANDOVER_PENALTY_MS = 30.0         # extra delay if the robot changed AP before the result returns

# ---------------------------------------------------------------------------
# Fog nodes (4 heterogeneous nodes, ass1 Table 4)
#   perc_speed / map_speed : speed factor relative to a reference CPU (1.0)
#   map_setup_ms          : setup cost if the map service is NOT preloaded
#   home_ap               : AP whose zone this node serves (used by the baseline)
# ---------------------------------------------------------------------------
FOG_NODES = {
    "F1": dict(perc_speed=1.0, map_speed=1.0, gpu=False, map_setup_ms=0.0,  home_ap="AP1"),
    "F2": dict(perc_speed=1.0, map_speed=1.0, gpu=False, map_setup_ms=0.0,  home_ap="AP2"),
    "F3": dict(perc_speed=0.7, map_speed=0.9, gpu=False, map_setup_ms=0.0,  home_ap="AP3"),
    # GPU server in the server room: very fast perception, map service not
    # preloaded (pays a setup cost each time it runs a coordination task)
    "F4": dict(perc_speed=3.0, map_speed=1.2, gpu=True,  map_setup_ms=20.0, home_ap=None),
}
NODE_IDS = list(FOG_NODES)

# Hidden background load on each node (other warehouse services sharing the
# server).  A piecewise-constant slowdown factor that changes every ~8 s.
SLOWDOWN_RANGE = (1.0, 1.8)
SLOWDOWN_MEAN_PERIOD_MS = 8000.0

# One-way wired delay AP -> fog node (ms): switching + propagation
AP_TO_FOG_DELAY_MS = {
    "AP1": {"F1": 1.0, "F2": 3.0, "F3": 5.0, "F4": 4.0},
    "AP2": {"F1": 3.0, "F2": 1.0, "F3": 3.0, "F4": 3.0},
    "AP3": {"F1": 5.0, "F2": 3.0, "F3": 1.0, "F4": 4.0},
}
BACKBONE_MBPS = 1000.0
INTER_FOG_DELAY_MS = 2.0           # base delay between any two fog nodes
INTER_FOG_EXTRA_F4_MS = 1.0        # server room is one switch further away
INTER_FOG_MBPS = 1000.0

# ---------------------------------------------------------------------------
# Request / task types (base mix; the heavy mix used by some conditions is below)
#   route     : urgent obstruction report -> O1 perception + O2 route/map update
#   inventory : routine inventory update  -> O2 only (light)
# nominal_*_ms : processing time on a speed-1.0 node (before slowdown/noise)
# ---------------------------------------------------------------------------
TASK_TYPES = {
    "route": dict(prob=0.6, upload_kb=30.0, o1_ms=35.0, o1_result_kb=10.0,
                  o2_ms=25.0, result_kb=4.0, deadline_ms=150.0),
    "inventory": dict(prob=0.4, upload_kb=2.0, o1_ms=None, o1_result_kb=0.0,
                      o2_ms=6.0, result_kb=1.0, deadline_ms=400.0),
}
WORK_JITTER = (0.8, 1.2)           # per-request size variation (uniform factor)
SERVICE_NOISE_SIGMA = 0.25         # lognormal noise on actual service time

SENSE_EDGE_MS = 5.0                # sensing + filtering + request preparation on robot
SCHEDULE_MS = {"simple": 0.5, "proposed": 2.0}   # modelled T_schedule (Eq. 1)

# ---------------------------------------------------------------------------
# Traffic
# ---------------------------------------------------------------------------
REQUEST_RATE_PER_S = 0.6           # mean requests per robot per second
FLEET_SIZES = [30, 50]             # evaluated fleet sizes
TRAIN_FLEETS = [10, 30, 50]        # fleet sizes used to generate ML training data
TRAFFIC_MODES = ["normal", "burst"]
# burst mode: a fraction of robots works in a busy aisle inside AP2's zone;
# every BURST_PERIOD a blocked-aisle incident multiplies their request rate.
HOTSPOT_FRACTION = 0.5
HOTSPOT_ZONE = (30.0, 60.0)
BURST_PERIOD_MS = 60000.0
BURST_LENGTH_MS = 15000.0
BURST_RATE_MULT = 2.0

STATUS_PERIOD_MS = 1000.0          # node status report period (ass1 3.2: ~1 s)

SIM_DURATION_MS = 300_000.0        # 5 simulated minutes per run
WARMUP_MS = 10_000.0               # requests generated before this are not measured

EVAL_SEEDS = [1, 2, 3, 4, 5]
TRAIN_SEEDS = [101, 102, 103]      # 101-102 train the predictor, 103 is its test set

# ---------------------------------------------------------------------------
# Operating conditions (ass1 Table 4: task mix, "overloaded/unavailable fog
# nodes").  Each condition is a small set of overrides of the values above.
# ---------------------------------------------------------------------------
# degraded node: periodically a heavy background job (e.g. backup, re-indexing)
# runs on one node and multiplies its slowdown.
DEGRADED_NODE = None
DEGRADE_PERIOD_MS = 60000.0
DEGRADE_WINDOW_MS = (20000.0, 40000.0)   # active part of each period
DEGRADE_MULT = 3.0
# node failure: node unreachable for new tasks during a time window
# (already-queued tasks still drain, as for a node taken out for maintenance)
FAILED_NODE = None
FAIL_WINDOW_MS = (100_000.0, 200_000.0)

HEAVY_TASK_TYPES = {
    "route": dict(prob=0.55, upload_kb=30.0, o1_ms=35.0, o1_result_kb=10.0,
                  o2_ms=25.0, result_kb=4.0, deadline_ms=150.0),
    "inventory": dict(prob=0.35, upload_kb=2.0, o1_ms=None, o1_result_kb=0.0,
                      o2_ms=6.0, result_kb=1.0, deadline_ms=400.0),
    # heavy LiDAR scan -> 3-D obstacle model (O1) -> local map rebuild (O2)
    "remap": dict(prob=0.10, upload_kb=120.0, o1_ms=120.0, o1_result_kb=40.0,
                  o2_ms=60.0, result_kb=20.0, deadline_ms=400.0),
}

CONDITIONS = {
    "heavy_mix": {"TASK_TYPES": HEAVY_TASK_TYPES},                 # 10 % heavy LiDAR remap jobs
    "degraded": {"DEGRADED_NODE": "F2"},                           # F2 x3 slower 20 s of every 60 s
    "failure": {"FAILED_NODE": "F2"},                              # F2 down from 100 s to 200 s
    "complex": {"TASK_TYPES": HEAVY_TASK_TYPES,                    # all of the above combined
                "DEGRADED_NODE": "F3", "FAILED_NODE": "F2"},
}
TRAIN_CONDITIONS = ["heavy_mix", "degraded", "failure"]  # "complex" is never seen in training

_BASE = {k: globals()[k] for k in ("TASK_TYPES", "DEGRADED_NODE", "FAILED_NODE")}
CONDITION = None


def apply_condition(name):
    """Set the module-level parameters for one operating condition."""
    g = globals()
    g.update(_BASE)
    g.update(CONDITIONS[name])
    g["CONDITION"] = name
