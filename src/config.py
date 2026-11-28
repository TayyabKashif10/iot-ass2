"""
config.py - all the numbers go here

everything is in ms, sizes in KB, bandwidth in Mbps (dont mix them up!!)
numbers are kinda made up, they just look reasonable for a warehouse. not measured
"""

# ---------------------------------------------------------------------------
# warehouse size + wifi APs (3 of them, from ass1 table 4)
# ---------------------------------------------------------------------------
WAREHOUSE_LENGTH_M = 90.0          # one long corridor
ZONE_WIDTH_M = 30.0                # 1 AP per zone
ACCESS_POINTS = ["AP1", "AP2", "AP3"]

ROBOT_SPEED_MPS = 1.5              # how fast robots go
DWELL_S = (2.0, 8.0)               # wait time at a pick spot, seconds

# wifi, robots in the same zone share it so it gets slower
WIFI_THROUGHPUT_MBPS = 30.0        # speed with just 1 robot
WIFI_CONTENTION_K = 20.0           # formula: throughput / (1 + n/K)
WIFI_ACCESS_DELAY_MS = 2.0         # random delay, exponential
HANDOVER_PENALTY_MS = 30.0         # extra penalty if robot switched AP while waiting

# ---------------------------------------------------------------------------
# fog nodes, 4 of them
#   perc_speed / map_speed : how fast vs normal cpu (1.0 = normal)
#   map_setup_ms : extra time if map isnt preloaded
#   home_ap : which AP its next to (baseline uses this)
# ---------------------------------------------------------------------------
FOG_NODES = {
    "F1": dict(perc_speed=1.0, map_speed=1.0, gpu=False, map_setup_ms=0.0,  home_ap="AP1"),
    "F2": dict(perc_speed=1.0, map_speed=1.0, gpu=False, map_setup_ms=0.0,  home_ap="AP2"),
    "F3": dict(perc_speed=0.7, map_speed=0.9, gpu=False, map_setup_ms=0.0,  home_ap="AP3"),
    # gpu box. super fast at perception but map isnt loaded so it pays setup every time
    "F4": dict(perc_speed=3.0, map_speed=1.2, gpu=True,  map_setup_ms=20.0, home_ap=None),
}
NODE_IDS = list(FOG_NODES)

# secret background load on nodes (other stuff running on them).
# slowdown just jumps to a new value every ~8s
SLOWDOWN_RANGE = (1.0, 1.8)
SLOWDOWN_MEAN_PERIOD_MS = 8000.0

# wired delay from AP to node (ms), one way
AP_TO_FOG_DELAY_MS = {
    "AP1": {"F1": 1.0, "F2": 3.0, "F3": 5.0, "F4": 4.0},
    "AP2": {"F1": 3.0, "F2": 1.0, "F3": 3.0, "F4": 3.0},
    "AP3": {"F1": 5.0, "F2": 3.0, "F3": 1.0, "F4": 4.0},
}
BACKBONE_MBPS = 1000.0
INTER_FOG_DELAY_MS = 2.0           # delay between any 2 nodes
INTER_FOG_EXTRA_F4_MS = 1.0        # F4 is a bit further
INTER_FOG_MBPS = 1000.0

# ---------------------------------------------------------------------------
# task types (normal mix, heavy mix is further down)
#   route : urgent obstacle thing -> needs O1 (perception) then O2 (map)
#   inventory : just O2, small
# nominal_*_ms = time on a speed 1.0 node, before slowdown and noise
# ---------------------------------------------------------------------------
TASK_TYPES = {
    "route": dict(prob=0.6, upload_kb=30.0, o1_ms=35.0, o1_result_kb=10.0,
                  o2_ms=25.0, result_kb=4.0, deadline_ms=150.0),
    "inventory": dict(prob=0.4, upload_kb=2.0, o1_ms=None, o1_result_kb=0.0,
                      o2_ms=6.0, result_kb=1.0, deadline_ms=400.0),
}
WORK_JITTER = (0.8, 1.2)           # random size wiggle per request
SERVICE_NOISE_SIGMA = 0.25         # noise on service time (lognormal)

SENSE_EDGE_MS = 5.0                # robot side prep time
SCHEDULE_MS = {"simple": 0.5, "proposed": 2.0}   # T_schedule from eq 1

# ---------------------------------------------------------------------------
# Traffic
# ---------------------------------------------------------------------------
REQUEST_RATE_PER_S = 0.6           # requests / robot / sec
FLEET_SIZES = [30, 50]             # fleet sizes we test
TRAIN_FLEETS = [10, 30, 50]        # fleet sizes for training data
TRAFFIC_MODES = ["normal", "burst"]
# burst mode: some robots hang around AP2's zone, and every so often
# an aisle gets blocked and they send way more requests
HOTSPOT_FRACTION = 0.5
HOTSPOT_ZONE = (30.0, 60.0)
BURST_PERIOD_MS = 60000.0
BURST_LENGTH_MS = 15000.0
BURST_RATE_MULT = 2.0

STATUS_PERIOD_MS = 1000.0          # status report every ~1s (ass1 3.2)

SIM_DURATION_MS = 300_000.0        # 5 min per run
WARMUP_MS = 10_000.0               # ignore first 10s, system is still warming up

EVAL_SEEDS = [1, 2, 3, 4, 5]
TRAIN_SEEDS = [101, 102, 103]      # 101,102 for training, 103 for testing

# ---------------------------------------------------------------------------
# operating conditions (ass1 table 4). each one just overrides a few values from above
# ---------------------------------------------------------------------------
# degraded node: some heavy job (backup or whatever) slows one node down every now and then
DEGRADED_NODE = None
DEGRADE_PERIOD_MS = 60000.0
DEGRADE_WINDOW_MS = (20000.0, 40000.0)   # when its active in each period
DEGRADE_MULT = 3.0
# node failure: node cant take new tasks for a while
# (stuff already in the queue still finishes)
FAILED_NODE = None
FAIL_WINDOW_MS = (100_000.0, 200_000.0)

HEAVY_TASK_TYPES = {
    "route": dict(prob=0.55, upload_kb=30.0, o1_ms=35.0, o1_result_kb=10.0,
                  o2_ms=25.0, result_kb=4.0, deadline_ms=150.0),
    "inventory": dict(prob=0.35, upload_kb=2.0, o1_ms=None, o1_result_kb=0.0,
                      o2_ms=6.0, result_kb=1.0, deadline_ms=400.0),
    # big lidar scan, heavy for both O1 and O2
    "remap": dict(prob=0.10, upload_kb=120.0, o1_ms=120.0, o1_result_kb=40.0,
                  o2_ms=60.0, result_kb=20.0, deadline_ms=400.0),
}

CONDITIONS = {
    "heavy_mix": {"TASK_TYPES": HEAVY_TASK_TYPES},                 # 10% heavy remap jobs
    "degraded": {"DEGRADED_NODE": "F2"},                           # F2 3x slower for 20s out of every 60s
    "failure": {"FAILED_NODE": "F2"},                              # F2 down from 100s to 200s
    "complex": {"TASK_TYPES": HEAVY_TASK_TYPES,                    # everything at once
                "DEGRADED_NODE": "F3", "FAILED_NODE": "F2"},
}
TRAIN_CONDITIONS = ["heavy_mix", "degraded", "failure"]  # complex is NOT in training on purpose

_BASE = {k: globals()[k] for k in ("TASK_TYPES", "DEGRADED_NODE", "FAILED_NODE")}
CONDITION = None


def apply_condition(name):
    # switch the globals to the chosen condition
    g = globals()
    g.update(_BASE)
    g.update(CONDITIONS[name])
    g["CONDITION"] = name
