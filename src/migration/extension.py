"""
extension.py - plugs the migration module into the fog simulator (simulator.run)

    from extension import make_extension
    out = simulator.run(workload, policy, extension=make_extension("proposed"))

implements the 4 hooks simulator.run() calls when extension is not None:
    make_cluster(env, seed, workload)  -> FogCluster with PreemptibleQueue queues
    start(env, cluster, workload, policy) -> starts the monitor (+ migrator if enabled)
    execute_stage(...)                 -> generator, returns (wait, proc, final_node)
    annotate(rec, req, a, b)           -> adds the migration columns to the request log
after the run: ext.migrator.events (one row per migration), ext.monitor.trace (if trace=True)
"""
import mig_config as M
from detectors import make_detector
from engine import PreemptibleQueue
from environment import FogCluster
from migrator import Migrator
from monitor import NodeMonitor
from node_selection import CostModel, make_selector


class MigrationExtension:

    def __init__(self, approach="proposed", dt=M.DT_MONITOR_MS, trace=False, monitor=True, **overrides):
        if approach not in M.APPROACHES:
            raise ValueError(approach)
        self.approach = approach
        self.cfg = dict(M.APPROACHES[approach], **overrides)
        self.dt, self.trace, self.use_monitor = dt, trace, monitor
        self.migrates = self.cfg["detector"] is not None

    # hook 1
    def make_cluster(self, env, seed, workload):
        self.env, self.workload = env, workload
        self.cluster = FogCluster(env, seed, queue_cls=PreemptibleQueue)
        # 'none' still monitors with the proposed detector (observe only, for the traces)
        self.detector = make_detector(self.cfg["detector"] or "trend")
        self.monitor = NodeMonitor(env, self.cluster, self.detector, self.dt, self.trace)
        self.migrator = Migrator(env, self.cluster, self.monitor, workload, self.cfg)
        return self.cluster

    # hook 2
    def start(self, env, cluster, workload, policy):
        if self.migrates:
            cost = CostModel(cluster, self.monitor, workload, policy)
            self.migrator.bind(make_selector(self.cfg["selector"], cost, self.cfg), cost)
            self.monitor.listeners.append(self.migrator.on_tick)
        if self.use_monitor or self.migrates:
            env.process(self.monitor.loop())

    # hook 3
    def execute_stage(self, req, key, node, svc, work, noise, next_node=None, ap0=None):
        return (yield from self.migrator.execute_stage(req, key, node, svc, work, noise, next_node, ap0))

    # hook 4
    def annotate(self, rec, req, a, b):
        ts = [self.migrator.finished.pop(k) for k in ((req.rid, 1), (req.rid, 2)) if k in self.migrator.finished]
        if self.migrator.keep:                     # demo: keep the stage objects (segments, path)
            self.migrator.kept[req.rid] = ts
        rec["n_mig"] = sum(t.n_mig for t in ts)
        rec["mig_ckpt"] = sum(t.mig_ckpt for t in ts)
        rec["mig_transfer"] = sum(t.mig_transfer for t in ts)
        rec["mig_restore"] = sum(t.mig_restore for t in ts)
        rec["mig_delay"] = rec["mig_ckpt"] + rec["mig_transfer"] + rec["mig_restore"]
        rec["A_final"], rec["B_final"] = a, b
        rec["mig_path"] = ";".join(f"O{t.key[1] if req.has_o1 else 2}:{'>'.join(t.path)}"
                                   for t in ts if t.n_mig) or ""


def make_extension(name, **kw):
    return MigrationExtension(name, **kw)
