"""
node_selection.py - migration decision + next-best-node selection (cost-based stay-or-move)

CostModel = latency estimates, reusing the latency-aware scheduler's pieces:
    stay at node c:   T_stay = ahead_c/eff_c + left/eff_c + down(c)
    move to node n:   T_mig(n) = T_ckpt + T_transfer(c->n, input + state) + T_restore
                                 + W_n + setup_n + remaining_work/(speed_n * eff_n) + down(n)
        W_n    = max(wait estimator (XGBoost, LatencyAware._waits), backlog_n / eff_n)
        down() = O1 stage: inter-fog transfer of the O1 result to the O2 node
                 last stage: return to the robot's PREDICTED AP + handover (LatencyAware._return_estimate)
        transfer uses environment.inter_fog_ms = link delay + size / bandwidth

ProposedSelector: penalised score = T_mig(n) * (1 + kappa * risk_n), risk from the monitor
    (low efficiency, falling trend, high util). candidates that are overloaded or offline are excluded.
    migrate to argmin only if T_stay - score > max(margin * T_stay, min_gain)
BasicSelector: classic reactive one -> move to the node with the fewest committed jobs, always,
    ignores network, task state, remaining work and stability
"""
from dataclasses import dataclass, field
from types import SimpleNamespace

import config as C
import mig_config as M
from environment import inter_fog_ms
from policies import LatencyAware, node_online


@dataclass
class Choice:
    target: str = None
    t_stay: float = float("nan")
    t_mig: float = float("nan")         # unpenalised estimate for the target
    score: float = float("nan")         # penalised
    risk: float = float("nan")
    phase: str = ""
    candidates: list = field(default_factory=list)
    stay_detail: dict = None


class CostModel:

    def __init__(self, cluster, monitor, workload, policy):
        self.cluster, self.mon, self.wl = cluster, monitor, workload
        # reuse the LatencyAware estimators; if the initial policy isnt LatencyAware, make a helper
        if isinstance(policy, LatencyAware):
            self.est = policy
        else:
            from predictor import WaitPredictor
            self.est = LatencyAware(WaitPredictor())
        self._pops_t, self._pops = None, None

    def pops(self):
        now = self.cluster.env.now
        if self._pops_t != now:
            self._pops = {ap: self.wl.zone_population(ap, now) for ap in C.ACCESS_POINTS}
            self._pops_t = now
        return self._pops

    @staticmethod
    def input_kb(task):
        r = task.req
        return r.upload_kb if task.stage == 1 else r.o1_result_kb

    @staticmethod
    def state_kb(task, running):
        return M.STATE_KB.get((task.req.kind, task.stage), 20.0) if running else 0.0

    def downstream(self, node, task, t_done):
        r = task.req
        if task.next_node is not None:                       # O1: result goes to the O2 node
            return inter_fog_ms(node, task.next_node, r.o1_result_kb)
        ctx = SimpleNamespace(now=self.cluster.env.now, workload=self.wl, ap=task.ap0)
        ret, ho, _ = self.est._return_estimate(r, ctx, node, t_done, self.pops())
        return ret + ho

    def stay(self, task, detail=False):
        q = self.cluster.q(task.node, task.svc)
        eff = self.mon.eff[task.node]
        ahead = q.ahead_ms(task, eff) if task.phase == "queued" else 0.0
        left = q.time_left(task, eff)
        down = self.downstream(task.node, task, self.cluster.env.now + ahead + left)
        if detail:
            return dict(node=task.node, eff=eff, ahead=ahead, left=left, down=down, total=ahead + left + down)
        return ahead + left + down

    def candidates(self, task, nodes):
        # estimated total for moving to each node in nodes
        now = self.cluster.env.now
        src_q = self.cluster.q(task.node, task.svc)
        _, work = src_q.live_left(task)
        running = task.phase == "running"
        ckpt = M.CHECKPOINT_MS if running else 0.0
        restore = M.RESTORE_MS if running else M.REQUEUE_MS
        size = self.input_kb(task) + self.state_kb(task, running)
        qs = [self.cluster.q(n, task.svc) for n in nodes]
        rows = [q.features(task.stage, work) for q in qs]
        ml = self.est._waits(qs, rows) if qs else []
        out = []
        for n, q, w_ml in zip(nodes, qs, ml):
            eff = self.mon.eff[n]
            xfer = inter_fog_ms(task.node, n, size)
            wait = max(float(w_ml), q.backlog_ms(eff))
            proc = q.setup_ms + work / (q.speed * max(eff, 1e-3))
            part = ckpt + xfer + restore + wait + proc
            down = self.downstream(n, task, now + part)
            out.append(dict(node=n, ckpt=ckpt, transfer=xfer, restore=restore, wait=wait, proc=proc,
                            down=down, total=part + down, size_kb=size,
                            risk=self.mon.stability_risk(n, task.svc)))
        return out

    def targets(self, task):
        now = self.cluster.env.now
        return [n for n in C.NODE_IDS if n != task.node and node_online(n, now)
                and not self.mon.is_overloaded(n, task.svc)]


class ProposedSelector:
    name = "proposed"

    def __init__(self, cost, kappa=M.KAPPA, margin=M.MARGIN, min_gain=M.MIN_GAIN_MS):
        self.cost, self.kappa, self.margin, self.min_gain = cost, kappa, margin, min_gain

    def choose(self, task):
        sd = self.cost.stay(task, detail=True)
        ch = Choice(phase=task.phase, t_stay=sd["total"], stay_detail=sd)
        cands = self.cost.candidates(task, self.cost.targets(task))
        for c in cands:
            c["score"] = c["total"] * (1.0 + self.kappa * c["risk"])
        ch.candidates = cands
        if not cands:
            return ch
        best = min(cands, key=lambda c: c["score"])
        if ch.t_stay - best["score"] > max(self.margin * ch.t_stay, self.min_gain):
            ch.target, ch.t_mig, ch.score, ch.risk = best["node"], best["total"], best["score"], best["risk"]
        return ch


class BasicSelector:
    name = "basic"

    def __init__(self, cost):
        self.cost = cost

    def choose(self, task):
        ch = Choice(phase=task.phase)
        nodes = self.cost.targets(task)
        if nodes:
            ch.target = min(nodes, key=lambda n: len(self.cost.cluster.q(n, task.svc).jobs))
        return ch


def make_selector(name, cost, cfg):
    if name == "basic":
        return BasicSelector(cost)
    return ProposedSelector(cost, kappa=cfg.get("kappa", M.KAPPA), margin=cfg.get("margin", M.MARGIN),
                            min_gain=cfg.get("min_gain", M.MIN_GAIN_MS))
