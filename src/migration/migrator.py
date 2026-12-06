"""
migrator.py - runs the stages of a request and moves them when their node is overloaded

execute_stage(): the stage (O1 or O2) of one request. it runs on PreemptibleQueue.serve();
    if it gets interrupted, the migration procedure runs and it continues on the new node.
on_tick(): called after every monitor sample. for every task on an overloaded queue
    (back of the queue first) it asks the selector stay or move; if move:
migration procedure
    1. decide + reserve: reservation (Job) is moved src -> dst right away, so the next
       decisions (migrator and the placement scheduler) already see it
    2. freeze: interrupt the stage process; a waiting task leaves the queue, a running one keeps
       its progress (checkpoint), worker is released
    3. checkpoint: T_ckpt = 1.5 ms (running tasks only)
    4. transfer: input data + state over the inter-fog link (delay + size / bandwidth)
    5. restore: 1.0 ms (running) or 0.3 ms re-admission (waiting), then queue at dst
       and continue with the remaining work
guards: max migrations per task, cooldown, overloaded nodes are never targets
"""
import mig_config as M
from engine import EPS, TaskState
from environment import inter_fog_ms


class Migrator:

    def __init__(self, env, cluster, monitor, workload, cfg):
        self.env, self.cluster, self.mon, self.wl, self.cfg = env, cluster, monitor, workload, cfg
        self.selector = None              # set in bind() once the policy is known
        self.cost = None
        self.tasks = {}                   # key -> TaskState (at a node now)
        self.finished = {}                # key -> TaskState, read by annotate()
        self.kept = {}                    # rid -> [TaskState], only with keep_candidates
        self.events = []                  # one row per migration
        self.n_decisions = 0              # stay-or-move evaluations
        self.keep = cfg.get("keep_candidates", False)   # demo: keep the candidate tables

    def bind(self, selector, cost):
        self.selector, self.cost = selector, cost

    # ---- the stage process --------------------------------------------------------------
    def execute_stage(self, req, key, node, svc, work, noise, next_node, ap0):
        task = TaskState(req=req, key=key, svc=svc, stage=key[1], node=node, work_left=work,
                         work_total=work, noise=noise, next_node=next_node, ap0=ap0)
        task.proc = self.env.active_process
        task.path = [node]
        task.pending = None
        task.segments = []                # (node, t_arrive, wait, proc, status), for the demo gantt
        self.tasks[key] = task
        while True:
            q = self.cluster.q(task.node, svc)
            status, w, p, cause = yield from q.serve(task, self.wl.slowdown[task.node])
            task.wait_total += w
            task.proc_total += p
            task.segments.append((q.node, self.env.now - w - p, w, p, status))
            if status == "done":
                break
            if task.work_left <= EPS and task.setup_left <= EPS:
                # finished in the same instant as the decision -> nothing to move, undo the reservation
                self.cluster.q(cause.target, svc).transfer_out(key)
                self.cluster.q(cause.target, svc).inbound.pop(key, None)
                task.pending = None
                break
            yield from self._procedure(task, cause, was_running=p > 0)
        del self.tasks[key]
        self.finished[key] = task
        return task.wait_total, task.proc_total, task.node

    def _procedure(self, task, ch, was_running):
        src, dst = task.node, ch.target
        task.phase = "migrating"
        task.left_nodes.append(src)
        ckpt = M.CHECKPOINT_MS if was_running else 0.0
        size = self.cost.input_kb(task) + self.cost.state_kb(task, was_running)
        xfer = inter_fog_ms(src, dst, size)
        restore = M.RESTORE_MS if was_running else M.REQUEUE_MS
        t0 = self.env.now
        yield self.env.timeout(ckpt + xfer + restore)
        task.mig_ckpt += ckpt
        task.mig_transfer += xfer
        task.mig_restore += restore
        task.n_mig += 1
        task.last_mig_t = self.env.now
        task.node = dst
        task.path.append(dst)
        task.pending = None
        self.events.append(dict(t=t0, rid=task.req.rid, kind=task.req.kind, stage=task.stage, svc=task.svc,
                                src=src, dst=dst, phase="running" if was_running else "queued",
                                progress=task.progress, size_kb=size, ckpt=ckpt, transfer=xfer,
                                restore=restore, t_stay=ch.t_stay, t_mig=ch.t_mig, score=ch.score,
                                risk=ch.risk, pingpong=dst in task.left_nodes, n_mig=task.n_mig,
                                **(dict(cands=ch.candidates, stay=ch.stay_detail) if self.keep else {})))

    # ---- decisions, after every monitor sample ---------------------------------------------
    def on_tick(self):
        now = self.env.now
        max_mig = self.cfg.get("max_mig", M.MAX_MIGRATIONS)
        for (node, svc), q in self.cluster.queues.items():
            if not q.present or not self.mon.is_overloaded(node, svc):
                continue
            for task in reversed(list(q.present.values())):        # back of the queue first
                if (task.pending is not None or task.phase == "migrating" or task.n_mig >= max_mig
                        or now - task.last_mig_t < M.COOLDOWN_MS):
                    continue
                self.n_decisions += 1
                ch = self.selector.choose(task)
                if ch.target is None:
                    continue
                # 1. reserve on the target now, so later decisions see it
                _, work = q.live_left(task)
                q.transfer_out(task.key)
                self.cluster.q(ch.target, svc).transfer_in(task.key, task.req.kind, work)
                task.pending = ch
                task.proc.interrupt(ch)                              # 2. freeze
