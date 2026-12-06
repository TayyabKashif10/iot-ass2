"""
demo_migration.py - shows the migration module step by step, for the screenshots

part 1: dynamic load - the load events generated for the demo run
part 2: monitoring + overload detection - monitor samples of a node around an overload onset
part 3: migration decision - stay estimate vs. the candidate table of the next-best-node selection
part 4: migration procedure - what happened to that request, vs. the SAME request without migration
part 5: summary of the demo window (none / basic / proposed) + gantt figure (docs/migration/figures)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import pandas as pd                                  # noqa: E402

import config as C                                   # noqa: E402
import mig_config as M                               # noqa: E402
from dynamic_load import make_dynamic_workload       # noqa: E402
from extension import make_extension                 # noqa: E402
from monitor import NodeMonitor                      # noqa: E402
from policies import make_policy                     # noqa: E402
from predictor import WaitPredictor                  # noqa: E402
from simulator import run                            # noqa: E402

ROOT = HERE.parent.parent
FIG = ROOT / "docs" / "migration" / "figures"
LINE, DLINE = "-" * 100, "=" * 100
SCEN, N, TRAFFIC, SEED, UNTIL = "mixed", 30, "burst", 1, 60_000


def header(t):
    print(DLINE)
    print(t)
    print(DLINE)


def main():
    C.apply_condition(M.BASE_CONDITION)
    wl = make_dynamic_workload(N, TRAFFIC, SEED, SCEN)
    pred = WaitPredictor()
    runs = {}
    for ap in ["none", "basic", "proposed"]:
        ext = make_extension(ap, trace=(ap == "proposed"), keep_candidates=(ap == "proposed"))
        out = run(wl, make_policy(M.INITIAL_POLICY, pred), extension=ext, until=UNTIL)
        runs[ap] = (out["log"].set_index("rid"), ext)
    log, ext = runs["proposed"]
    mon_trace = pd.DataFrame(ext.monitor.trace, columns=NodeMonitor.TRACE_COLS)

    # ---- part 1 ---------------------------------------------------------------------------
    header(f"PART 1 - Dynamic load (scenario '{SCEN}', base condition '{M.BASE_CONDITION}', {N} robots, "
           f"{TRAFFIC} traffic, seed {SEED}, first {UNTIL/1000:.0f} s)")
    ev = wl.load_events
    for n in C.NODE_IDS:
        bg = [(s, e) for s, e in ev["bg"][n] if s < UNTIL]
        mu = [(s, e, m) for nd, s, e, m in ev["mult"] if nd == n and s < UNTIL]
        sud = [x for x in mu if (x[1] - x[0]) > M.GRADUAL_STEP_S * 1000 + 1]   # gradual = many 0.5 s steps
        print(f"{n}: {len(bg)} background tasks " +
              ", ".join(f"[{s/1000:.1f}-{e/1000:.1f} s]" for s, e in bg[:4]) + (" ..." if len(bg) > 4 else ""))
        if sud:
            print(f"    spikes/holds: " + ", ".join(f"x{m:.1f} [{s/1000:.1f}-{e/1000:.1f} s]" for s, e, m in sud[:5]))
    print("load factor multiplies the base hidden slowdown (1.0-1.8). same events for every approach.\n")

    # ---- pick a migration to explain: a running remap/route task, after warm-up -----------------
    E = ext.migrator.events
    # ... on a node that really is overloaded (ground-truth load factor >= 2), for the explanation
    # and placed the same way by the latency-aware scheduler in the no-migration run, so the comparison is like for like
    # (the outcome is NOT used to choose; the share of migrations that helped is in results/migration/summary.md)
    nl = runs["none"][0]
    real = [e for e in E if e["phase"] == "running" and e["t"] > 15_000
            and wl.slowdown[e["src"]].factor(e["t"]) >= 2.0 and e["progress"] > 0.05
            and (nl.loc[e["rid"], "A"], nl.loc[e["rid"], "B"]) == (log.loc[e["rid"], "A"], log.loc[e["rid"], "B"])]
    pick = next((e for e in real if e["kind"] == "remap"), None) or real[0]
    node, t_mig = pick["src"], pick["t"]

    # ---- part 2 ---------------------------------------------------------------------------
    header(f"PART 2 - Monitoring every {M.DT_MONITOR_MS:.0f} ms + overload detection on {node} "
           f"(trend detector: efficiency EWMA < {M.EFF_THRESHOLD} or falling fast; "
           f"or congestion)")
    tr = mon_trace[(mon_trace.node == node) & (mon_trace.t <= t_mig) & (mon_trace.t >= t_mig - 250)]
    print(f"{'t (s)':>9s}{'load f':>8s}{'true eff':>9s}{'eff raw':>9s}{'eff EWMA':>9s}{'util perc':>10s}"
          f"{'util map':>9s}{'backlog p':>10s}{'backlog m':>10s}  flags")
    for r in tr.itertuples():
        true_eff = 1.0 / wl.slowdown[node].at(r.t)
        flags = ",".join(x for x, on in [("NODE-OVERLOADED", r.node_flag), ("perc-congested", r.flag_perc),
                                         ("map-congested", r.flag_map)] if on)
        raw = f"{r.eff_raw:9.2f}" if pd.notna(r.eff_raw) else f"{'-':>9s}"
        print(f"{r.t/1000:9.3f}{wl.slowdown[node].factor(r.t):8.1f}{true_eff:9.2f}{raw}{r.eff:9.2f}"
              f"{r.util_perc:10.2f}{r.util_map:9.2f}{r.backlog_perc:10.1f}{r.backlog_map:10.1f}  {flags}")
    print("(load f and true eff are ground truth, the monitor only sees eff raw / EWMA from measured progress)\n")

    # ---- part 3 ---------------------------------------------------------------------------
    req = log.loc[pick["rid"]]
    header(f"PART 3 - Migration decision for request #{pick['rid']} ({pick['kind']}, stage O{pick['stage']}"
           f" on {node}/{pick['svc']}, {pick['phase']}, {100*pick['progress']:.0f} % done) at t = {t_mig/1000:.3f} s")
    sd = pick["stay"]
    print(f"STAY on {node}: efficiency {sd['eff']:.2f} -> wait ahead {sd['ahead']:.1f} + remaining {sd['left']:.1f}"
          f" + downstream {sd['down']:.1f} = T_stay {sd['total']:.1f} ms")
    print(f"{'target':8s}{'ckpt':>6s}{'xfer':>7s}{'restore':>8s}{'wait':>7s}{'proc':>7s}{'down':>7s}{'T_mig':>8s}"
          f"{'risk':>6s}{'score':>8s}")
    for c in sorted(pick["cands"], key=lambda c: c["score"]):
        star = "  <- next best node" if c["node"] == pick["dst"] else ""
        print(f"{c['node']:8s}{c['ckpt']:6.1f}{c['transfer']:7.2f}{c['restore']:8.1f}{c['wait']:7.1f}{c['proc']:7.1f}"
              f"{c['down']:7.1f}{c['total']:8.1f}{c['risk']:6.2f}{c['score']:8.1f}{star}")
    excl = [n for n in C.NODE_IDS if n != node and n not in [c["node"] for c in pick["cands"]]]
    if excl:
        print(f"excluded (overloaded themselves): {', '.join(excl)}")
    need = max(M.MARGIN * sd["total"], M.MIN_GAIN_MS)
    print(f"rule: migrate if T_stay - score > max({M.MARGIN:.2f} x T_stay, {M.MIN_GAIN_MS:.0f} ms) -> "
          f"{sd['total']:.1f} - {pick['score']:.1f} = {sd['total'] - pick['score']:.1f} > {need:.1f}  => MIGRATE to {pick['dst']}\n")

    # ---- part 4 ---------------------------------------------------------------------------
    header("PART 4 - Migration procedure and outcome")
    print(f"1. reserve on {pick['dst']} (the placement scheduler sees it at once)  2. freeze (interrupt, progress kept)")
    print(f"3. checkpoint {pick['ckpt']:.1f} ms  4. transfer {pick['size_kb']:.0f} KB (input + state) "
          f"{node}->{pick['dst']} {pick['transfer']:.2f} ms  5. restore {pick['restore']:.1f} ms, continue the remaining "
          f"{100*(1-pick['progress']):.0f} %")
    stages = ext.migrator.kept[pick["rid"]]
    for t in stages:
        for nd, ta, w, p, st in t.segments:
            print(f"   O{t.key[1] if req.kind != 'inventory' else 2} on {nd}: arrived {ta/1000:.3f} s, waited {w:.1f} ms, "
                  f"processed {p:.1f} ms -> {st}")
    none, basic = runs["none"][0].loc[pick["rid"]], runs["basic"][0].loc[pick["rid"]]
    print(f"request #{pick['rid']} end-to-end: proposed migration {req.e2e:.1f} ms (migration delay {req.mig_delay:.1f} ms,"
          f" path {req.mig_path})")
    print(f"   SAME request, no migration (static placement): {none.e2e:.1f} ms  |  basic migration: {basic.e2e:.1f} ms"
          f"  |  deadline {req.deadline:.0f} ms")

    # ---- part 5 ---------------------------------------------------------------------------
    header(f"PART 5 - Whole demo window ({UNTIL/1000:.0f} s, after {C.WARMUP_MS/1000:.0f} s warm-up)")
    base = runs["none"][0]
    base = base[base.t_gen >= C.WARMUP_MS].e2e.mean()
    for ap, (lg, ex) in runs.items():
        m = lg[lg.t_gen >= C.WARMUP_MS]
        print(f"{ap:9s} mean {m.e2e.mean():7.1f} ms  p95 {m.e2e.quantile(.95):7.1f} ms  misses {100*m.missed.mean():5.1f} %"
              f"  migrations {len(ex.migrator.events):4d}  vs none {100*(1 - m.e2e.mean()/base):+6.1f} %")

    # gantt of the picked request, with and without migration
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 2.6))
    cols = {"net": "#9c9c9c", "wait": "#ec4647", "proc": "#257de0", "mig": "#f2a600"}
    for y, (lbl, r, stg) in enumerate([("no migration", none, None), ("proposed migration", req, stages)]):
        t0 = r.t_gen
        pre = r.sense + r.upload + r.schedule + r.forward
        ax.barh(y, pre, left=0, color=cols["net"])
        x = pre
        if stg is None:
            for k, v in [("wait", r.wait1), ("proc", r.proc1), ("net", r.inter_fog), ("wait", r.wait2),
                         ("proc", r.proc2)]:
                if v > 0:
                    ax.barh(y, v, left=x, color=cols[k])
                    x += v
        else:
            for t in stg:
                for i, (nd, ta, w, p, st) in enumerate(t.segments):
                    xs = ta - t0
                    ax.barh(y, w, left=xs, color=cols["wait"])
                    ax.barh(y, p, left=xs + w, color=cols["proc"])
                    ax.text(xs + w + p / 2, y, nd, ha="center", va="center", color="white", fontsize=8, fontweight="bold")
                    if st == "preempted":
                        nxt = t.segments[i + 1][1] - t0
                        ax.barh(y, nxt - (xs + w + p), left=xs + w + p, color=cols["mig"])
                x = t.segments[-1][1] - t0 + t.segments[-1][2] + t.segments[-1][3]
                if t.next_node is not None and r.inter_fog:
                    ax.barh(y, r.inter_fog, left=x, color=cols["net"])
        ax.barh(y, r.ret + r.handover, left=r.e2e - r.ret - r.handover, color=cols["net"])
        ax.text(r.e2e + 3, y, f"{r.e2e:.0f} ms", va="center", fontsize=9)
    ax.axvline(req.deadline, color="#666666", ls="--", lw=0.9)
    ax.set_yticks([0, 1], ["no migration\n(static placement)", "proposed\nmigration"])
    ax.set_xlabel("time since the request was generated (ms)")
    for k, nm in [("net", "network/edge"), ("wait", "queue wait"), ("proc", "processing"), ("mig", "migration")]:
        ax.barh(0, 0, color=cols[k], label=nm)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
    ax.set_title(f"Request #{pick['rid']} ({pick['kind']}): {node} became overloaded during execution", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "m05_migration_gantt.png", dpi=160, bbox_inches="tight")
    print(f"\nfigure saved: {(FIG / 'm05_migration_gantt.png').relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
