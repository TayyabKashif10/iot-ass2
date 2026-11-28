"""
demo.py - shows the working procedure of the proposed scheduler, step by step.
Good for the "program execution" screenshots in the report.

Part 1: replays the hypothetical example of ass1 Table 3 through the same
        select() function the scheduler uses, and checks that A->B (146 ms)
        is chosen and is the only placement meeting the 160 ms deadline.
Part 2: simulates the first 40 s of the "degraded" condition (30 robots,
        burst traffic; node F2 is x3 slower from 20 s to 40 s) and
        prints, for some real requests, every candidate placement with its
        predicted latency components, the chosen placement p*, and then the
        latency that was actually measured when the request was executed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                          # noqa: E402
from policies import LatencyAware, NearestNode, select   # noqa: E402
from predictor import WaitPredictor         # noqa: E402
from simulator import run                   # noqa: E402
from workload import make_workload          # noqa: E402

LINE = "-" * 96


def part1_table3():
    print("=" * 96)
    print("PART 1 - Replay of ass1 Table 3 (hypothetical numbers, deadline 160 ms)")
    print("=" * 96)
    common = 10  # sensing, filtering, forwarding and scheduling (ass1 4.2)
    rows = [("A", "A", 12, 47, 0, 135, 12), ("A", "B", 12, 47, 16, 45, 16), ("B", "B", 32, 95, 0, 45, 16)]
    cands = []
    for a, b, up, o1, inter, o2, ret in rows:
        cands.append(dict(placement=(a, b), upload=up, o1=o1, inter_fog=inter, o2=o2, ret=ret,
                          total=common + up + o1 + inter + o2 + ret))
    print(f"{'placement':10s}{'upload':>8s}{'O1':>6s}{'inter-fog':>11s}{'O2':>6s}{'return':>8s}{'total':>8s}  meets 160 ms?")
    for c in cands:
        print(f"{c['placement'][0] + ' -> ' + c['placement'][1]:10s}{c['upload']:8d}{c['o1']:6d}"
              f"{c['inter_fog']:11d}{c['o2']:6d}{c['ret']:8d}{c['total']:8d}  {'yes' if c['total'] <= 160 else 'no'}")
    best, risk = select(cands, 160)
    gain = (216 - best["total"]) / 216 * 100
    print(f"\nscheduler picks p* = {best['placement'][0]} -> {best['placement'][1]} "
          f"({best['total']} ms), deadline risk = {risk}")
    print(f"improvement vs running both stages on A = (216 - {best['total']}) / 216 = {gain:.1f} %")
    assert best["placement"] == ("A", "B") and best["total"] == 146 and not risk
    print("check passed: matches ass1 (A -> B, 146 ms, 32.4 %)\n")


def part2_live(n_show=3):
    print("=" * 96)
    print("PART 2 - Live scheduling decisions (condition 'degraded', 30 robots, burst traffic, seed 1)")
    print("         node F2 (serving the busy aisle) is x3 slower between 20 s and 40 s")
    print("=" * 96)
    C.apply_condition("degraded")
    wl = make_workload(30, "burst", 1)
    pred = WaitPredictor()
    print(f"waiting-time predictor: {'XGBoost model loaded' if pred.available else 'NOT found -> fallback'}")
    pol = LatencyAware(pred)
    until = 40_000                              # simulate the first 40 s (F2 degraded from 20 s)
    out = run(wl, pol, keep_candidates=True, until=until)
    base = run(wl, NearestNode(), until=until)["log"].set_index("rid")
    log = out["log"].set_index("rid")

    # show the first route requests issued during the burst window, plus one inventory request
    picks = [(r, d) for r, d in out["decisions"] if r.kind == "route" and r.t_gen > 30_000
             and log.loc[r.rid].ap_submit == "AP2"][:n_show]
    picks += [(r, d) for r, d in out["decisions"] if r.kind == "inventory" and r.t_gen > 30_000
              and log.loc[r.rid].ap_submit == "AP2"][:1]
    for req, d in picks:
        rec = log.loc[req.rid]
        print(LINE)
        print(f"request #{req.rid}  robot {req.robot}  type={req.kind}  t={req.t_gen/1000:.2f} s  "
              f"AP={rec.ap_submit}  deadline={req.deadline_ms:.0f} ms")
        cands = sorted(d.candidates, key=lambda c: c["total"])
        print(f"{'placement':10s}{'elapsed':>8s}{'fwd':>6s}{'wait1':>7s}{'proc1':>7s}{'inter':>7s}"
              f"{'wait2':>7s}{'proc2':>7s}{'return':>7s}{'handov':>7s}{'TOTAL':>8s}")
        for c in cands[:6]:
            a, b = c["placement"]
            star = "  <- p*" if c["placement"] == d.placement else ""
            print(f"{a + '->' + b:10s}{c['elapsed']:8.1f}{c['forward']:6.1f}{c['wait1']:7.1f}{c['proc1']:7.1f}"
                  f"{c['inter_fog']:7.1f}{c['wait2']:7.1f}{c['proc2']:7.1f}{c['ret']:7.1f}{c['handover']:7.1f}"
                  f"{c['total']:8.1f}{star}")
        if len(cands) > 6:
            print(f"... {len(cands) - 6} more candidates (worst: {cands[-1]['placement'][0]}->"
                  f"{cands[-1]['placement'][1]} {cands[-1]['total']:.1f} ms)")
        print(f"decision: {d.placement[0]} -> {d.placement[1]}  predicted {d.predicted_ms:.1f} ms  "
              f"deadline risk={d.deadline_risk}  (decision computed in {d.wall_us:.0f} us)")
        print(f"executed: measured end-to-end = {rec.e2e:.1f} ms  "
              f"[sense {rec.sense:.1f} + upload {rec.upload:.1f} + sched {rec.schedule:.1f} + fwd {rec.forward:.1f}"
              f" + wait1 {rec.wait1:.1f} + O1 {rec.proc1:.1f} + inter {rec.inter_fog:.1f} + wait2 {rec.wait2:.1f}"
              f" + O2 {rec.proc2:.1f} + return {rec.ret:.1f} + handover {rec.handover:.1f}]")
        b = base.loc[req.rid]
        print(f"baseline (nearest node {b.A}) for the SAME request: {b.e2e:.1f} ms "
              f"(wait1 {b.wait1:.1f}, O1 {b.proc1:.1f}, wait2 {b.wait2:.1f}, O2 {b.proc2:.1f})")
    print(LINE)
    m, mb = log[log.t_gen >= C.WARMUP_MS], base[base.t_gen >= C.WARMUP_MS]
    print(f"over these {until/1000:.0f} s: proposed mean {m.e2e.mean():.1f} ms vs nearest-node "
          f"{mb.e2e.mean():.1f} ms  -> {100 * (1 - m.e2e.mean() / mb.e2e.mean()):.1f} % lower")


if __name__ == "__main__":
    part1_table3()
    part2_live()
