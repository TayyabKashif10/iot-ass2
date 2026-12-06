"""
analyze_migration.py - tables + figures for the migration module, from results/migration/

outputs: results/migration/summary.md, summary_by_approach.csv, reduction.csv, paired_requests.csv,
         docs/migration/figures/m*.png
(m05 gantt is made by demo_migration.py)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

import config as C                                   # noqa: E402
import mig_config as M                               # noqa: E402
from dynamic_load import make_load_events, factor_steps   # noqa: E402

ROOT = HERE.parent.parent
RES = ROOT / "results" / "migration"
FIG = ROOT / "docs" / "migration" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"none": "#f47230", "basic": "#f2a600", "proposed": "#257de0", "proposed_no_stability": "#ee7fac",
       "proposed_no_trend": "#00b894", "proposed_no_margin": "#6a4ce2"}
LABEL = {"none": "No migration (static placement)", "basic": "Basic migration (threshold + least loaded)",
         "proposed": "Proposed migration", "proposed_no_stability": "w/o stability penalty",
         "proposed_no_trend": "w/o trend detection (threshold detector)",
         "proposed_no_margin": "w/o benefit margin"}
SHORT = {"none": "No migration", "basic": "Basic", "proposed": "Proposed"}
MAIN = M.MAIN_APPROACHES
ABL = ["proposed", "proposed_no_stability", "proposed_no_trend", "proposed_no_margin", "basic"]
SCEN = list(M.SCENARIOS)
SLBL = {"random_bg": "Random background tasks", "sudden": "Sudden spikes", "gradual": "Gradual ramps",
        "mixed": "Mixed (all three)", "static": "No dynamic load (reference)"}
SLBL2 = {"random_bg": "Random\nbackground", "sudden": "Sudden\nspikes", "gradual": "Gradual\nramps",
         "mixed": "Mixed\n(all three)"}
SC = [(t, n) for n in C.FLEET_SIZES for t in C.TRAFFIC_MODES]
SC_LBL = [f"{t} {n}" for t, n in SC]
SC_COL = ["#b6d5f8", "#6aabf1", "#257de0", "#0f4a96"]
SAT_MS = 500.0
DT0 = M.DT_MONITOR_MS
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white"})
KEY = ["scenario", "traffic", "fleet"]


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  figure", name)


def raw(kind, scen, traffic, n, seed, ap, dt=DT0, cols=None):
    tag = "" if dt == DT0 else f"_dt{int(dt)}"
    f = RES / kind / f"{scen}_{traffic}_{n}_s{seed}_{ap}{tag}.csv.gz"
    return pd.read_csv(f, usecols=cols) if f.exists() else None


def main():
    allruns = pd.read_csv(RES / "runs.csv")
    runs = allruns[allruns.dt == DT0]
    aps = [a for a in LABEL if a in runs.approach.unique()]
    metrics = ["mean_e2e", "p95_e2e", "p99_e2e", "miss_rate", "mig_per_1000", "frac_migrated", "c_mig_delay",
               "mig_delay_migrated", "e2e_migrated", "frac_running", "pingpong", "state_kb", "n_events",
               "decisions", "monitor_samples", "wall_s", "c_wait1", "c_wait2", "c_proc1", "c_proc2"]
    agg = runs.groupby(KEY + ["approach"])[metrics].agg(["mean", "std"])
    agg.to_csv(RES / "summary_by_approach.csv")
    A = lambda s, t, n, p, m="mean_e2e": agg.loc[(s, t, n, p), (m, "mean")]   # noqa: E731

    # paired per-seed reductions (same method as run_experiments / analyze.py, eq 4)
    idx = runs.set_index(KEY + ["seed", "approach"]).mean_e2e.unstack("approach")
    red = {}
    for base in ["none", "basic"]:
        for p in aps:
            r = 100 * (idx[base] - idx[p]) / idx[base]
            g = r.groupby(level=[0, 1, 2])
            red[(base, p)] = (g.mean(), g.std())
    rows = []
    for s in SCEN + ["static"]:
        for t, n in SC:
            row = dict(scenario=s, traffic=t, fleet=n)
            for (base, p), (mu, sd) in red.items():
                if (s, t, n) in mu.index and not np.isnan(mu.get((s, t, n), np.nan)):
                    row[f"{p}_vs_{base}"], row[f"{p}_vs_{base}_std"] = mu[(s, t, n)], sd[(s, t, n)]
            rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "reduction.csv", index=False)
    rn, rn_sd = red[("none", "proposed")]
    rb, rb_sd = red[("basic", "proposed")]
    rbn, _ = red[("none", "basic")]
    dyn = [(s, t, n) for s in SCEN for t, n in SC]
    ov_n = np.mean([rn[c] for c in dyn])
    ov_b = np.mean([rb[c] for c in dyn])
    ov_bn = np.mean([rbn[c] for c in dyn])
    p95_n = np.mean([100 * (1 - A(*c, "proposed", "p95_e2e") / A(*c, "none", "p95_e2e")) for c in dyn])
    p95_b = np.mean([100 * (1 - A(*c, "proposed", "p95_e2e") / A(*c, "basic", "p95_e2e")) for c in dyn])
    sat = [c for c in dyn if A(*c, "none") > SAT_MS]
    unsat = [c for c in dyn if c not in sat]

    # paired per-request comparison for migrated requests (all seeds)
    prs = []
    for s in SCEN:
        for t, n in SC:
            for sd_ in C.EVAL_SEEDS:
                a = raw("raw", s, t, n, sd_, "none", cols=["rid", "t_gen", "e2e", "missed"])
                b = raw("raw", s, t, n, sd_, "proposed", cols=["rid", "t_gen", "e2e", "missed", "n_mig", "mig_delay"])
                if a is None or b is None:
                    continue
                m = b.merge(a, on=["rid", "t_gen"], suffixes=("", "_none"))
                m = m[(m.t_gen >= C.WARMUP_MS) & (m.n_mig > 0)]
                m["scenario"], m["traffic"], m["fleet"], m["seed"] = s, t, n, sd_
                prs.append(m)
    pr = pd.concat(prs) if prs else pd.DataFrame()
    if len(pr):
        pr.to_csv(RES / "paired_requests.csv.gz", index=False)

    # ---------------------------------------------------------------- markdown
    L = ["# Migration results summary (auto-generated by src/migration/analyze_migration.py)", "",
         f"Base system: operating condition `{M.BASE_CONDITION}`, initial placement by the latency-aware scheduler (LatencyAware). "
         f"{len(SCEN)} dynamic-load scenarios × {len(C.TRAFFIC_MODES)} traffic modes × fleets {C.FLEET_SIZES} = "
         f"{len(dyn)} cases, {len(C.EVAL_SEEDS)} seeds each, {C.SIM_DURATION_MS/1000:.0f} s simulated per run, "
         f"monitoring period Δt = {DT0:.0f} ms. Latency includes the migration delay.", "",
         "## Headline", "",
         f"- Mean end-to-end latency reduction of the proposed migration, averaged over the {len(dyn)} cases: "
         f"**{ov_n:.1f} % vs no migration** (range {min(rn[c] for c in dyn):.1f}–{max(rn[c] for c in dyn):.1f} %), "
         f"**{ov_b:.1f} % vs basic migration** (range {min(rb[c] for c in dyn):.1f}–{max(rb[c] for c in dyn):.1f} %).",
         f"- Basic migration vs no migration: {ov_bn:.1f} % on average.",
         f"- Average p95 reduction: {p95_n:.1f} % vs no migration, {p95_b:.1f} % vs basic.",
         f"- Excluding the {len(sat)} case(s) where no-migration saturates (mean > {SAT_MS:.0f} ms, marked †): "
         f"{np.mean([rn[c] for c in unsat]):.1f} % vs no migration, {np.mean([rb[c] for c in unsat]):.1f} % vs basic.",
         "", "## Per case: mean end-to-end latency (ms) and reduction (mean ± std over 5 paired seeds)", "",
         "| Scenario | Traffic, fleet | No migration | Basic | **Proposed** | vs no migration | vs basic | "
         "Misses none → basic → proposed | Migrations / 1000 req (basic, proposed) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in SCEN:
        for t, n in SC:
            d = " †" if A(s, t, n, "none") > SAT_MS else ""
            L.append(f"| {SLBL[s]} | {t}, {n} | {A(s, t, n, 'none'):.1f}{d} | {A(s, t, n, 'basic'):.1f} | "
                     f"**{A(s, t, n, 'proposed'):.1f}** | {rn[(s, t, n)]:.1f} % ± {rn_sd[(s, t, n)]:.1f} | "
                     f"{rb[(s, t, n)]:.1f} % ± {rb_sd[(s, t, n)]:.1f} | "
                     f"{100*A(s, t, n, 'none', 'miss_rate'):.1f} → {100*A(s, t, n, 'basic', 'miss_rate'):.1f} → "
                     f"{100*A(s, t, n, 'proposed', 'miss_rate'):.1f} % | "
                     f"{A(s, t, n, 'basic', 'mig_per_1000'):.0f}, {A(s, t, n, 'proposed', 'mig_per_1000'):.0f} |")
    L += ["", "## Average per scenario", "",
          "| Scenario | Proposed vs no migration | Proposed vs basic | Basic vs no migration | "
          "p95 none → proposed (avg ms) | Misses none → proposed (avg) |", "|---|---|---|---|---|---|"]
    for s in SCEN:
        f = lambda p, m: np.mean([A(s, t, n, p, m) for t, n in SC])   # noqa: E731
        L.append(f"| {SLBL[s]} | {np.mean([rn[(s, t, n)] for t, n in SC]):.1f} % | "
                 f"{np.mean([rb[(s, t, n)] for t, n in SC]):.1f} % | {np.mean([rbn[(s, t, n)] for t, n in SC]):.1f} % | "
                 f"{f('none', 'p95_e2e'):.0f} → {f('proposed', 'p95_e2e'):.0f} | "
                 f"{100*f('none', 'miss_rate'):.1f} % → {100*f('proposed', 'miss_rate'):.1f} % |")
    L.append(f"| **All {len(dyn)} cases** | **{ov_n:.1f} %** | **{ov_b:.1f} %** | **{ov_bn:.1f} %** | | |")

    # static reference + headroom
    if "static" in runs.scenario.unique():
        L += ["", "## Reference: no dynamic load (`static`), and the latency the dynamic load adds", "",
              "| Traffic, fleet | static: none | static: basic | static: proposed | " +
              " | ".join(f"{SLBL[s]}: added by load (none)" for s in SCEN) + " |",
              "|---|---|---|---|" + "---|" * len(SCEN)]
        for t, n in SC:
            st = A("static", t, n, "none")
            L.append(f"| {t}, {n} | {st:.1f} | {A('static', t, n, 'basic'):.1f} | {A('static', t, n, 'proposed'):.1f} | " +
                     " | ".join(f"+{A(s, t, n, 'none') - st:.1f} ms (proposed recovers "
                                f"{100 * (A(s, t, n, 'none') - A(s, t, n, 'proposed')) / max(A(s, t, n, 'none') - st, 1e-9):.0f} %)"
                                for s in SCEN) + " |")
    # impact on the existing static-placement system
    reff = ROOT / "results" / "runs.csv"
    if reff.exists() and "static" in runs.scenario.unique():
        ref = pd.read_csv(reff)
        ref = ref[(ref.condition == M.BASE_CONDITION) & (ref.policy == M.INITIAL_POLICY)].groupby(["traffic", "fleet"]).mean_e2e.mean()
        L += ["", f"## Relation to the static-placement results (condition `{M.BASE_CONDITION}`, latency-aware scheduler)", "",
              "| Traffic, fleet | static placement (non-preemptive engine) | preemptive engine, no dynamic load, no migration | "
              "preemptive engine, no dynamic load, proposed migration | mixed load, no migration | mixed load, proposed migration |",
              "|---|---|---|---|---|---|"]
        for t, n in SC:
            L.append(f"| {t}, {n} | {ref[(t, n)]:.1f} | {A('static', t, n, 'none'):.1f} | {A('static', t, n, 'proposed'):.1f} | "
                     f"{A('mixed', t, n, 'none'):.1f} | {A('mixed', t, n, 'proposed'):.1f} |")

    # migration statistics
    L += ["", "## Migration statistics (average over the 4 cases per scenario)", "",
          "| Scenario | Approach | Migrations / 1000 req | Requests migrated | Mean migration delay of a migrated request (ms) | "
          "Running (vs waiting) when moved | Transferred KB per migration | Ping-pong | Stay/move evaluations per run |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in SCEN:
        for p in ["basic", "proposed"]:
            f = lambda m: np.mean([A(s, t, n, p, m) for t, n in SC])   # noqa: E731
            L.append(f"| {SLBL[s]} | {SHORT[p]} | {f('mig_per_1000'):.1f} | {100*f('frac_migrated'):.2f} % | "
                     f"{f('mig_delay_migrated'):.2f} | {100*f('frac_running'):.0f} % | {f('state_kb'):.0f} | "
                     f"{f('pingpong'):.1f} | {f('decisions'):.0f} |")
    if len(pr):
        L += ["", "## Migrated requests vs the same requests without migration (paired by request id, all seeds)", "",
              "| Scenario | Migrated requests | Mean e2e without migration | Mean e2e with proposed migration | "
              "Helped | Misses without → with |", "|---|---|---|---|---|---|"]
        for s in SCEN:
            q = pr[pr.scenario == s]
            L.append(f"| {SLBL[s]} | {len(q):,} | {q.e2e_none.mean():.1f} ms | {q.e2e.mean():.1f} ms | "
                     f"{100*(q.e2e < q.e2e_none).mean():.0f} % | {100*q.missed_none.mean():.1f} % → {100*q.missed.mean():.1f} % |")
        L.append(f"| **All** | {len(pr):,} | {pr.e2e_none.mean():.1f} ms | {pr.e2e.mean():.1f} ms | "
                 f"{100*(pr.e2e < pr.e2e_none).mean():.0f} % | {100*pr.missed_none.mean():.1f} % → {100*pr.missed.mean():.1f} % |")
        L.append("\n(The other, non-migrated requests also change between the two runs, because their queues are"
                 " shorter once tasks are moved away; the paired comparison above only shows the moved ones.)")

    # ablation
    L += ["", "## Ablation: mean-latency reduction vs no migration, average per scenario (%)", "",
          "| Variant | " + " | ".join(SLBL[s] for s in SCEN) + " | All | Migrations / 1000 req (avg) |",
          "|---|" + "---|" * (len(SCEN) + 2)]
    for p in [a for a in ABL if a in aps]:
        mu = red[("none", p)][0]
        L.append(f"| {LABEL[p] if p != 'proposed' else 'Full proposed'} | " +
                 " | ".join(f"{np.mean([mu[(s, t, n)] for t, n in SC]):.1f}" for s in SCEN) +
                 f" | {np.mean([mu[c] for c in dyn]):.1f} | {np.mean([A(*c, p, 'mig_per_1000') for c in dyn]):.1f} |")

    # dt sweep
    sw = allruns[(allruns.approach == "proposed") & (allruns.scenario == "mixed")]
    dts = sorted(sw.dt.unique())
    if len(dts) > 1:
        nm = runs[(runs.approach == "none") & (runs.scenario == "mixed")].set_index(["traffic", "fleet", "seed"]).mean_e2e
        L += ["", "## Sensitivity to the monitoring period Δt (proposed, mixed scenario, average over the 4 cases)", "",
              "| Δt (ms) | Mean e2e (ms) | Reduction vs no migration | Migrations / 1000 req | Monitor samples per run | "
              "Wall-clock per run (s) |", "|---|---|---|---|---|---|"]
        for dt in dts:
            q = sw[sw.dt == dt].set_index(["traffic", "fleet", "seed"])
            r = (100 * (nm.reindex(q.index) - q.mean_e2e) / nm.reindex(q.index)).mean()
            L.append(f"| {dt:.0f} | {q.mean_e2e.mean():.1f} | {r:.1f} % | {q.mig_per_1000.mean():.1f} | "
                     f"{q.monitor_samples.mean():,.0f} | {q.wall_s.mean():.1f} |")

    # cost
    L += ["", "## Cost of the module (simulation wall-clock per 300 s run, average over all dynamic cases)", ""]
    for p in MAIN:
        q = runs[(runs.approach == p) & (runs.scenario != "static")]
        L.append(f"- {LABEL[p]}: {q.wall_s.mean():.1f} s per run, {q.decisions.mean():,.0f} stay/move evaluations")
    (RES / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ---------------------------------------------------------------- figures
    x = np.arange(len(SCEN))
    # m01 reductions
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (base, ttl) in zip(axes, [("none", "vs no migration (static placement)"), ("basic", "vs basic migration")]):
        mu, sd = red[(base, "proposed")]
        for i, ((t, n), col) in enumerate(zip(SC, SC_COL)):
            ax.bar(x + (i - 1.5) * 0.2, [mu[(s, t, n)] for s in SCEN], 0.19, color=col, label=f"{t}, {n} robots",
                   yerr=[sd[(s, t, n)] for s in SCEN], error_kw=dict(ecolor=INK2, lw=0.7, capsize=1.5))
        avg = np.mean([mu[c] for c in dyn])
        ax.axhline(avg, color=INK, lw=1, ls="--")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [SLBL2[s] for s in SCEN], fontsize=8.5); ax.grid(axis="x", visible=False)
        ax.set_title(f"{ttl}\naverage {avg:.1f} % (dashed line)", fontsize=10.5)
    axes[0].set_ylabel("Mean-latency reduction (%)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=4)
    fig.suptitle("Latency reduction of the proposed migration (latency includes migration delay)",
                 fontweight="bold", y=1.08)
    save(fig, "m01_latency_reduction.png")

    # m02 / m03 absolute values
    for fname, m, scale, ylab, ttl in [("m02_mean_latency.png", "mean_e2e", 1, "Mean latency (ms)", "Mean end-to-end latency"),
                                       ("m03_p95_latency.png", "p95_e2e", 1, "p95 latency (ms)", "95th-percentile latency"),
                                       ("m04_deadline_misses.png", "miss_rate", 100, "Deadline misses (%)", "Deadline-miss rate")]:
        fig, axes = plt.subplots(1, len(SCEN), figsize=(13, 3.6), sharey=(m != "mean_e2e"))
        xs = np.arange(len(SC))
        for ax, s in zip(axes, SCEN):
            for i, p in enumerate(MAIN):
                mu = [scale * A(s, t, n, p, m) for t, n in SC]
                sd = [scale * agg.loc[(s, t, n, p), (m, "std")] for t, n in SC]
                ax.bar(xs + (i - 1) * 0.26, mu, 0.25, color=COL[p], label=LABEL[p], yerr=sd,
                       error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.2))
            if "static" in runs.scenario.unique() and m != "miss_rate":
                ax.scatter(xs, [scale * A("static", t, n, "none", m) for t, n in SC], marker="_", s=300, color=INK,
                           zorder=5, label="no dynamic load (reference)")
            if m == "mean_e2e" and max(A(s, t, n, "none") for t, n in SC) > SAT_MS:
                ax.set_yscale("log")
            ax.set_xticks(xs, [z.replace(" ", "\n") for z in SC_LBL], fontsize=8); ax.grid(axis="x", visible=False)
            ax.set_title(SLBL[s], fontsize=10)
        axes[0].set_ylabel(ylab)
        axes[0].legend(fontsize=7.5, loc="upper left")
        fig.suptitle(f"{ttl} by migration approach (error bars: std over 5 seeds)", fontweight="bold", y=1.03)
        save(fig, fname)

    # m06 timeline: true load, monitor efficiency + flags, latency, migrations (mixed, normal 50, seed 1)
    tr = raw("trace", "mixed", "normal", 50, 1, "proposed")
    if tr is not None:
        w0, w1 = 70_000, 110_000
        bg, mult = make_load_events(1, "mixed", C.SIM_DURATION_MS + 60_000)
        fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.1, 1.1, 1.3]))
        ncol = {"F1": "#257de0", "F2": "#00b894", "F3": "#f2a600", "F4": "#6a4ce2"}
        for nd in C.NODE_IDS:
            ts, fs = factor_steps(nd, bg, mult)
            ts2 = [t for t in ts if t < w1] + [w1]
            fs2 = [f for t, f in zip(ts, fs) if t < w1] + [fs[len([t for t in ts if t < w1]) - 1]]
            axes[0].step(np.array(ts2) / 1000, fs2, where="post", color=ncol[nd], lw=1.3, label=nd)
            q = tr[(tr.node == nd) & (tr.t >= w0) & (tr.t <= w1)]
            axes[1].plot(q.t / 1000, q.eff, color=ncol[nd], lw=0.7, alpha=0.8)
            fl = q[q.node_flag]
            axes[1].scatter(fl.t / 1000, np.full(len(fl), 1.08 + 0.05 * C.NODE_IDS.index(nd)), s=2, color=ncol[nd])
        axes[0].set_ylabel("True load factor\n(hidden)"); axes[0].legend(ncol=4, fontsize=8, loc="upper right")
        axes[1].axhline(M.EFF_THRESHOLD, color=INK2, ls="--", lw=0.8)
        axes[1].set_ylabel("Monitored efficiency\n(EWMA; dots = overloaded)"); axes[1].set_ylim(0, 1.3)
        for p in MAIN:
            d = raw("raw", "mixed", "normal", 50, 1, p, cols=["t_gen", "e2e"])
            if d is None:
                continue
            d = d[(d.t_gen >= w0) & (d.t_gen <= w1)]
            sgr = d.groupby((d.t_gen // 1000)).e2e.mean()
            axes[2].plot(sgr.index, sgr.values, lw=1.5, color=COL[p], label=LABEL[p])
        ev = raw("events", "mixed", "normal", 50, 1, "proposed")
        if ev is not None:
            ev = ev[(ev.t >= w0) & (ev.t <= w1)]
            axes[2].scatter(ev.t / 1000, np.full(len(ev), 25), marker="|", s=40, color=COL["proposed"], alpha=0.5,
                            label="a proposed migration")
        axes[2].set_ylabel("Mean latency per 1 s (ms)"); axes[2].set_xlabel("Simulation time (s)")
        axes[2].set_xlim(w0 / 1000, w1 / 1000)
        axes[2].legend(fontsize=7.5, loc="upper left", ncol=2)
        fig.suptitle("Dynamic load, monitoring and migration over time (mixed scenario, normal traffic, 50 robots, seed 1)",
                     fontweight="bold", y=1.0)
        save(fig, "m06_timeline.png")

    # m07 overhead: migrations per 1000 + migration-delay breakdown
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for i, p in enumerate(["basic", "proposed"]):
        axes[0].bar(x + (i - 0.5) * 0.38, [np.mean([A(s, t, n, p, "mig_per_1000") for t, n in SC]) for s in SCEN],
                    0.36, color=COL[p], label=LABEL[p])
    axes[0].set_xticks(x, [SLBL2[s] for s in SCEN], fontsize=8.5); axes[0].grid(axis="x", visible=False)
    axes[0].set_ylabel("Migrations per 1000 requests"); axes[0].legend(fontsize=8)
    axes[0].set_title("How often tasks are moved")
    parts = {"ckpt": "checkpoint", "transfer": "transfer (input + state)", "restore": "restore / re-admit"}
    pc = {"ckpt": "#9c9c9c", "transfer": "#257de0", "restore": "#00b894"}
    for i, p in enumerate(["basic", "proposed"]):
        bottom = np.zeros(len(SCEN))
        for k, nm in parts.items():
            v = []
            for s in SCEN:
                es = [raw("events", s, t, n, sd_, p, cols=[k]) for t, n in SC for sd_ in C.EVAL_SEEDS]
                es = [e for e in es if e is not None and len(e)]
                v.append(pd.concat(es)[k].mean() if es else 0.0)
            axes[1].bar(x + (i - 0.5) * 0.38, v, 0.36, bottom=bottom, color=pc[k], label=nm if i == 0 else None,
                        hatch="" if p == "proposed" else "//", edgecolor="white")
            bottom += np.array(v)
    axes[1].set_xticks(x, [SLBL2[s] for s in SCEN], fontsize=8.5); axes[1].grid(axis="x", visible=False)
    axes[1].set_ylabel("Delay per migration (ms)"); axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    axes[1].set_title("Cost of one migration (hatched = basic, plain = proposed)")
    save(fig, "m07_migration_overhead.png")

    # m08 paired scatter
    if len(pr):
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        q = pr.sample(min(6000, len(pr)), random_state=0)
        ax.scatter(q.e2e_none, q.e2e, s=4, alpha=0.3, color=COL["proposed"], linewidths=0)
        lim = [10, max(q.e2e_none.max(), q.e2e.max()) * 1.1]
        ax.plot(lim, lim, color=INK2, ls="--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Same request without migration (ms, log)")
        ax.set_ylabel("Migrated request, proposed (ms, log)")
        ax.set_title(f"Migrated requests: {100*(pr.e2e < pr.e2e_none).mean():.0f} % below the diagonal\n"
                     f"(mean {pr.e2e_none.mean():.0f} → {pr.e2e.mean():.0f} ms)", fontsize=10)
        save(fig, "m08_paired_requests.png")

    # m09 cdf, burst 50 seed 1
    fig, axes = plt.subplots(1, len(SCEN), figsize=(13, 3.4), sharey=True)
    for ax, s in zip(axes, SCEN):
        for p in MAIN:
            d = raw("raw", s, "burst", 50, 1, p, cols=["t_gen", "e2e"])
            if d is None:
                continue
            e = np.sort(d[d.t_gen >= C.WARMUP_MS].e2e.values)
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), lw=1.6, color=COL[p], label=LABEL[p])
        ax.axvline(150, color=INK2, lw=0.9, ls="--")
        ax.set_xscale("log"); ax.set_title(SLBL[s], fontsize=10); ax.set_xlabel("End-to-end latency (ms, log)")
    axes[0].set_ylabel("Fraction of requests ≤ x"); axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Latency distribution (CDF), burst traffic, 50 robots, seed 1", fontweight="bold", y=1.03)
    save(fig, "m09_latency_cdf.png")

    # m10 dt sensitivity
    if len(dts) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        nm = runs[(runs.approach == "none") & (runs.scenario == "mixed")].set_index(["traffic", "fleet", "seed"]).mean_e2e
        for (t, n), col in zip(SC, SC_COL):
            ys = []
            for dt in dts:
                q = sw[(sw.dt == dt) & (sw.traffic == t) & (sw.fleet == n)].set_index(["traffic", "fleet", "seed"])
                ys.append((100 * (nm.reindex(q.index) - q.mean_e2e) / nm.reindex(q.index)).mean())
            ax.plot(dts, ys, marker="o", color=col, lw=1.8, label=f"{t}, {n} robots")
        ax.set_xscale("log"); ax.set_xticks(dts, [f"{d:.0f}" for d in dts])
        ax.set_xlabel("Monitoring period Δt (ms, log)"); ax.set_ylabel("Reduction vs no migration (%)")
        ax.set_title("Sensitivity to the monitoring period (mixed scenario)")
        ax.legend(fontsize=8)
        save(fig, "m10_dt_sensitivity.png")

    # m11 ablation
    abl = [a for a in ABL if a in aps]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(abl)
    for i, p in enumerate(abl):
        mu = red[("none", p)][0]
        ax.bar(x + (i - (len(abl) - 1) / 2) * w, [np.mean([mu[(s, t, n)] for t, n in SC]) for s in SCEN], w * 0.92,
               color=COL[p], label="Full proposed" if p == "proposed" else LABEL[p])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [SLBL[s] for s in SCEN]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean-latency reduction vs no migration (%)")
    ax.set_title("Ablation: contribution of each component (average over the 4 cases per scenario)")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    save(fig, "m11_ablation.png")

    # m12 impact on the existing system: non-preemptive engine -> preemptive engine -> + dynamic load -> + migration
    if reff.exists() and "static" in runs.scenario.unique():
        fig, ax = plt.subplots(figsize=(10, 3.6))
        bars = [("static placement\n(non-preemptive engine)", [ref[(t, n)] for t, n in SC], "#9c9c9c"),
                ("preemptive engine,\nno dyn. load", [A("static", t, n, "none") for t, n in SC], "#c9c9c9"),
                ("preemptive engine, no dyn. load\n+ proposed migration", [A("static", t, n, "proposed") for t, n in SC], "#6aabf1"),
                ("mixed load,\nno migration", [A("mixed", t, n, "none") for t, n in SC], COL["none"]),
                ("mixed load,\nproposed migration", [A("mixed", t, n, "proposed") for t, n in SC], COL["proposed"])]
        xs = np.arange(len(SC))
        for i, (nm_, v, col) in enumerate(bars):
            ax.bar(xs + (i - 2) * 0.16, v, 0.15, color=col, label=nm_)
        ax.set_yscale("log")
        ax.set_xticks(xs, SC_LBL); ax.grid(axis="x", visible=False); ax.set_ylabel("Mean latency (ms, log)")
        ax.set_title(f"Impact on the existing system (condition '{M.BASE_CONDITION}', latency-aware scheduler)")
        ax.legend(fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        save(fig, "m12_impact_on_base_system.png")


if __name__ == "__main__":
    main()
