"""
analyze.py - turn results/runs.csv (+ raw logs) into tables and figures.

Outputs
    results/summary.md                 markdown tables (source of every number in docs/)
    results/summary_by_policy.csv      mean/std over seeds of every metric
    results/reduction_vs_baselines.csv Eq. 4 reductions per case
    docs/figures/*.png                 all report figures
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.ticker                 # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- style (dataviz reference palette, fixed colour per policy) -------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"proposed": "#257de0", "nearest": "#f47230", "least_loaded": "#00b894", "round_robin": "#f2a600",
       "proposed_no_ml": "#00b894", "proposed_no_split": "#ee7fac", "proposed_no_mobility": "#f2a600",
       "proposed_round1": "#6a4ce2"}
LABEL = {"nearest": "Nearest node (baseline)", "least_loaded": "Least loaded", "round_robin": "Round robin",
         "proposed": "Proposed (latency-aware)", "proposed_no_ml": "w/o ML (rule-based wait)",
         "proposed_no_split": "w/o split placement", "proposed_no_mobility": "w/o mobility awareness",
         "proposed_round1": "ML before feedback retraining"}
MAIN = ["nearest", "least_loaded", "round_robin", "proposed"]
CONDS = list(C.CONDITIONS)
CLBL = {"heavy_mix": "Heavy task mix", "degraded": "Degraded node", "failure": "Node failure",
        "complex": "Complex (all combined)"}
CLBL2 ={"heavy_mix": "Heavy\ntask mix", "degraded": "Degraded\nnode", "failure": "Node\nfailure",
         "complex": "Complex\n(all combined)"}
SC = [(t, n) for n in C.FLEET_SIZES for t in C.TRAFFIC_MODES]          # (normal,30) (burst,30) ...
SC_LBL = [f"{t} {n}" for t, n in SC]
SC_COL = ["#b6d5f8", "#6aabf1", "#257de0", "#0f4a96"]                   # ordinal blue ramp
SAT_MS = 500.0      # nearest-node mean above this = its queue is unstable ("saturated")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white"})
KEY = ["condition", "traffic", "fleet"]


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  figure", name)


def raw(cond, traffic, n, seed, policy, cols=None):
    f = RES / "raw" / f"{cond}_{traffic}_{n}_s{seed}_{policy}.csv.gz"
    return pd.read_csv(f, usecols=cols) if f.exists() else None


def main():
    runs = pd.read_csv(RES / "runs.csv")
    pols = [p for p in LABEL if p in runs.policy.unique()]
    metrics = ["mean_e2e", "p95_e2e", "p99_e2e", "mean_completion", "miss_rate", "split_frac",
               "c_wait1", "c_wait2", "c_proc1", "c_proc2", "sched_wall_us", "pred_abs_err", "handover_frac",
               "risk_frac"]
    agg = runs.groupby(KEY + ["policy"])[metrics].agg(["mean", "std"])
    agg.to_csv(RES / "summary_by_policy.csv")
    A = lambda c, t, n, p, m="mean_e2e": agg.loc[(c, t, n, p), (m, "mean")]   # noqa: E731

    # ---- Eq. 4 reductions, paired per seed -----------------------------------
    idx = runs.set_index(KEY + ["seed", "policy"]).mean_e2e.unstack("policy")
    red = {}
    for base in ["nearest", "least_loaded", "round_robin", "proposed_no_ml"]:
        for p in pols:
            r = 100 * (idx[base] - idx[p]) / idx[base]
            g = r.groupby(level=[0, 1, 2])
            red[(base, p)] = (g.mean(), g.std())
    rows = []
    for c in CONDS:
        for t, n in SC:
            row = dict(condition=c, traffic=t, fleet=n)
            for (base, p), (mu, sd) in red.items():
                row[f"{p}_vs_{base}"], row[f"{p}_vs_{base}_std"] = mu[(c, t, n)], sd[(c, t, n)]
            rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "reduction_vs_baselines.csv", index=False)
    rn, rn_sd = red[("nearest", "proposed")]
    rl, rl_sd = red[("least_loaded", "proposed")]
    rr, _ = red[("round_robin", "proposed")]
    overall = dict(nearest=rn.mean(), least_loaded=rl.mean(), round_robin=rr.mean())
    p95_red = np.mean([100 * (1 - A(c, t, n, "proposed", "p95_e2e") / A(c, t, n, "nearest", "p95_e2e"))
                       for c in CONDS for t, n in SC])

    # ======================= MARKDOWN SUMMARY ================================
    L = ["# Results summary (auto-generated by src/analyze.py)", "",
         f"4 operating conditions × {len(C.TRAFFIC_MODES)} traffic modes × fleets {C.FLEET_SIZES} = 16 cases, "
         f"{len(C.EVAL_SEEDS)} seeds each, {C.SIM_DURATION_MS/1000:.0f} s simulated per run.", "",
         "## Headline", "",
         f"- Mean end-to-end latency reduction of the proposed scheduler, averaged over the 16 cases: "
         f"**{overall['nearest']:.1f} % vs nearest node** (range {rn.min():.1f}–{rn.max():.1f} %), "
         f"**{overall['least_loaded']:.1f} % vs least loaded**, **{overall['round_robin']:.1f} % vs round robin**.",
         f"- Average p95-latency reduction vs nearest node: **{p95_red:.1f} %**.", "",
         f"† = nearest-node baseline saturated (mean > {SAT_MS:.0f} ms: its queue grows for the whole run). "
         "Its reduction then mostly says that the baseline collapses.", "",
         "## Per case: mean end-to-end latency (ms) and reduction (mean ± std over 5 paired seeds)", "",
         "| Condition | Traffic, fleet | Nearest | Least loaded | Round robin | **Proposed** | vs nearest | "
         "vs least loaded | Misses nearest → proposed |", "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        for t, n in SC:
            sat = " †" if A(c, t, n, "nearest") > SAT_MS else ""
            L.append(f"| {CLBL[c]} | {t}, {n} | {A(c, t, n, 'nearest'):.1f}{sat} | {A(c, t, n, 'least_loaded'):.1f} | "
                     f"{A(c, t, n, 'round_robin'):.1f} | **{A(c, t, n, 'proposed'):.1f}** | "
                     f"{rn[(c, t, n)]:.1f} % ± {rn_sd[(c, t, n)]:.1f} | {rl[(c, t, n)]:.1f} % ± {rl_sd[(c, t, n)]:.1f} | "
                     f"{100*A(c, t, n, 'nearest', 'miss_rate'):.1f} % → {100*A(c, t, n, 'proposed', 'miss_rate'):.1f} % |")
    L += ["", "## Average per condition", "",
          "| Condition | vs nearest | vs least loaded | vs round robin | Misses nearest → proposed (avg) |",
          "|---|---|---|---|---|"]
    for c in CONDS:
        mb = np.mean([A(c, t, n, "nearest", "miss_rate") for t, n in SC])
        mp = np.mean([A(c, t, n, "proposed", "miss_rate") for t, n in SC])
        L.append(f"| {CLBL[c]} | {rn[c].mean():.1f} % | {rl[c].mean():.1f} % | {rr[c].mean():.1f} % | "
                 f"{100*mb:.1f} % → {100*mp:.1f} % |")
    L.append(f"| **All 16 cases** | **{overall['nearest']:.1f} %** | **{overall['least_loaded']:.1f} %** | "
             f"**{overall['round_robin']:.1f} %** | |")
    for m, nm, sc in [("p95_e2e", "p95 end-to-end latency (ms)", 1), ("miss_rate", "deadline-miss rate (%)", 100)]:
        L += ["", f"## {nm[0].upper() + nm[1:]} per policy", "",
              "| Policy | " + " | ".join(f"{CLBL[c].split(' (')[0]} {t[0].upper()}{n}" for c in CONDS for t, n in SC) + " |",
              "|---|" + "---|" * (len(CONDS) * len(SC))]
        for p in MAIN:
            L.append(f"| {LABEL[p]} | " + " | ".join(f"{sc*A(c, t, n, p, m):.1f}" for c in CONDS for t, n in SC) + " |")
    L += ["", "## Ablation: mean-latency reduction vs nearest node, average per condition (%)", "",
          "| Variant | " + " | ".join(CLBL[c] for c in CONDS) + " | All | Misses (avg) |", "|---|" + "---|" * (len(CONDS) + 2)]
    abl = [p for p in ["proposed", "proposed_no_ml", "proposed_no_split", "proposed_no_mobility", "proposed_round1"] if p in pols]
    for p in abl:
        mu = red[("nearest", p)][0]
        miss = np.mean([A(c, t, n, p, "miss_rate") for c in CONDS for t, n in SC])
        L.append(f"| {LABEL[p] if p != 'proposed' else 'Full proposed'} | " +
                 " | ".join(f"{mu[c].mean():.1f}" for c in CONDS) + f" | {mu.mean():.1f} | {100*miss:.2f} % |")
    L += ["", "## Gain of the ML predictor over the rule-based wait estimate (mean latency, %)", "",
          "| Condition | " + " | ".join(SC_LBL) + " |", "|---|" + "---|" * len(SC)]
    rml = red[("proposed_no_ml", "proposed")][0]
    for c in CONDS:
        L.append(f"| {CLBL[c]} | " + " | ".join(f"{rml[(c, t, n)]:+.2f}" for t, n in SC) + " |")
    L += ["", "## Where the time goes (mean ms per request, 50 robots, burst)", "",
          "| Condition | Policy | wait O1 | proc O1 | wait O2 | proc O2 | split fraction |", "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        for p in MAIN:
            g = lambda m: A(c, "burst", 50, p, m)   # noqa: E731
            L.append(f"| {CLBL[c]} | {LABEL[p]} | {g('c_wait1'):.1f} | {g('c_proc1'):.1f} | {g('c_wait2'):.1f} | "
                     f"{g('c_proc2'):.1f} | {g('split_frac'):.2f} |")
    pr = runs[runs.policy == "proposed"]
    L += ["", f"Scheduling overhead of the proposed policy (measured Python wall-clock per decision): "
          f"**{pr.sched_wall_us.mean():.0f} µs** on average (range of run means {pr.sched_wall_us.min():.0f}–"
          f"{pr.sched_wall_us.max():.0f} µs), modelled as {C.SCHEDULE_MS['proposed']} ms in the latency.",
          f"Mean |predicted − measured| end-to-end latency of the chosen placement: {pr.pred_abs_err.mean():.1f} ms.", ""]
    pm = json.load(open(RES / "predictor_metrics.json"))
    pm1 = json.load(open(RES / "predictor_metrics_round1.json"))
    te = pd.read_csv(RES / "predictor_test.csv")
    small = te[te.wait < 500]
    wmae = lambda d, c: np.average((d[c] - d.wait).abs(), weights=d.weight)   # noqa: E731
    L += ["## Waiting-time predictor (held-out training seed)", "",
          "| Estimator | MAE all rows (ms) | MAE waits < 500 ms (ms) | R² all rows |", "|---|---|---|---|"]
    for k, col, nm in [("xgboost", "xgb", "XGBoost, final model"),
                       ("rule_queue_len_x_mean_service", "est_queue_len", "Queue length × mean service (rule)"),
                       ("fallback_recent_mean_wait", "est_recent_wait", "Recent mean wait (fallback)")]:
        L.append(f"| {nm} | {pm[k]['MAE_ms']:.2f} | {wmae(small, col):.2f} | {pm[k]['R2']:.3f} |")
    L.append(f"| XGBoost, round-1 model | {pm1['xgboost']['MAE_ms']:.2f} | | {pm1['xgboost']['R2']:.3f} |")
    L.append(f"\nTraining rows {pm['n_train']:,}, test rows {pm['n_test']:,}.")
    (RES / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ======================= FIGURES =========================================
    x = np.arange(len(CONDS))

    # 1. headline: reduction vs nearest / least loaded / round robin
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (base, ttl) in zip(axes, [("nearest", "vs nearest node (baseline)"), ("least_loaded", "vs least loaded"),
                                      ("round_robin", "vs round robin")]):
        mu, sd = red[(base, "proposed")]
        for i, ((t, n), col) in enumerate(zip(SC, SC_COL)):
            ax.bar(x + (i - 1.5) * 0.2, [mu[(c, t, n)] for c in CONDS], 0.19, color=col, label=f"{t}, {n} robots",
                   yerr=[sd[(c, t, n)] for c in CONDS], error_kw=dict(ecolor=INK2, lw=0.7, capsize=1.5))
        avg = mu.mean()
        ax.axhline(avg, color=INK, lw=1, ls="--")
        ax.set_xticks(x, [CLBL2[c] for c in CONDS], fontsize=8); ax.grid(axis="x", visible=False)
        ax.set_title(f"{ttl}\naverage {avg:.1f} % (dashed line)", fontsize=10.5)
    axes[0].set_ylabel("Mean-latency reduction (%)"); axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.65, -0.2), ncol=4)
    fig.suptitle("Latency reduction of the proposed scheduler (Eq. 4)", fontweight="bold", y=1.09)
    save(fig, "fig01_latency_reduction.png")

    # 2-4. absolute mean / p95 / misses per policy, small multiples per condition
    for fname, m, scale, ylab, logy in [("fig02_mean_latency.png", "mean_e2e", 1, "Mean latency (ms, log)", True),
                                        ("fig03_p95_latency.png", "p95_e2e", 1, "p95 latency (ms, log)", True),
                                        ("fig04_deadline_misses.png", "miss_rate", 100, "Deadline misses (%)", False)]:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
        xs = np.arange(len(SC))
        for ax, c in zip(axes, CONDS):
            for i, p in enumerate(MAIN):
                mu = [scale * A(c, t, n, p, m) for t, n in SC]
                sd = [scale * agg.loc[(c, t, n, p), (m, "std")] for t, n in SC]
                ax.bar(xs + (i - 1.5) * 0.2, mu, 0.19, color=COL[p], label=LABEL[p], yerr=sd,
                       error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.2))
            if logy:
                ax.set_yscale("log")
                if m != "miss_rate":
                    ax.axhline(150, color=INK2, lw=0.9, ls="--")
            ax.set_xticks(xs, [s.replace(" ", "\n") for s in SC_LBL], fontsize=8); ax.grid(axis="x", visible=False)
            ax.set_title(CLBL[c], fontsize=10)
        axes[0].set_ylabel(ylab)
        axes[0].legend(fontsize=7.5, loc="upper left")
        ttl = {"mean_e2e": "Mean end-to-end latency", "p95_e2e": "95th-percentile latency",
               "miss_rate": "Deadline-miss rate"}[m]
        fig.suptitle(f"{ttl} by policy (error bars: std over 5 seeds; dashed: 150 ms route deadline)"
                     if logy else f"{ttl} by policy", fontweight="bold", y=1.03)
        save(fig, fname)

    # 5. latency over time (line charts), normal 50, seed 1
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), sharex=True)
    for ax, c in zip(axes.flat, CONDS):
        for p in MAIN:
            d = raw(c, "normal", 50, 1, p, ["t_gen", "e2e"])
            if d is None:
                continue
            s = d.groupby((d.t_gen // 2000) * 2).e2e.mean()
            ax.plot(s.index, s.values, lw=1.5, color=COL[p], label=LABEL[p])
        C.apply_condition(c)
        if C.FAILED_NODE:
            lo, hi = C.FAIL_WINDOW_MS
            ax.axvspan(lo / 1000, hi / 1000, color="#efefef", zorder=0)
            ax.text((lo + hi) / 2000, 0.97, f"{C.FAILED_NODE} unavailable", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=INK2)
        if C.DEGRADED_NODE:
            a, b = C.DEGRADE_WINDOW_MS
            for k in range(int(C.SIM_DURATION_MS // C.DEGRADE_PERIOD_MS)):
                ax.axvspan((k * C.DEGRADE_PERIOD_MS + a) / 1000, (k * C.DEGRADE_PERIOD_MS + b) / 1000,
                           ymin=0, ymax=0.045, color="#f2a600")
        ax.set_yscale("log"); ax.set_title(CLBL[c] + (f"  (yellow: {C.DEGRADED_NODE} degraded)" if C.DEGRADED_NODE else ""),
                                           fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Simulation time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean latency per 2 s (ms, log)")
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Latency over time (normal traffic, 50 robots, seed 1)", fontweight="bold", y=1.01)
    save(fig, "fig05_latency_over_time.png")

    # 6. CDF per condition, burst 50, seed 1
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, c in zip(axes, CONDS):
        for p in MAIN:
            d = raw(c, "burst", 50, 1, p, ["t_gen", "e2e"])
            if d is None:
                continue
            e = np.sort(d[d.t_gen >= C.WARMUP_MS].e2e.values)
            ax.plot(e, np.arange(1, len(e) + 1) / len(e), lw=1.8, color=COL[p], label=LABEL[p])
        ax.axvline(150, color=INK2, lw=0.9, ls="--")
        ax.set_xscale("log"); ax.set_title(CLBL[c], fontsize=10)
        ticks = [20, 100, 1000, 10000]
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(ticks, ["20", "100", "1k", "10k"])
        ax.set_xlabel("End-to-end latency (ms, log)")
    axes[0].set_ylabel("Fraction of requests ≤ x"); axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Latency distribution (CDF), burst traffic, 50 robots, seed 1", fontweight="bold", y=1.03)
    save(fig, "fig06_latency_cdf.png")

    # 7. latency breakdown, 50 robots burst
    groups = {"Network + edge": ["c_sense", "c_upload", "c_schedule", "c_forward", "c_inter_fog", "c_ret", "c_handover"],
              "Queue waiting": ["c_wait1", "c_wait2"], "Processing": ["c_proc1", "c_proc2"]}
    gcol = {"Network + edge": "#9c9c9c", "Queue waiting": "#ec4647", "Processing": "#257de0"}
    comp = runs.groupby(KEY + ["policy"])[sum(groups.values(), [])].mean()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    ymax = 200
    for ax, c in zip(axes, CONDS):
        xs = np.arange(len(MAIN)); bottom = np.zeros(len(MAIN))
        for g, cols in groups.items():
            v = np.array([comp.loc[(c, "burst", 50, p)][cols].sum() for p in MAIN])
            ax.bar(xs, v, 0.7, bottom=bottom, color=gcol[g], label=g, edgecolor="white", linewidth=1.5)
            bottom += v
        for xi, tot in zip(xs, bottom):
            if tot > ymax:
                ax.text(xi, ymax - 5, f"{tot:,.0f}\nms ↑", ha="center", va="top", fontsize=7.5, color="white",
                        fontweight="bold")
            else:
                ax.text(xi, tot + 2, f"{tot:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, ymax); ax.set_title(CLBL[c], fontsize=10); ax.grid(axis="x", visible=False)
        ax.set_xticks(xs, ["Nearest", "Least\nloaded", "Round\nrobin", "Proposed"], fontsize=8)
    axes[0].set_ylabel("Mean latency (ms)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(2.3, -0.2), ncol=3)
    fig.suptitle("Where the latency goes (burst traffic, 50 robots; ↑ = bar clipped)", fontweight="bold", y=1.03)
    save(fig, "fig07_latency_breakdown.png")

    # 8. node utilisation, degraded condition, burst 50
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    for ax, p in zip(axes, ["nearest", "least_loaded", "proposed"]):
        d = runs[(runs.policy == p) & (runs.condition == "degraded") & (runs.traffic == "burst") & (runs.fleet == 50)]
        xs = np.arange(len(C.NODE_IDS))
        ax.bar(xs - 0.2, [100 * d[f"util_{nd}_perc"].mean() for nd in C.NODE_IDS], 0.38, color="#257de0",
               label="Perception service (O1)")
        ax.bar(xs + 0.2, [100 * d[f"util_{nd}_map"].mean() for nd in C.NODE_IDS], 0.38, color="#00b894",
               label="Map/coordination service (O2)")
        ax.set_xticks(xs, [f"{nd}\n{'GPU' if C.FOG_NODES[nd]['gpu'] else 'CPU'}" for nd in C.NODE_IDS])
        ax.set_title(LABEL[p], fontsize=10); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Average utilisation (%)"); axes[-1].legend(fontsize=7.5)
    fig.suptitle("Fog-node utilisation (degraded node F2, burst traffic, 50 robots)", fontweight="bold", y=1.04)
    save(fig, "fig08_node_utilisation.png")

    # 9. ablation
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(abl)
    for i, p in enumerate(abl):
        mu = red[("nearest", p)][0]
        ax.bar(x + (i - (len(abl) - 1) / 2) * w, [mu[c].mean() for c in CONDS], w * 0.92, color=COL[p],
               label="Full proposed" if p == "proposed" else LABEL[p])
    ax.set_xticks(x, [CLBL[c] for c in CONDS]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean-latency reduction vs nearest (%)"); ax.set_ylim(0, 100)
    ax.set_title("Ablation: contribution of each component (average over the 4 cases per condition)")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    save(fig, "fig09_ablation.png")

    # 10. ML effect: deadline misses rule vs round-1 ML vs final ML, 50 robots
    fig, ax = plt.subplots(figsize=(10, 3.6))
    cases = [(c, t, 50) for c in CONDS for t in C.TRAFFIC_MODES]
    xs = np.arange(len(cases))
    for i, (p, nm) in enumerate([("proposed_no_ml", "Rule-based wait estimate (no ML)"),
                                 ("proposed_round1", "XGBoost before feedback retraining"),
                                 ("proposed", "XGBoost, final (proposed)")]):
        if p in pols:
            ax.bar(xs + (i - 1) * 0.27, [100 * A(*cs, p, "miss_rate") for cs in cases], 0.26, color=COL[p], label=nm)
    ax.set_xticks(xs, [f"{CLBL[c].split(' (')[0]}\n{t} 50" for c, t, _ in cases], fontsize=7.5)
    ax.grid(axis="x", visible=False); ax.set_ylabel("Deadline misses (%)")
    ax.set_title("Effect of the ML waiting-time predictor and its feedback retraining (50 robots)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig10_ml_effect.png")

    # 11. predictor accuracy
    ts = te.sample(min(20000, len(te)), random_state=0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, col, nm, cc, k in [(axes[0], "xgb", "XGBoost", "#257de0", "xgboost"),
                               (axes[1], "est_queue_len", "Queue length × mean service", "#f47230",
                                "rule_queue_len_x_mean_service")]:
        ax.scatter(ts.wait + 1, ts[col] + 1, s=4, alpha=0.25, color=cc, linewidths=0)
        lim = [1, max(ts.wait.max(), ts[col].max()) + 1]
        ax.plot(lim, lim, color=INK2, lw=1, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Actual wait + 1 (ms, log)")
        ax.set_title(f"{nm}  (R² {pm[k]['R2']:.2f})", fontsize=10)
    axes[0].set_ylabel("Predicted wait + 1 (ms, log)")
    fig.suptitle("Fog queue waiting-time prediction on a held-out simulation", fontweight="bold", y=1.02)
    save(fig, "fig11_predictor_accuracy.png")

    # 12. feature importance
    imp = pd.Series(pm["feature_importance_gain"]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(imp.index, imp.values, color="#257de0"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Gain"); ax.set_title("XGBoost feature importance")
    save(fig, "fig12_feature_importance.png")

    # 13. load sensitivity: mean latency 30 -> 50 robots (line chart)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, c in zip(axes, CONDS):
        for t, ls in [("normal", "-"), ("burst", "--")]:
            for p in MAIN:
                ax.plot(C.FLEET_SIZES, [A(c, t, n, p) for n in C.FLEET_SIZES], ls=ls, marker="o", ms=6, lw=2,
                        color=COL[p], label=LABEL[p] if (t == "normal" and c == CONDS[0]) else None)
        ax.set_yscale("log"); ax.set_xticks(C.FLEET_SIZES); ax.set_title(CLBL[c], fontsize=10)
        ax.set_xlabel("Fleet size (robots)")
    axes[0].set_ylabel("Mean latency (ms, log)")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[-1].plot([], [], "k-", label="normal traffic"); axes[-1].plot([], [], "k--", label="burst traffic")
    axes[-1].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Sensitivity to load: mean latency vs fleet size", fontweight="bold", y=1.03)
    save(fig, "fig13_load_sensitivity.png")


if __name__ == "__main__":
    main()
