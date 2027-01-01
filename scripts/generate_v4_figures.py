#!/usr/bin/env python3
"""Generate publication-grade 300-DPI xAI-obsidian matplotlib figures for Waymo Chinchilla v4 directly from sealed Run-6 receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
from scipy.stats import spearmanr

DEFAULT_LOG = Path("/Users/stevenyang/Documents/qualcomm/badas/logs/waymo_chinchilla_v4_e2e_run6_2027_01_01")
V1_LOG = Path("/Users/stevenyang/Documents/qualcomm/badas/logs/waymo_chinchilla_e2e_2026_12_31")
DEFAULT_OUT = Path("/Users/stevenyang/Documents/qualcomm/looped-av-rl/media")

BG = "#0b0f17"
PANEL = "#0f1522"
GRID_D = "#1e293b"
AXIS_D = "#475569"
TEXT_D = "#cbd5e1"
INK_D = "#f8fafc"
MUTED_D = "#94a3b8"

C_UNTIED = "#f1f5f9"   # crisp white
C_HUGINN = "#38bdf8"   # luminous cyan-blue
C_WAM = "#34d399"      # luminous emerald
C_AMBER = "#fbbf24"    # highlight amber (OPSD / peak)
C_CORAL = "#fb7185"    # alert coral (MatchedRandom / v1 bug)
C_VIOLET = "#a78bfa"   # Adaptive-IsoFLOP

ARM_LABEL = {
    "untied": "UntiedChinchilla (10 blocks)",
    "looped_huginn": "LoopedHuginn v4 (2×4 + DepthLoRA)",
    "looped_wam_search": "LoopedWAMSearch v4 (2×4 + WorldCritic)",
}
ARM_SHORT = {
    "untied": "Untied",
    "looped_huginn": "Huginn v4",
    "looped_wam_search": "WAMSearch v4",
}
ARM_COLOR = {
    "untied": C_UNTIED,
    "looped_huginn": C_HUGINN,
    "looped_wam_search": C_WAM,
}
ARM_MARKER = {
    "untied": "s",
    "looped_huginn": "o",
    "looped_wam_search": "^",
}


def _xai_dark_style(fig, axes):
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(PANEL)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS_D)
            ax.spines[sp].set_linewidth(0.9)
        ax.tick_params(colors=TEXT_D, labelsize=9.0, length=3.5, width=0.8)
        ax.xaxis.label.set_color(TEXT_D)
        ax.yaxis.label.set_color(TEXT_D)
        ax.title.set_color(INK_D)
        ax.grid(True, color=GRID_D, linewidth=0.75, alpha=0.9, zorder=0)


def _glow_plot(ax, x, y, color, lw=2.3, ls="-", marker=None, ms=6.6, zorder=5, label=None):
    ax.plot(x, y, color=color, linestyle=ls, linewidth=lw * 3.0, alpha=0.14, zorder=zorder - 1)
    ax.plot(x, y, color=color, linestyle=ls, linewidth=lw * 1.7, alpha=0.25, zorder=zorder - 1)
    ax.plot(
        x, y, color=color, linestyle=ls, linewidth=lw,
        marker=marker, markersize=ms, markeredgecolor=BG, markeredgewidth=1.0,
        zorder=zorder, label=label,
    )


def _ctx():
    return plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
        "axes.titlecolor": INK_D,
        "axes.labelcolor": TEXT_D,
        "text.color": TEXT_D,
        "savefig.dpi": 300,
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def fig_v4_isoflop_and_ablation(log_dir: Path, out_dir: Path):
    env = load_json(log_dir / "envelope_results.json")
    recs = env["records"]
    v1_env = load_json(V1_LOG / "envelope_results.json")
    v1_ok = [r for r in v1_env["records"] if r["loss"] < 0.0]
    v1_rho = float(spearmanr([r["loss"] for r in v1_ok], [r["dev_safe_goal_pct"] for r in v1_ok]).correlation)

    v4_rho_loss = float(spearmanr([r["loss"] for r in recs], [r["dev_safe_goal_pct"] for r in recs]).correlation)
    v4_rho_ode = float(spearmanr([r["ode_l1"] for r in recs], [r["dev_safe_goal_pct"] for r in recs]).correlation)
    v4_rho_ade = float(spearmanr([r["ade_m"] for r in recs], [r["dev_safe_goal_pct"] for r in recs]).correlation)

    budgets = sorted({int(r["budget"]) for r in recs})
    b_sizes = {b: 40 + 42 * i for i, b in enumerate(budgets)}

    with _ctx():
        fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.06]})
        fig.subplots_adjust(left=0.052, right=0.982, top=0.785, bottom=0.145, wspace=0.25)
        _xai_dark_style(fig, (ax0, ax1, ax2))

        # Panel A: Open-loop Chinchilla Iso-FLOP Frontier (best ReinFlow loss per budget per arm — lower is better)
        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            col = ARM_COLOR[arm]
            mk = ARM_MARKER[arm]
            ls = "--" if arm == "untied" else "-"
            sub = [r for r in recs if r["arm"] == arm]
            ax0.scatter(
                [r["C"] for r in sub], [r["loss"] for r in sub],
                s=22, color=col, alpha=0.25, marker=mk, edgecolors="none", zorder=2,
            )
            fx, fy = [], []
            for b in budgets:
                bsub = [r for r in sub if int(r["budget"]) == b]
                best = min(bsub, key=lambda r: r["loss"])
                fx.append(best["C"])
                fy.append(best["loss"])
            _glow_plot(ax0, fx, fy, color=col, lw=2.3, ls=ls, marker=mk, ms=6.6, zorder=5, label=ARM_LABEL[arm])

        top_b = max(budgets)
        ol_lines = [f"Open-loop @ C = {top_b:.0e} (T1):"]
        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            bsub = [r for r in recs if r["arm"] == arm and int(r["budget"]) == top_b]
            best = min(bsub, key=lambda r: r["loss"])
            ol_lines.append(f"{ARM_SHORT[arm]:12s} ({best['N']/1e6:4.2f}M): {best['loss']:.4f}")
        ax0.text(
            0.97, 0.96, "\n".join(ol_lines), transform=ax0.transAxes,
            va="top", ha="right", fontsize=7.4, color=INK_D, family="monospace",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#131c2e", edgecolor=C_HUGINN, lw=0.85),
            zorder=8,
        )
        ax0.set_xscale("log")
        ax0.set_xlim(min(budgets) * 0.72, max(budgets) * 1.42)
        ax0.set_ylim(0.50, 1.38)
        ax0.set_xlabel("Training compute C (3× fwd GEMM+SDPA FLOPs)", fontsize=8.8)
        ax0.set_ylabel("Dev ReinFlow loss (cfm + 0.5·ode, lower better)", fontsize=8.8)
        ax0.set_title("A. Open-loop Iso-FLOP frontier (lower better)", loc="left", fontsize=10.1, fontweight="bold", pad=11)
        leg0 = ax0.legend(loc="lower left", frameon=True, facecolor="#111827", edgecolor="#334155", fontsize=7.2)
        for t in leg0.get_texts():
            t.set_color(INK_D)

        # Panel B: Closed-loop dev safe-goal Iso-FLOP frontier (best scale per budget per arm)
        offsets = {
            ("untied", 0): (-10, 8), ("untied", 1): (0, 8), ("untied", 2): (0, 8),
            ("looped_huginn", 0): (12, 6), ("looped_huginn", 1): (0, -14), ("looped_huginn", 2): (0, -14),
            ("looped_wam_search", 0): (0, -15), ("looped_wam_search", 1): (0, -14), ("looped_wam_search", 2): (0, 8),
        }
        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            col = ARM_COLOR[arm]
            mk = ARM_MARKER[arm]
            ls = "--" if arm == "untied" else "-"
            sub = [r for r in recs if r["arm"] == arm]
            ax1.scatter(
                [r["C"] for r in sub], [r["dev_safe_goal_pct"] for r in sub],
                s=22, color=col, alpha=0.25, marker=mk, edgecolors="none", zorder=2,
            )
            fx, fy, fscales = [], [], []
            for b in budgets:
                bsub = [r for r in sub if int(r["budget"]) == b]
                best = max(bsub, key=lambda r: (r["dev_safe_goal_pct"], -r["ode_l1"]))
                fx.append(best["C"])
                fy.append(best["dev_safe_goal_pct"])
                fscales.append(best["scale"])
            _glow_plot(ax1, fx, fy, color=col, lw=2.3, ls=ls, marker=mk, ms=6.6, zorder=5, label=ARM_SHORT[arm])
            for bi, (x0, y0, sc) in enumerate(zip(fx, fy, fscales)):
                ox, oy = offsets.get((arm, bi), (0, 8))
                ax1.annotate(
                    f"{sc}", (x0, y0), xytext=(ox, oy),
                    textcoords="offset points", ha="center", fontsize=7.4, color=col, fontweight="bold",
                )

        top_lines = [f"Pre-RL closed-loop @ {top_b:.0e}:"]
        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            bsub = [r for r in recs if r["arm"] == arm and int(r["budget"]) == top_b]
            best = max(bsub, key=lambda r: (r["dev_safe_goal_pct"], -r["ode_l1"]))
            top_lines.append(
                f"{ARM_SHORT[arm]:12s} {best['scale']}: {best['dev_safe_goal_pct']:4.1f}%"
            )
        ax1.text(
            0.03, 0.96, "\n".join(top_lines), transform=ax1.transAxes,
            va="top", ha="left", fontsize=7.4, color=INK_D, family="monospace",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#131c2e", edgecolor="#334155", lw=0.85),
            zorder=8,
        )

        ax1.set_xscale("log")
        ax1.set_xlim(min(budgets) * 0.72, max(budgets) * 1.42)
        ys_all = [r["dev_safe_goal_pct"] for r in recs]
        ax1.set_ylim(max(0, min(ys_all) - 7), min(102, max(ys_all) + 14))
        ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax1.set_xlabel("Training compute C (3× fwd GEMM+SDPA FLOPs)", fontsize=8.8)
        ax1.set_ylabel("Pre-RL closed-loop safe goal (%, 256 dev)", fontsize=8.8)
        ax1.set_title("B. Pre-RL closed-loop frontier (27 runs)", loc="left", fontsize=10.1, fontweight="bold", pad=11)

        # Panel C: Open-loop ReinFlow ODE L1 vs Closed-loop Safety (v4 vs v1 inversion)
        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            col = ARM_COLOR[arm]
            mk = ARM_MARKER[arm]
            sub = [r for r in recs if r["arm"] == arm]
            ax2.scatter(
                [r["ode_l1"] for r in sub], [r["dev_safe_goal_pct"] for r in sub],
                s=[b_sizes[int(r["budget"])] for r in sub],
                color=col, marker=mk, alpha=0.82, edgecolor=BG, linewidth=0.8, zorder=4,
                label=ARM_SHORT[arm],
            )
        xs_ode = np.array([r["ode_l1"] for r in recs])
        ys_cl = np.array([r["dev_safe_goal_pct"] for r in recs])
        if np.std(xs_ode) > 1e-8:
            m, b0 = np.polyfit(xs_ode, ys_cl, 1)
            xline = np.linspace(xs_ode.min(), xs_ode.max(), 50)
            ax2.plot(xline, m * xline + b0, color=C_AMBER, linestyle=":", linewidth=1.6, alpha=0.85, zorder=3)

        aligned_color = C_WAM if v4_rho_ode < -0.2 else (C_AMBER if v4_rho_ode < 0.2 else C_CORAL)
        box_txt = (
            f"Open- vs. Closed-Loop (n={len(recs)})\n"
            f"v4 ODE L1 vs safe: r = {v4_rho_ode:+.3f}\n"
            f"v4 ADE m vs safe:  r = {v4_rho_ade:+.3f}\n"
            f"v4 Loss vs safe:   r = {v4_rho_loss:+.3f}\n"
            f"v1 (buggy route):  r = {v1_rho:+.3f}"
        )
        ax2.text(
            0.97, 0.96, box_txt, transform=ax2.transAxes,
            va="top", ha="right", fontsize=7.4, color=INK_D, family="monospace",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#131c2e", edgecolor=aligned_color, lw=0.95),
            zorder=8,
        )
        ax2.set_ylim(max(0, min(ys_all) - 7), min(102, max(ys_all) + 14))
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax2.set_xlabel("Open-loop 4-step ReinFlow ODE L1 (left better)", fontsize=8.8)
        ax2.set_ylabel("Pre-RL closed-loop safe goal (%)", fontsize=8.8)
        ax2.set_title("C. v1 → v4 inversion eliminated (size = C)", loc="left", fontsize=10.1, fontweight="bold", pad=11)

        fig.suptitle(
            "WAYMO v4 ARCHITECTURAL ABLATION  |  Open-Loop Iso-FLOP Win, Pre-RL Covariate Shift & v1 → v4 Alignment",
            x=0.02, y=0.945, ha="left", fontsize=12.4, fontweight="bold", color=INK_D,
        )
        fig.text(
            0.02, 0.885,
            "27 real WOMD runs (8,192 train / 256 dev, B=512, seed 17, 0/27 explosions vs. 5/75 in v1): LoopedHuginn v4 beats Untied open-loop @ 1e16 with 2.25× fewer params; pre-RL covariate shift motivates Stage 3 RL.",
            fontsize=8.4, color=MUTED_D,
        )
        out_path = out_dir / "v4_isoflop_and_ablation.png"
        fig.savefig(out_path, facecolor=BG)
        plt.close(fig)
        print(f"WROTE {out_path}")


def fig_v4_cold_pareto_and_rl(log_dir: Path, out_dir: Path):
    pf = load_json(log_dir / "pareto_frontier.json")
    ckpts = pf["checkpoints"]
    by_arm = {run["config"]["arm"]: run for run in ckpts.values() if run["config"].get("C_rl_flops", 0) > 0}
    pre_by_arm = {run["config"]["arm"]: run for run in ckpts.values() if run["config"].get("C_rl_flops", 0) == 0}

    with _ctx():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.5), gridspec_kw={"width_ratios": [1.14, 1.0]})
        fig.subplots_adjust(left=0.068, right=0.975, top=0.79, bottom=0.155, wspace=0.25)
        _xai_dark_style(fig, (ax1, ax2))

        # Panel A: 1,000-scene cold Pareto Frontier (Safe Goal % vs Inference GFLOP/step)
        all_pts = []
        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            run = by_arm[arm]
            col = ARM_COLOR[arm]
            mk = ARM_MARKER[arm]
            scores = run["scores"]

            # Static depth curve K1, K2, K4, K8
            static_ks = [k for k in ("K1", "K2", "K4", "K8") if k in scores]
            xs = [scores[k]["gflop_per_step"] for k in static_ks]
            ys = [scores[k]["metrics"]["safe_goal_pct"]["mean"] for k in static_ks]
            los = [scores[k]["metrics"]["safe_goal_pct"]["ci95"][0] for k in static_ks]
            his = [scores[k]["metrics"]["safe_goal_pct"]["ci95"][1] for k in static_ks]
            if len(xs) > 1:
                _glow_plot(ax1, xs, ys, color=col, lw=2.2, ls="-", marker=mk, ms=6.8, zorder=5, label=f"{ARM_SHORT[arm]} (K1–K8)")
            else:
                ax1.scatter(xs, ys, s=86, color=col, marker=mk, edgecolor=BG, linewidth=1.0, zorder=6, label=f"{ARM_SHORT[arm]} (K1)")
            ax1.errorbar(
                xs, ys,
                yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
                fmt="none", ecolor=col, elinewidth=1.2, capsize=3.0, alpha=0.75, zorder=4,
            )
            for k, x0, y0 in zip(static_ks, xs, ys):
                all_pts.append((x0, y0, f"{ARM_SHORT[arm]} {k}"))
                ax1.annotate(k, (x0, y0), xytext=(4, 5), textcoords="offset points", fontsize=7.4, color=col)

            # Special policies: OPSD-K2, Adaptive-IsoFLOP, MatchedRandom
            for pol, pcol, pmk, plbl in [
                ("OPSD-K2", C_AMBER, "*", f"{ARM_SHORT[arm]} OPSD-K2"),
                ("Adaptive-IsoFLOP", C_VIOLET, "D", f"{ARM_SHORT[arm]} Adaptive"),
                ("MatchedRandom", C_CORAL, "x", None),
            ]:
                if pol in scores:
                    r = scores[pol]
                    x0 = r["gflop_per_step"]
                    y0 = r["metrics"]["safe_goal_pct"]["mean"]
                    lo, hi = r["metrics"]["safe_goal_pct"]["ci95"]
                    sz = 125 if pmk == "*" else 66
                    if pmk == "x":
                        ax1.scatter([x0], [y0], s=55, color=pcol, marker=pmk, linewidths=1.8, zorder=7)
                    else:
                        ax1.scatter([x0], [y0], s=sz, color=pcol, marker=pmk, edgecolor=BG, linewidth=0.9, zorder=7)
                    ax1.errorbar([x0], [y0], yerr=[[y0 - lo], [hi - y0]], fmt="none", ecolor=pcol, elinewidth=1.1, capsize=2.8, zorder=6)
                    if pol == "OPSD-K2":
                        if arm == "looped_wam_search":
                            ax1.annotate(
                                f"WAM OPSD-K2\n{y0:.1f}% @ {x0:.2f} GF",
                                (x0, y0), xytext=(12, -16), textcoords="offset points",
                                fontsize=7.3, fontweight="bold", color=C_AMBER,
                                bbox=dict(boxstyle="round,pad=0.25", facecolor="#131c2e", edgecolor=C_AMBER, lw=0.75),
                                zorder=9,
                            )
                        else:
                            ax1.annotate(
                                f"Huginn OPSD-K2\n{y0:.1f}% (SP {r['metrics']['multi_agent_selfplay_safe_pct']['mean']:.1f}%)",
                                (x0, y0), xytext=(10, -20), textcoords="offset points",
                                fontsize=7.0, fontweight="bold", color=C_AMBER,
                                bbox=dict(boxstyle="round,pad=0.24", facecolor="#131c2e", edgecolor=C_AMBER, lw=0.7),
                                zorder=9,
                            )
                    all_pts.append((x0, y0, plbl or f"{ARM_SHORT[arm]} {pol}"))

        # Draw non-dominated inference Pareto step curve
        nd = sorted(pf["frontier_infer_flops"], key=lambda p: p["gflop_per_step"])
        if len(nd) >= 2:
            ax1.plot(
                [p["gflop_per_step"] for p in nd],
                [p["safe_goal_pct"] for p in nd],
                color=C_AMBER, linestyle="--", linewidth=1.35, alpha=0.85, zorder=3,
                label="Non-dominated Pareto frontier",
            )

        # Custom legend handles for special policies
        ax1.scatter([], [], s=110, color=C_AMBER, marker="*", edgecolor=BG, label="OPSD-K2 (K=8 → K=2 distill)")
        ax1.scatter([], [], s=58, color=C_VIOLET, marker="D", edgecolor=BG, label="Adaptive-IsoFLOP (HaltHead)")
        ax1.scatter([], [], s=48, color=C_CORAL, marker="x", linewidths=1.8, label="MatchedRandom control")

        ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax1.set_xlabel("Inference compute per controlled policy step (GFLOP/step)", fontsize=9.4)
        ax1.set_ylabel("Cold held-out safe goal completion (%, N = 1,000, 95% CI)", fontsize=9.4)
        ax1.set_title("A. 1,000-scene cold Pareto frontier (single-ego safe goal)", loc="left", fontsize=10.8, fontweight="bold", pad=12)
        leg1 = ax1.legend(loc="lower right", frameon=True, facecolor="#111827", edgecolor="#334155", fontsize=7.3, ncol=1)
        for t in leg1.get_texts():
            t.set_color(INK_D)

        # Panel B: Headline comparison bars (Single-Ego Safe Goal % vs Multi-Agent Self-Play Safe %)
        short_bar = {"looped_huginn": "Huginn T2", "looped_wam_search": "WAM T1"}
        bars_spec = []
        u = by_arm["untied"]
        bars_spec.append(("Untied T3\nRL K1", u["scores"]["K1"], C_UNTIED))
        for arm in ("looped_huginn", "looped_wam_search"):
            r = by_arm[arm]
            col = ARM_COLOR[arm]
            sb = short_bar[arm]
            for pol, tag, bcol in [
                ("K4", f"{sb}\nRL K4", col),
                ("K8", f"{sb}\nRL K8", col),
                ("OPSD-K2", f"{sb}\nOPSD-K2", C_AMBER),
                ("Adaptive-IsoFLOP", f"{sb}\nAdaptive", C_VIOLET),
            ]:
                if pol in r["scores"]:
                    bars_spec.append((tag, r["scores"][pol], bcol))

        xb = np.arange(len(bars_spec))
        bw = 0.37
        ego_y = [s["metrics"]["safe_goal_pct"]["mean"] for _, s, _ in bars_spec]
        ego_err = [
            [s["metrics"]["safe_goal_pct"]["mean"] - s["metrics"]["safe_goal_pct"]["ci95"][0] for _, s, _ in bars_spec],
            [s["metrics"]["safe_goal_pct"]["ci95"][1] - s["metrics"]["safe_goal_pct"]["mean"] for _, s, _ in bars_spec],
        ]
        sp_y = [s["metrics"]["multi_agent_selfplay_safe_pct"]["mean"] for _, s, _ in bars_spec]
        sp_err = [
            [s["metrics"]["multi_agent_selfplay_safe_pct"]["mean"] - s["metrics"]["multi_agent_selfplay_safe_pct"]["ci95"][0] for _, s, _ in bars_spec],
            [s["metrics"]["multi_agent_selfplay_safe_pct"]["ci95"][1] - s["metrics"]["multi_agent_selfplay_safe_pct"]["mean"] for _, s, _ in bars_spec],
        ]
        cols = [c for _, _, c in bars_spec]

        ax2.bar(xb - bw / 2, ego_y, width=bw, color=cols, alpha=0.88, edgecolor=BG, linewidth=0.7, zorder=3, label="Single-ego safe goal %")
        ax2.errorbar(xb - bw / 2, ego_y, yerr=ego_err, fmt="none", ecolor=INK_D, elinewidth=1.0, capsize=2.5, zorder=5)
        ax2.bar(xb + bw / 2, sp_y, width=bw, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.0, hatch="///", zorder=3, label="Multi-agent self-play safe %")
        ax2.errorbar(xb + bw / 2, sp_y, yerr=sp_err, fmt="none", ecolor=TEXT_D, elinewidth=0.9, capsize=2.2, zorder=5)

        for i, (ye, ys) in enumerate(zip(ego_y, sp_y)):
            ax2.text(i - bw / 2, ye + ego_err[1][i] + 1.2, f"{ye:.1f}", ha="center", va="bottom", fontsize=7.0, color=INK_D, fontweight="bold")
            ax2.text(i + bw / 2, ys + sp_err[1][i] + 1.2, f"{ys:.1f}", ha="center", va="bottom", fontsize=6.8, color=MUTED_D)

        ax2.set_xticks(xb)
        ax2.set_xticklabels([lbl for lbl, _, _ in bars_spec], fontsize=7.0, rotation=0, ha="center")
        ax2.set_ylim(0, min(108, max(max(ego_y), max(sp_y)) + 13))
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax2.set_ylabel("Cold held-out safety (%, N = 1,000, 10k bootstrap 95% CI)", fontsize=9.0)
        ax2.set_title("B. Single-ego vs. variable self-play safety (2–16 agents, mean 6.7)", loc="left", fontsize=9.8, fontweight="bold", pad=12)
        leg2 = ax2.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor="#334155", fontsize=7.5)
        for t in leg2.get_texts():
            t.set_color(INK_D)

        fig.suptitle(
            "1,000-SCENE COLD HELD-OUT PARETO  |  Post-RL GSPO + OPSD (K=8 → K=2) + Variable Self-Play",
            x=0.02, y=0.945, ha="left", fontsize=12.4, fontweight="bold", color=INK_D,
        )
        fig.text(
            0.02, 0.885,
            "1,000 scene-disjoint cold WOMD scenarios (80 steps, 10k paired bootstrap 95% CIs; self-play has no progress gate). Total FLOPs: U 1.28e17, H 9.52e16 (9.88e16 OPSD), W 5.08e16 (5.28e16 OPSD).",
            fontsize=8.0, color=MUTED_D,
        )
        out_path = out_dir / "v4_cold_pareto_and_rl.png"
        fig.savefig(out_path, facecolor=BG)
        plt.close(fig)
        print(f"WROTE {out_path}")


def fig_v4_mechanistic_and_roofline(log_dir: Path, out_dir: Path):
    pf = load_json(log_dir / "pareto_frontier.json")
    rq = load_json(log_dir / "roofline_qualification.json")
    by_arm = {run["config"]["arm"]: run for run in pf["checkpoints"].values() if run["config"].get("C_rl_flops", 0) > 0}

    with _ctx():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.06, 1.08]})
        fig.subplots_adjust(left=0.068, right=0.975, top=0.79, bottom=0.145, wspace=0.24)
        _xai_dark_style(fig, (ax1, ax2))

        # Panel A: Mechanistic probes (action refinement ||a_k - a_{k-1}|| across loop transitions 1->2 .. 7->8)
        steps = np.arange(2, 9)
        for arm in ("looped_huginn", "looped_wam_search"):
            probes = by_arm[arm].get("mechanistic_probes")
            if not probes:
                continue
            col = ARM_COLOR[arm]
            mk = ARM_MARKER[arm]
            for split, ls, alpha_tag in (("dense", "-", "Dense (>=6 moving veh)"), ("nominal", "--", "Nominal (<6 moving veh)")):
                vals = probes[split]["loop_action_delta"]
                if not vals:
                    continue
                n_sc = probes[split]["n"]
                if split == "dense":
                    _glow_plot(ax1, steps[:len(vals)], vals, color=col, lw=2.3, ls=ls, marker=mk, ms=6.2, zorder=5,
                               label=f"{ARM_SHORT[arm]} · {alpha_tag} (n={n_sc})")
                else:
                    ax1.plot(steps[:len(vals)], vals, color=col, linestyle=ls, linewidth=1.6, alpha=0.72,
                             marker=mk, markersize=4.8, markerfacecolor=PANEL, markeredgecolor=col, zorder=4,
                             label=f"{ARM_SHORT[arm]} · {alpha_tag} (n={n_sc})")

        # Secondary info box summarizing mean hidden delta & hazard delta at final loop vs early loop
        summary_lines = ["Mean hidden ||Δh|| & hazard Δp (Dense vs. Nominal):"]
        for arm in ("looped_huginn", "looped_wam_search"):
            pr = by_arm[arm].get("mechanistic_probes") or {}
            if pr.get("dense", {}).get("loop_h_delta") and pr.get("nominal", {}).get("loop_h_delta"):
                dh_d = np.mean(pr["dense"]["loop_h_delta"])
                dh_n = np.mean(pr["nominal"]["loop_h_delta"])
                dz_d = np.mean(np.abs(pr["dense"]["loop_hazard_delta"]))
                dz_n = np.mean(np.abs(pr["nominal"]["loop_hazard_delta"]))
                summary_lines.append(
                    f"{ARM_SHORT[arm]}: Δh {dh_d:.2f}/{dh_n:.2f} | |Δhaz| {dz_d:.4f}/{dz_n:.4f}"
                )
        ax1.text(
            0.97, 0.96, "\n".join(summary_lines), transform=ax1.transAxes,
            va="top", ha="right", fontsize=7.6, color=INK_D, family="monospace",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#131c2e", edgecolor="#334155", lw=0.85),
            zorder=8,
        )

        ax1.set_xticks(steps)
        ax1.set_xticklabels([f"{k-1}→{k}" for k in steps], fontsize=8.8)
        ax1.set_xlabel("Recurrent loop transition (post-coda prefix readout at every k)", fontsize=9.4)
        ax1.set_ylabel(r"Mean action refinement $\|a_k - a_{k-1}\|_2$", fontsize=9.4)
        ax1.set_title("A. Mechanistic loop refinement: dense vs. nominal cold scenes", loc="left", fontsize=10.6, fontweight="bold", pad=12)
        leg1 = ax1.legend(loc="upper right", bbox_to_anchor=(0.985, 0.77), frameon=True, facecolor="#111827", edgecolor="#334155", fontsize=7.5)
        for t in leg1.get_texts():
            t.set_color(INK_D)

        # Panel B: A100-40GB v4 BF16 Roofline (T1..T3 compiled vs eager)
        ai = np.logspace(1.0, 3.0, 300)
        peak_a100 = rq["hardware"]["peak_bf16_tflops"]
        bw_a100 = rq["hardware"].get("nominal_tb_s", rq["hardware"].get("hbm_tb_s", 1.555))
        ridge = peak_a100 / bw_a100
        roof = np.minimum(peak_a100, bw_a100 * ai)

        ax2.loglog(ai, roof, color=MUTED_D, linewidth=2.1, zorder=3, label=f"A100-40GB BF16 roof ({peak_a100:.0f} TF/s, {bw_a100:.2f} TB/s)")
        ax2.fill_between(ai, 5, roof, color=C_HUGINN, alpha=0.04, zorder=1)
        ax2.axvline(ridge, color=AXIS_D, linewidth=1.0, linestyle="--", zorder=2)
        ax2.text(ridge * 1.06, peak_a100 * 1.08, f"Ridge\n{ridge:.0f} F/B", ha="left", fontsize=7.9, color=MUTED_D)

        def get_mode(row, name):
            return [m for m in row["modes"] if m["mode"] == name][0]

        for arm in ("untied", "looped_huginn", "looped_wam_search"):
            col = ARM_COLOR[arm]
            mk = ARM_MARKER[arm]
            rows = [r for r in rq["rows"] if r["arm"] == arm]
            xs = [r["ai_block"] for r in rows]
            ys = [get_mode(r, "compiled_bf16")["achieved_tflops"] for r in rows]
            _glow_plot(ax2, xs, ys, color=col, lw=2.1, ls="-", marker=mk, ms=6.2, zorder=5,
                       label=f"{ARM_SHORT[arm]} (B=512 compiled)")

        u_rows = [r for r in rq["rows"] if r["arm"] == "untied"]
        ax2.plot(
            [r["ai_block"] for r in u_rows],
            [get_mode(r, "eager_bf16")["achieved_tflops"] for r in u_rows],
            color=C_AMBER, linestyle=":", linewidth=1.6, marker="s", markersize=4.6,
            markerfacecolor=PANEL, markeredgecolor=C_AMBER, zorder=4, label="Untied (B=512 eager)",
        )

        # Highlight top T3 compiled MFU + compiled env_steps_s
        t3u = [r for r in u_rows if r["scale"] == "T3"][0]
        t3m = get_mode(t3u, "compiled_bf16")
        ax2.annotate(
            f"v4 T3 Untied: {t3m['achieved_tflops']:.1f} TF/s ({t3m['bf16_mfu_pct']:.1f}% MFU)\n"
            f"vec_sim: {rq['env_steps_s']:,.0f} steps/s (compiled)",
            xy=(t3u["ai_block"], t3m["achieved_tflops"]), xytext=(16.0, 175.0),
            fontsize=8.0, fontweight="bold", color=INK_D,
            arrowprops=dict(arrowstyle="->", color=C_HUGINN, lw=1.1, connectionstyle="arc3,rad=-0.1"),
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#131c2e", edgecolor=C_HUGINN, lw=0.9),
            zorder=8,
        )

        ax2.set_xlim(12, 650)
        ax2.set_ylim(5, 480)
        ax2.set_xlabel("Analytical whole-block arithmetic intensity (FLOPs/byte, log)", fontsize=9.4)
        ax2.set_ylabel("Achieved BF16 throughput (TFLOP/s, log)", fontsize=9.4)
        ax2.set_title("B. v4 JAX Scaling Book A100-40GB BF16 roofline (T1–T3)", loc="left", fontsize=10.6, fontweight="bold", pad=12)
        leg2 = ax2.legend(loc="lower right", frameon=True, facecolor="#111827", edgecolor="#334155", fontsize=7.3)
        for t in leg2.get_texts():
            t.set_color(INK_D)

        fig.suptitle(
            "MECHANISTIC RECURRENCE PROBES & SYSTEMS ROOFLINE  |  What Loops Compute & How Fast They Run",
            x=0.02, y=0.945, ha="left", fontsize=12.4, fontweight="bold", color=INK_D,
        )
        fig.text(
            0.02, 0.885,
            "Left: per-loop trajectory refinement across 1,000 cold WOMD scenes split into dense (>=6 moving vehicles at reset) vs. nominal. Right: A100-SXM4-40GB compiled BF16 roofline.",
            fontsize=8.5, color=MUTED_D,
        )
        out_path = out_dir / "v4_mechanistic_probes_and_roofline.png"
        fig.savefig(out_path, facecolor=BG)
        plt.close(fig)
        print(f"WROTE {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_v4_isoflop_and_ablation(args.log_dir, args.out_dir)
    fig_v4_cold_pareto_and_rl(args.log_dir, args.out_dir)
    fig_v4_mechanistic_and_roofline(args.log_dir, args.out_dir)


if __name__ == "__main__":
    main()
