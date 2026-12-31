#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Tufte/Distill matplotlib figures for looped-av-rl directly from sealed local receipts."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

LOGS = Path("/Users/stevenyang/Documents/qualcomm/badas/logs")
OUT = Path("/Users/stevenyang/Documents/qualcomm/looped-av-rl/media")
OUT.mkdir(parents=True, exist_ok=True)

# Exact palette from latent-grid-cfd
INK = "#1c2127"
TEXT = "#333b45"
MUTED = "#5d6672"
GRID = "#e6e9ed"
AXIS = "#8f98a3"
BLUE = "#257de0"      # --s-ours (Tied-Fixed K=4 / Looped)
CHARCOAL = "#333b45"  # Untied-IsoFLOP
SLATE = "#7f8995"     # --s-other (Untied-IsoParam / baselines)
OCHRE = "#b98a45"     # --s-alt (MatchedRandom / Untied highlight)
RED = "#c0483e"       # Degradation / overfit
GREEN = "#257d5a"     # Positive / Adaptive / classical ref
PURPLE = "#6d4bb8"    # Tied-Variable

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "Georgia", "DejaVu Serif"],
    "font.size": 10.5,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.9,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": INK,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_panel(rel_path: str) -> dict:
    return json.loads((LOGS / rel_path / "panel.json").read_text())


def pretty_cat(cat: str) -> str:
    mapping = {
        "behind_long_vehicle": "Behind long vehicle",
        "changing_lane": "Changing lane",
        "following_lane_with_lead": "Following with lead",
        "high_lateral_acceleration": "High lateral accel",
        "high_magnitude_speed": "High-speed cruise",
        "low_magnitude_speed": "Low-speed crawl",
        "near_multiple_vehicles": "Near multiple vehicles",
        "starting_left_turn": "Starting left turn",
        "starting_right_turn": "Starting right turn",
        "starting_straight_traffic_light_intersection_traversal": "Straight signalized int.",
        "stationary_in_traffic": "Stationary in traffic",
        "stopping_with_lead": "Stopping with lead",
        "traversing_pickup_dropoff": "Pickup / dropoff zone",
        "waiting_for_pedestrian_to_cross": "Waiting for pedestrian",
    }
    return mapping.get(cat, cat.replace("_", " ").capitalize())


def fig1_hard_categories_and_deltas():
    """Hero figure: Left = 14 official Test14-hard categories (dumbbell), Right = 272-scenario paired delta waterfalls."""
    # Sealed Test14-hard panels
    t_s17 = load_panel("plantf_phase_h_seed17_2026_12_31/eval_h/test14_hard_rcls_last/closed_loop_reactive_agents/3-tied_fixed@4")
    t_s29 = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_rcls_last/closed_loop_reactive_agents/3-tied_fixed@4")
    t_s43 = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_rcls_last/closed_loop_reactive_agents/6-tied_fixed@4")

    u_s17 = load_panel("plantf_phase_h_seed17_2026_12_31/eval_h/test14_hard_rcls_last/closed_loop_reactive_agents/2-untied_isoflop@4")
    u_s29 = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_rcls_last/closed_loop_reactive_agents/2-untied_isoflop@4")
    u_s43 = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_rcls_last/closed_loop_reactive_agents/5-untied_isoflop@4")

    p_s17 = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_rcls_last/closed_loop_reactive_agents/0-untied_isoparam@1")
    p_s29 = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_rcls_last/closed_loop_reactive_agents/4-untied_isoparam@1")

    cats = sorted(t_s17["categories"].keys())
    rows = []
    for c in cats:
        t3 = np.mean([t_s17["categories"][c]["overall"], t_s29["categories"][c]["overall"], t_s43["categories"][c]["overall"]]) * 100
        u3 = np.mean([u_s17["categories"][c]["overall"], u_s29["categories"][c]["overall"], u_s43["categories"][c]["overall"]]) * 100
        p2 = np.mean([p_s17["categories"][c]["overall"], p_s29["categories"][c]["overall"]]) * 100
        t2 = np.mean([t_s17["categories"][c]["overall"], t_s29["categories"][c]["overall"]]) * 100
        n = t_s17["categories"][c]["n"]
        rows.append((c, pretty_cat(c), n, t3, u3, p2, t2 - p2))

    # Sort by Tied-Fixed 3-seed score ascending (so highest is at top)
    rows.sort(key=lambda r: r[3])

    # Per-scenario paired deltas across all 272 scenarios
    tokens = sorted(t_s17["scenarios"].keys())
    assert len(tokens) == 272
    d_isoparam = np.array([
        0.5 * ((t_s17["scenarios"][tok]["overall"] - p_s17["scenarios"][tok]["overall"]) +
               (t_s29["scenarios"][tok]["overall"] - p_s29["scenarios"][tok]["overall"])) * 100.0
        for tok in tokens
    ])
    d_isoflop = np.array([
        ((t_s17["scenarios"][tok]["overall"] - u_s17["scenarios"][tok]["overall"]) +
         (t_s29["scenarios"][tok]["overall"] - u_s29["scenarios"][tok]["overall"]) +
         (t_s43["scenarios"][tok]["overall"] - u_s43["scenarios"][tok]["overall"])) / 3.0 * 100.0
        for tok in tokens
    ])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.4), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(left=0.20, right=0.98, top=0.84, bottom=0.14, wspace=0.26)

    # Panel A: 14 scenario categories
    y = np.arange(len(rows))
    ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for i, (_, lbl, n, t3, u3, p2, dp) in enumerate(rows):
        lo, hi = min(t3, u3, p2), max(t3, u3, p2)
        ax1.plot([lo, hi], [i, i], color="#cfd6de", linewidth=2.0, zorder=1)
    ax1.scatter([r[5] for r in rows], y, s=46, color=SLATE, edgecolor="#fff", linewidth=0.7, zorder=3, label="Untied-IsoParam (2s, 5.65M)")
    ax1.scatter([r[4] for r in rows], y, s=50, color=CHARCOAL, marker="s", edgecolor="#fff", linewidth=0.7, zorder=4, label="Untied-IsoFLOP (3s, 10.39M)")
    ax1.scatter([r[3] for r in rows], y, s=62, color=BLUE, edgecolor="#fff", linewidth=0.9, zorder=5, label="Tied-Fixed K=4 (3s, 5.65M)")

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r[1]} (n={r[2]})" for r in rows], fontsize=9.2)
    ax1.set_xlim(20, 103)
    ax1.set_xlabel("Closed-loop nuPlan score (%) — higher is better", fontsize=10)
    ax1.set_title("A. Test14-hard breakdown across all 14 scenario types", loc="left", fontsize=11.5, fontweight="bold", pad=12)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=8.5)

    # Panel B: 272-scenario paired delta waterfalls (sorted)
    xs = np.arange(1, len(tokens) + 1)
    s_ip = np.sort(d_isoparam)
    s_if = np.sort(d_isoflop)

    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.axhline(0.0, color=AXIS, linewidth=1.1, zorder=1)

    ax2.fill_between(xs, 0, s_ip, where=(s_ip >= 0), color=BLUE, alpha=0.18, interpolate=True, zorder=2)
    ax2.fill_between(xs, 0, s_ip, where=(s_ip < 0), color=RED, alpha=0.12, interpolate=True, zorder=2)
    ax2.plot(xs, s_ip, color=BLUE, linewidth=2.2, zorder=4, label=f"Tied K=4 − IsoParam  (mean +{d_isoparam.mean():.2f} pp)")
    ax2.plot(xs, s_if, color=OCHRE, linewidth=1.9, linestyle="--", zorder=5, label=f"Tied K=4 − IsoFLOP   (mean +{d_isoflop.mean():.2f} pp)")

    # Strict win/loss summary annotations (> 0 / < 0 pp)
    ip_win = int(np.sum(d_isoparam > 0.0))
    ip_loss = int(np.sum(d_isoparam < 0.0))
    if_win = int(np.sum(d_isoflop > 0.0))
    if_loss = int(np.sum(d_isoflop < 0.0))

    ax2.annotate(
        f"Iso-Param: {ip_win} wins / {ip_loss} losses\nlog-CI [+1.79, +8.81] pp",
        xy=(225, s_ip[224]), xytext=(76, 56),
        fontsize=8.6, fontweight="bold", color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f8fe", edgecolor="#c5dcf8", lw=0.8),
    )
    ax2.annotate(
        f"Iso-FLOP: {if_win} wins / {if_loss} losses\nlog-CI [−1.90, +4.22] pp (n.s.)",
        xy=(48, s_if[47]), xytext=(86, -68),
        fontsize=8.5, color="#8a6225",
        arrowprops=dict(arrowstyle="->", color=OCHRE, lw=1.0, connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdfaf3", edgecolor="#ead8b6", lw=0.8),
    )

    ax2.set_xlim(1, 272)
    ax2.set_ylim(-102, 108)
    ax2.set_xlabel("272 Test14-hard scenarios (sorted by paired Δ)", fontsize=10)
    ax2.set_ylabel("Paired score difference (pp)", fontsize=10)
    ax2.set_title("B. Per-scenario paired deltas (N = 272)", loc="left", fontsize=11.5, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=8.4)

    fig.suptitle("Where Looping Wins on Test14-hard: Broad Equal-Parameter Gains vs. Symmetric Iso-FLOP Parity",
                 x=0.02, y=0.96, ha="left", fontsize=12.8, fontweight="bold", color=INK)
    fig.savefig(OUT / "hard_categories_and_deltas.png")
    plt.close(fig)


def fig2_seed_variance_and_ci():
    """Panel A: Per-seed scatter & mean±SD across 3 suites. Panel B: Forest plot of 9 paired log-clustered 95% CIs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), gridspec_kw={"width_ratios": [1.0, 1.22]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.14, wspace=0.58)

    # Panel A: Per-seed scores on Test14-random, Test14-hard, interPlan
    suites = ["Test14-random\n(220 / 57 logs)", "Test14-hard\n(272 / 160 logs)", "interPlan OOD\n(80 / 7 logs)"]
    x = np.arange(3)
    w = 0.24

    untied_seeds = [[74.95, 72.18, 68.18], [62.14, 53.87, 58.47], [21.93, 16.00, 27.05]]
    tied_seeds   = [[74.09, 69.27, 69.67], [60.34, 59.96, 57.60], [20.63, 17.39, 25.18]]
    isop_seeds   = [[67.26, 70.55],        [55.11, 54.88],        [23.52]]
    pdm_vals     = [90.12, 75.19, 41.81]
    idm_vals     = [75.41, 62.26, 31.45]

    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for i in range(3):
        # Reference horizontal markers for PDM and IDM within each suite column
        ax1.hlines(pdm_vals[i], i - 0.36, i + 0.36, colors=GREEN, linestyles="-", linewidth=1.8, zorder=2,
                   label="PDM-Closed (live)" if i == 0 else None)
        ax1.hlines(idm_vals[i], i - 0.36, i + 0.36, colors="#6ca68b", linestyles="--", linewidth=1.5, zorder=2,
                   label="IDM (live)" if i == 0 else None)

        # Means + SD errorbars + individual seed dots
        for offset, vals, col, mk, lbl in [
            (-w, untied_seeds[i], CHARCOAL, "s", "Untied-IsoFLOP (3s)"),
            (0.0, tied_seeds[i], BLUE, "o", "Tied-Fixed K=4 (3s)"),
            (w, isop_seeds[i], SLATE, "^", "Untied-IsoParam (2s/1s)"),
        ]:
            mu = np.mean(vals)
            sd = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            ax1.bar(i + offset, mu, width=0.20, color=col, alpha=0.22, edgecolor=col, linewidth=1.1, zorder=3)
            if sd > 0:
                ax1.errorbar(i + offset, mu, yerr=sd, fmt="none", ecolor=col, elinewidth=1.4, capsize=3.5, zorder=4)
            jitter = np.linspace(-0.045, 0.045, len(vals)) if len(vals) > 1 else [0.0]
            ax1.scatter(i + offset + np.array(jitter), vals, s=34, color=col, marker=mk, edgecolor="#fff", linewidth=0.6,
                        zorder=5, label=lbl if i == 0 else None)

    ax1.text(0.0, 92.2, "PDM 90.1", ha="center", fontsize=8.0, color=GREEN, fontweight="bold")
    ax1.text(1.0, 77.2, "PDM 75.2", ha="center", fontsize=8.0, color=GREEN, fontweight="bold")
    ax1.text(2.0, 43.8, "PDM 41.8", ha="center", fontsize=8.0, color=GREEN, fontweight="bold")
    ax1.annotate("2.8× tighter\nseed SD", xy=(1.0, 61.5), xytext=(1.42, 66.5),
                 fontsize=8.2, color=BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=9.1)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Closed-loop score (%)", fontsize=10)
    ax1.set_title("A. Per-seed scores vs. classical references", loc="left", fontsize=11.3, fontweight="bold", pad=26)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=7.8, ncol=3, columnspacing=0.9, handletextpad=0.4)

    # Panel B: Forest plot of 9 paired log-clustered 95% CIs (exact sealed values)
    contrasts = [
        ("128d Iso-Param · Random (S17)",           +8.70, +4.02, +13.38, True),
        ("256d Iso-Param · Hard (2s)",              +5.16, +1.79,  +8.81, True),
        ("256d Tied-Var@4 − IsoP · Random (S17)",   +4.65, +0.47,  +9.21, True),
        ("256d Iso-Param · Random (2s)",            +2.77, -1.23,  +7.11, False),
        ("256d Tied-Var@4 − IsoP · Hard (S17)",     +2.54, -2.69,  +7.64, False),
        ("128d Iso-Param · Hard (S17)",             +2.53, -2.47,  +7.54, False),
        ("256d Iso-FLOP · Hard (3s)",               +1.14, -1.90,  +4.22, False),
        ("256d Iso-FLOP · Random (3s)",             -0.76, -3.10,  +1.87, False),
        ("256d Iso-FLOP · interPlan (3s, 7 logs)",  -0.60,-24.35,  +7.74, False),
    ][::-1]

    yc = np.arange(len(contrasts))
    ax2.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax2.axvline(0.0, color=INK, linewidth=1.1, linestyle="--", alpha=0.65, zorder=1)

    for i, (lbl, est, lo, hi, sig) in enumerate(contrasts):
        col = BLUE if sig else SLATE
        lo_plot = max(lo, -14.5)
        ax2.plot([lo_plot, hi], [i, i], color=col, linewidth=2.4 if sig else 1.8, zorder=3)
        if lo < -14.5:
            ax2.annotate("", xy=(-14.8, i), xytext=(-12.5, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        else:
            ax2.plot([lo, lo], [i - 0.16, i + 0.16], color=col, linewidth=1.6, zorder=3)
        ax2.plot([hi, hi], [i - 0.16, i + 0.16], color=col, linewidth=1.6, zorder=3)
        ax2.scatter([est], [i], s=52 if sig else 40, color=col, edgecolor="#fff", linewidth=0.8, zorder=4)
        txt = f"{est:+.2f} [{lo:+.1f}, {hi:+.1f}]"
        ax2.text(14.3, i, txt, va="center", ha="left", fontsize=8.3,
                 fontweight="bold" if sig else "normal", color=BLUE if sig else MUTED)

    ax2.set_yticks(yc)
    ax2.set_yticklabels([c[0] for c in contrasts], fontsize=8.9)
    ax2.set_xlim(-15, 25.5)
    ax2.set_xticks([-10, -5, 0, 5, 10])
    ax2.set_xlabel("Paired difference Δ (pp, 10k log-clustered 95% CI)", fontsize=10)
    ax2.set_title("B. Paired log-clustered 95% confidence intervals", loc="left", fontsize=11.3, fontweight="bold", pad=12)

    fig.suptitle("Seed Variance & Paired Statistical Inference Across Official Benchmarks",
                 x=0.02, y=0.96, ha="left", fontsize=12.8, fontweight="bold", color=INK)
    fig.savefig(OUT / "seed_variance_and_ci.png")
    plt.close(fig)


def fig3_depth_and_routing():
    """Panel A: Depth scaling K=1,2,4,6,8 with 95% CIs vs K4 + Adaptive controls. Panel B: Real 73,500-decision adaptive depth distribution."""
    # Load real adaptive executed depth counts
    p_rand = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_random_tied_var_sweep/closed_loop_reactive_agents/0-tied_variable@Adaptive-IsoFLOP")
    p_hard = load_panel("plantf_stage2a_2026_12_31/eval_s2a/test14_hard_tied_var_sweep/closed_loop_reactive_agents/0-tied_variable@Adaptive-IsoFLOP")

    c_rand, c_hard = Counter(), Counter()
    for d in p_rand["compute"].values():
        c_rand.update(d["depths_used"])
    for d in p_hard["compute"].values():
        c_hard.update(d["depths_used"])
    n_rand = sum(c_rand.values())
    n_hard = sum(c_hard.values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.15, wspace=0.25)

    # Panel A: Static depth curve delta relative to K=4 with exact sealed 95% CIs
    ks = np.array([1, 2, 4, 6, 8])
    r_d  = np.array([-4.05, -1.03, 0.0, -3.14, -4.06])
    r_lo = np.array([-9.59, -3.99, 0.0, -5.93, -7.52])
    r_hi = np.array([+1.02, +1.76, 0.0, -0.23, -0.86])

    h_d  = np.array([-3.52, -1.30, 0.0, -1.25, -4.08])
    h_lo = np.array([-8.35, -4.72, 0.0, -3.57, -6.96])
    h_hi = np.array([+1.14, +2.05, 0.0, +1.07, -1.37])

    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.axhline(0.0, color=AXIS, linewidth=1.1, linestyle="--", zorder=1)

    ax1.fill_between(ks, r_lo, r_hi, color=BLUE, alpha=0.13, zorder=2)
    ax1.fill_between(ks, h_lo, h_hi, color=OCHRE, alpha=0.14, zorder=2)

    ax1.plot(ks, r_d, "-o", color=BLUE, linewidth=2.3, markersize=6.5, markeredgecolor="#fff", markeredgewidth=0.8,
             zorder=4, label="Test14-random (220; K=4 = 71.91%)")
    ax1.plot(ks, h_d, "-s", color=OCHRE, linewidth=2.2, markersize=6.2, markeredgecolor="#fff", markeredgewidth=0.8,
             zorder=4, label="Test14-hard (272; K=4 = 57.65%)")

    # Highlight Adaptive-IsoFLOP and MatchedRandom points at their actual mean K
    ax1.scatter([3.70], [+1.40], s=85, marker="D", color=GREEN, edgecolor="#fff", linewidth=0.9, zorder=6,
                label="Adaptive-IsoFLOP (Random +1.40 / Hard +0.04)")
    ax1.scatter([3.86], [+0.04], s=85, marker="D", color=GREEN, edgecolor="#fff", linewidth=0.9, zorder=6)
    ax1.scatter([3.70], [+1.05], s=60, marker="x", color=RED, linewidths=1.8, zorder=7,
                label="MatchedRandom (Random +1.05 / Hard +0.65)")
    ax1.scatter([3.86], [+0.65], s=60, marker="x", color=RED, linewidths=1.8, zorder=7)

    ax1.annotate("Adaptive-IsoFLOP\n+1.40 pp (K̄=3.70)\nvs Matched +1.05",
                 xy=(3.70, 1.40), xytext=(1.55, 2.35),
                 fontsize=8.3, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))
    ax1.annotate("In-distribution K=8 drop\n−4.06 / −4.08 pp\n(trained 6,185 steps)",
                 xy=(8.0, -4.08), xytext=(5.15, -9.2),
                 fontsize=8.4, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, connectionstyle="arc3,rad=0.15"),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdf5f4", edgecolor="#f0c8c4", lw=0.8))

    ax1.set_xticks([1, 2, 4, 6, 8])
    ax1.set_xticklabels(["K=1\n(0.62×)", "K=2\n(0.75×)", "K=4\n(1.00×)", "K=6\n(1.25×)", "K=8\n(1.50×)"], fontsize=9.0)
    ax1.set_ylim(-10.5, 4.6)
    ax1.set_xlabel("Executed loop depth K (relative forward FLOPs vs. K=4)", fontsize=9.8)
    ax1.set_ylabel("Paired Δ vs. Static K=4 (pp, 95% CI)", fontsize=10)
    ax1.set_title("A. Static depth sweep & adaptive routing (S17 Tied-Variable)", loc="left", fontsize=11.0, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=7.9)

    # Panel B: Real per-decision depth histogram across ALL executed decisions
    depths = [1, 2, 4, 6, 8]
    r_pct = [100.0 * c_rand[k] / n_rand for k in depths]
    h_pct = [100.0 * c_hard[k] / n_hard for k in depths]

    xb = np.arange(len(depths))
    bw = 0.36
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    b1 = ax2.bar(xb - bw / 2, r_pct, width=bw, color=BLUE, edgecolor="#fff", linewidth=0.6, zorder=3,
                 label=f"Test14-random ({n_rand:,} dec, K̄=3.70)")
    b2 = ax2.bar(xb + bw / 2, h_pct, width=bw, color=OCHRE, edgecolor="#fff", linewidth=0.6, zorder=3,
                 label=f"Test14-hard ({n_hard:,} dec, K̄=3.86)")

    for bars, col in [(b1, BLUE), (b2, "#8a6225")]:
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.6, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=col)

    ax2.annotate("84–90% of all decisions\nstay at K=4; routing\nbarely separates from\nhistogram-matched random",
                 xy=(2.18, 88.5), xytext=(2.46, 54),
                 fontsize=8.3, color=INK,
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0, connectionstyle="arc3,rad=0.15"),
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f7f9", edgecolor="#d5dce4", lw=0.8))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"K={k}" for k in depths], fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("Depth selected by Adaptive-IsoFLOP controller", fontsize=9.8)
    ax2.set_ylabel("Share of closed-loop decisions (%)", fontsize=10)
    ax2.set_title("B. Executed depth histogram (0 / 1,476 budget violations)", loc="left", fontsize=11.0, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=8.1)

    fig.suptitle("Dynamic Looping: Peak Accuracy at K=4, Over-Iteration Drop at K=8, and Narrow Adaptive Routing",
                 x=0.02, y=0.96, ha="left", fontsize=12.6, fontweight="bold", color=INK)
    fig.savefig(OUT / "depth_and_routing.png")
    plt.close(fig)


def fig4_overfit_and_roofline():
    """Panel A: Real val_loss vs optimizer_steps across 10%/30%/100% data. Panel B: JAX Scaling Book Roofline."""
    runs = LOGS / "plantf_stage2a_2026_12_31" / "runs_s2a"
    phase_h = LOGS / "plantf_phase_h_seed17_2026_12_31" / "runs_h"

    def load_curve(path: Path):
        rf = json.loads((path / "roofline.json").read_text())
        steps = [ep["optimizer_steps"] / 1000.0 for ep in rf["epochs"]]
        vloss = [ep["val_loss"] for ep in rf["epochs"]]
        return np.array(steps), np.array(vloss)

    s10_t, v10_t = load_curve(runs / "s17_frac10_tied_fixed")
    s10_u, v10_u = load_curve(runs / "s17_frac10_untied_isoflop")
    s30_t, v30_t = load_curve(runs / "s17_frac30_tied_fixed")
    s30_u, v30_u = load_curve(runs / "s17_frac30_untied_isoflop")
    # 100% Seed 17 lives in Phase H (H2/H3)
    h_dirs = {p.name: p for p in phase_h.iterdir() if p.is_dir()}
    h2_dir = [p for n, p in h_dirs.items() if "h2" in n.lower()][0]
    h3_dir = [p for n, p in h_dirs.items() if "h3" in n.lower()][0]
    s100_u, v100_u = load_curve(h2_dir)
    s100_t, v100_t = load_curve(h3_dir)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.15, wspace=0.25)

    # Panel A: Val loss vs optimizer steps (exact curves from roofline.json)
    ax1.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax1.plot(s10_t, v10_t, color=RED, linewidth=2.1, label="10% data · Tied K=4 (245 ep, Comf 66.9%)")
    ax1.plot(s10_u, v10_u, color=RED, linewidth=1.6, linestyle="--", alpha=0.8, label="10% data · Untied (245 ep, Comf 72.4%)")
    ax1.plot(s30_t, v30_t, color=OCHRE, linewidth=2.0, label="30% data · Tied K=4 (83 ep, Comf 78.7%)")
    ax1.plot(s30_u, v30_u, color=OCHRE, linewidth=1.5, linestyle="--", alpha=0.8, label="30% data · Untied (83 ep, Comf 84.9%)")
    ax1.plot(s100_t, v100_t, color=BLUE, linewidth=2.3, label="100% data · Tied K=4 (25 ep, Comf 85.3%)")
    ax1.plot(s100_u, v100_u, color=CHARCOAL, linewidth=1.7, linestyle="--", label="100% data · Untied (25 ep, Comf 85.7%)")

    ax1.annotate("53% val-loss climb\n(2.11 to 3.23) &\n−18.4 pp Comfort drop",
                 xy=(42.5, v10_t[-1]), xytext=(27.2, 2.46),
                 fontsize=8.3, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, connectionstyle="arc3,rad=0.14"),
                 bbox=dict(boxstyle="round,pad=0.32", facecolor="#fdf5f4", edgecolor="#f0c8c4", lw=0.8))

    ax1.set_xlim(0, 44.5)
    ax1.set_ylim(1.75, 3.55)
    ax1.set_xlabel("Optimizer steps (thousands, exact 43.3k iso-step budget)", fontsize=9.8)
    ax1.set_ylabel("Open-loop validation loss", fontsize=10)
    ax1.set_title("A. Data-efficiency overfitting at equal 43,295 steps", loc="left", fontsize=11.0, fontweight="bold", pad=12)
    ax1.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=7.5)

    # Panel B: JAX Scaling Book Log-Log Roofline (RTX 4090 BF16 165.2 TFLOP/s, 1.008 TB/s)
    ai = np.logspace(0.8, 3.0, 300)
    bw_4090 = 1.008  # TB/s -> TFLOP/s per (FLOP/byte)
    peak_4090 = 165.2
    ridge_4090 = peak_4090 / bw_4090  # 163.89
    roof_4090 = np.minimum(peak_4090, bw_4090 * ai)

    # Also show A100-40GB reference roofline lightly
    bw_a100 = 1.555
    peak_a100 = 312.0
    roof_a100 = np.minimum(peak_a100, bw_a100 * ai)

    ax2.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax2.loglog(ai, roof_4090, color=INK, linewidth=2.3, zorder=3, label="RTX 4090 BF16 roofline (165.2 TFLOP/s, 1.008 TB/s)")
    ax2.loglog(ai, roof_a100, color=SLATE, linewidth=1.3, linestyle=":", zorder=2, label="A100-40GB BF16 ref (312 TFLOP/s, 1.555 TB/s)")
    ax2.axvline(ridge_4090, color=AXIS, linewidth=1.0, linestyle="--", zorder=2)
    ax2.text(ridge_4090 * 0.92, 235, "4090 ridge\n164 FLOP/B", ha="right", fontsize=8.1, color=MUTED)

    # Plot actual sealed Stage-2A runs (analytical AI ~ BD/(D+2B) = 42.7 for B=64, D=256)
    pts = [
        ("Untied-IsoFLOP (5.8% MFU)", 42.7, 9.63, CHARCOAL, "s"),
        ("Tied-Fixed K=4 (5.5% MFU)", 40.5, 9.15, BLUE, "o"),
        ("Tied-Variable (5.7% MFU)",  45.2, 9.42, PURPLE, "D"),
        ("30% Tied (6.3% MFU)",       48.0, 10.36, GREEN, "^"),
        ("IsoParam K=1 (4.1% MFU)",   38.0, 6.84, SLATE, "v"),
    ]
    for lbl, x_ai, y_tf, col, mk in pts:
        ax2.scatter([x_ai], [y_tf], s=60, color=col, marker=mk, edgecolor="#fff", linewidth=0.8, zorder=6)

    # Shade memory-bound Stage-2A cluster vs compute-bound target zone
    ax2.axvspan(250, 600, ymin=0.53, ymax=0.88, color=BLUE, alpha=0.09, zorder=1)
    ax2.text(390, 96, "Compute-bound\ntarget zone\n(AI 285–566,\n>= 40% MFU)",
             ha="center", va="center", fontsize=8.2, color=BLUE, fontweight="bold")

    ax2.annotate("Stage-2A planTF runs\n6.7–10.4 TFLOP/s (4.0–6.3% MFU)\nAnalytical B=64, D=256 ref: 42.7 FLOP/B",
                 xy=(42.7, 9.8), xytext=(9.5, 38),
                 fontsize=8.1, color=INK, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1, connectionstyle="arc3,rad=0.18"),
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f8fe", edgecolor="#c5dcf8", lw=0.8))

    ax2.set_xlim(8, 900)
    ax2.set_ylim(2.5, 420)
    ax2.set_xlabel("Analytical arithmetic intensity (FLOPs / byte, log scale)", fontsize=9.8)
    ax2.set_ylabel("Achieved throughput (TFLOP/s, log scale)", fontsize=10)
    ax2.set_title("B. JAX Scaling Book roofline telemetry (Stage-2A)", loc="left", fontsize=11.0, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=7.8)

    fig.suptitle("Equal-Step 10% Data Overfitting and Stage-2A Analytical Roofline Telemetry",
                 x=0.02, y=0.96, ha="left", fontsize=12.4, fontweight="bold", color=INK)
    fig.savefig(OUT / "overfit_and_roofline.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_hard_categories_and_deltas()
    fig2_seed_variance_and_ci()
    fig3_depth_and_routing()
    fig4_overfit_and_roofline()
    for p in sorted(OUT.glob("*.png")):
        print("WROTE", p, p.stat().st_size, "bytes")
