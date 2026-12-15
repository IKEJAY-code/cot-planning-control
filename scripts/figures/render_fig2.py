#!/usr/bin/env python3
"""Figure 2 (v10 — Zero-Dumbbell, Zero-Redundancy 6-Panel Asymmetric Nature Bento):
Removes BOTH redundant dumbbells (old b and f) and elevates the frozen Signal-Strength x
Decision-Sensitivity iso-influence plane directly into Panel c!

Top row (asymmetric 24% / 33% / 27%):
  a: Classic Stage-1 Stay Probabilities (No-CoT vs CoT)
  b: 400-Session 2D KDE Behavioural Landscape (CoT vs No-CoT + 4 family centroids)
  c: Signal Strength vs Decision Sensitivity (advice_strength x advice_weighted_gain)
     with iso-influence hyperbolas — visually proves MBr & MFr have identical signal
     strength (0.255 vs 0.255) while MFr gets 6.3x higher sensitivity (6.65 vs 1.05)!

Bottom row (asymmetric 26% / 38% / 22%):
  d: 400-Session Ternary Strategy Simplex (0 / 400 above 50%)
  e: 400-Session Micro-Barcode Strategy Composition Atlas (200 CoT vs 200 No-CoT)
  f: Held-Out Choice-Likelihood Gain from Adding Planning (ΔCVLL %)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_v6 import (
    apply_v6_style,
    panel_letter,
    PLUM,
    PLUM_LIGHT,
    PLUM_PALE,
    ROSE,
    SLATE,
    SAND,
    GREY_FILL,
    GREY_MID,
    INK,
    INK_MID,
    MODEL_COMPACT,
)

from _paths import OUT_DIR, REPO_ROOT as ROOT, SOURCE_DATA_DIR
DATA_DIR = SOURCE_DATA_DIR / "nmi_figures/fig2_model_v2_dominance_20260902"
OUT_PDF = OUT_DIR / "Figure2.pdf"
OUT_SVG = OUT_DIR / "Figure2.svg"
OUT_PNG = OUT_DIR / "Figure2.png"

FAM_COLS = {
    "qwen3_14b":      "#4A7298",
    "gemma4_12b":     "#C9734E",
    "glm47_flash":    "#4E8A74",
    "qwen35_35b_a3b": "#6D3B7A",
}
STRAT_COLS = {"mbr": PLUM, "mfr": ROSE, "mfc": SLATE, "mbc": SAND}
STRAT_SHORT = {"mbr": "Planning", "mfr": "Recent outc.", "mfc": "Action rep.", "mbc": "State hist."}


def ternary_xy(p_hab: np.ndarray, p_mfr: np.ndarray, p_plan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.sqrt(3.0) / 2.0
    return p_mfr + 0.5 * p_plan, h * p_plan


def main() -> None:
    apply_v6_style()
    mpl.rcParams.update({
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.58,
        "ytick.major.width": 0.58,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
    })

    stay_sum = pd.read_csv(DATA_DIR / "figure2v2_stay_summary.csv")
    stay_met = pd.read_csv(DATA_DIR / "figure2v2_stay_metrics.csv")
    dec_sess = pd.read_csv(DATA_DIR / "figure2v2_decomposition_session.csv")
    plan_sum = pd.read_csv(DATA_DIR / "figure2v2_planning_summary.csv")

    fig = plt.figure(figsize=(7.65, 6.15), dpi=300)

    # ── Hand-Crafted 6-Panel Asymmetric Bento Coordinates (ZERO Dumbbells!) ─
    # Top row: a (23.5% stay) + b (31.5% 2D KDE) + c (26.5% Signal x Sensitivity)
    ax_a  = fig.add_axes([0.068, 0.595, 0.232, 0.320])
    ax_b  = fig.add_axes([0.372, 0.595, 0.295, 0.320])
    ax_c  = fig.add_axes([0.742, 0.595, 0.238, 0.320])

    # Bottom row: d (26.5% Ternary Simplex) + e1/e2 (37.5% 400-sess Barcode) + f (20.5% ΔCVLL)
    ax_d  = fig.add_axes([0.008, 0.082, 0.268, 0.388])
    ax_e1 = fig.add_axes([0.335, 0.282, 0.365, 0.172])
    ax_e2 = fig.add_axes([0.335, 0.092, 0.365, 0.172])
    ax_f  = fig.add_axes([0.780, 0.095, 0.200, 0.355])

    panel_letter(fig, 0.008, 0.945, "a")
    panel_letter(fig, 0.315, 0.945, "b")
    panel_letter(fig, 0.682, 0.945, "c")
    panel_letter(fig, 0.008, 0.498, "d")
    panel_letter(fig, 0.292, 0.498, "e")
    panel_letter(fig, 0.720, 0.498, "f")

    # =========================================================================
    # PANEL a: Classic Stage-1 Stay Probabilities
    # =========================================================================
    eq_s = stay_sum[stay_sum["scope"] == "equal_model"]
    order = ["common_reward", "rare_reward", "common_omission", "rare_omission"]
    x_pos = np.array([0.0, 0.95, 2.15, 3.10])
    w = 0.36
    for cond, dx, col, lbl in [("nocot", -w / 2, GREY_FILL, "No-CoT"), ("cot", +w / 2, PLUM, "CoT")]:
        vals, lo, hi = [], [], []
        for tt in order:
            r = eq_s[(eq_s["condition"] == cond) & (eq_s["previous_trial_type"] == tt)].iloc[0]
            v = r["estimate"] * 100.0
            vals.append(v); lo.append(v - r["ci_lower"] * 100.0); hi.append(r["ci_upper"] * 100.0 - v)
        ax_a.bar(x_pos + dx, vals, width=w * 0.90, color=col, edgecolor="none", label=lbl, zorder=2)
        ax_a.errorbar(x_pos + dx, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=0, zorder=3)

    ax_a.set_xlim(-0.55, 3.65); ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(["Com", "Rare", "Com", "Rare"], fontsize=7.1)
    ax_a.text(0.475, -0.17, "Rewarded", transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=7.3, color=INK)
    ax_a.text(2.625, -0.17, "Unrewarded", transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=7.3, color=INK)
    ax_a.set_ylim(0, 96); ax_a.set_yticks([0, 25, 50, 75]); ax_a.set_yticklabels(["0%", "25%", "50%", "75%"], fontsize=7.2)
    ax_a.set_ylabel("Stay probability", fontsize=8.0)
    ax_a.legend(loc="upper right", bbox_to_anchor=(1.03, 1.07), ncol=2, handlelength=0.85, columnspacing=0.6, fontsize=7.1)

    # =========================================================================
    # PANEL b: 400-Session 2D KDE Behavioural Landscape (+ 4 Family Centroids!)
    # =========================================================================
    cmap_grey = LinearSegmentedColormap.from_list(
        "binz_grey", [(0.62, 0.65, 0.70, 0.0), (0.62, 0.65, 0.70, 0.24), (0.50, 0.54, 0.60, 0.55), (0.38, 0.41, 0.47, 0.82)]
    )
    cmap_plum = LinearSegmentedColormap.from_list(
        "binz_plum", [(0.41, 0.23, 0.46, 0.0), (0.56, 0.33, 0.58, 0.26), (0.45, 0.23, 0.50, 0.58), (0.30, 0.14, 0.35, 0.88)]
    )
    ax_b.axhline(0.0, color="#D8DCE2", lw=0.65, ls="--", zorder=1)
    ax_b.axvline(0.0, color="#D8DCE2", lw=0.65, ls="--", zorder=1)
    ax_b.plot([-0.14, 0.48], [-0.14, 0.48], color="#D8DCE2", lw=0.75, ls=":", zorder=1)

    gx, gy = np.mgrid[-0.14:0.50:150j, -0.14:0.32:150j]
    grid_pos = np.vstack([gx.ravel(), gy.ravel()])
    for cond, cmap, zo in [("nocot", cmap_grey, 2), ("cot", cmap_plum, 4)]:
        sub = stay_met[stay_met["condition"] == cond]
        zz = gaussian_kde(np.vstack([sub["reward_main_effect"], sub["reward_transition_interaction"]]), bw_method=0.45)(grid_pos)
        zz = zz.reshape(gx.shape) / zz.max()
        ax_b.contourf(gx, gy, zz, levels=np.linspace(0.14, 1.0, 7), cmap=cmap, antialiased=True, zorder=zo)

    # Overlay 4 labeled CoT family centroids inside the cloud
    lbl_b = {
        "qwen35_35b_a3b": ("Q3.5",  0.00,  0.032, "center"),
        "gemma4_12b":     ("G4",    0.025, 0.000, "left"),
        "qwen3_14b":      ("Q3",    0.00,  0.028, "center"),
        "glm47_flash":    ("GLM",  -0.02, -0.032, "center"),
    }
    for mk, (stxt, dx, dy, ha) in lbl_b.items():
        sub_m = stay_met[(stay_met["model_id"] == mk) & (stay_met["condition"] == "cot")]
        cx, cy = sub_m["reward_main_effect"].mean(), sub_m["reward_transition_interaction"].mean()
        ax_b.scatter(cx, cy, s=22, facecolor=FAM_COLS[mk], edgecolor="white", lw=0.65, zorder=7)
        ax_b.text(cx + dx, cy + dy, stxt, fontsize=6.5, fontweight="bold",
                  color="white" if mk in ("qwen3_14b", "qwen35_35b_a3b") else FAM_COLS[mk],
                  ha=ha, va="center", zorder=8)

    leg_b = [
        plt.Line2D([0], [0], marker="o", color="none", mfc=PLUM, mec="none", ms=4.5, label="CoT"),
        plt.Line2D([0], [0], marker="o", color="none", mfc=GREY_MID, mec="none", ms=4.5, label="No-CoT"),
    ]
    ax_b.legend(handles=leg_b, loc="upper right", bbox_to_anchor=(1.02, 1.07), ncol=2, handletextpad=0.2, columnspacing=0.6, fontsize=7.1)
    ax_b.set_xlim(-0.14, 0.50); ax_b.set_xticks([0.0, 0.2, 0.4])
    ax_b.set_ylim(-0.14, 0.32); ax_b.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax_b.tick_params(labelsize=7.1)
    ax_b.set_xlabel("Reward effect (stay prob.)", fontsize=7.8)
    ax_b.set_ylabel("Planning interaction", fontsize=7.8)

    # =========================================================================
    # PANEL c (NEW!): Signal Strength x Decision Sensitivity Iso-Influence Plane
    #                 Directly reveals WHY MFr beats MBr 6.6x (same signal, 6.3x sensitivity!)
    # =========================================================================
    # Subtle iso-influence hyperbolas: x * y = C (constant realized influence!)
    x_hyp = np.linspace(0.06, 0.68, 200)
    for C, lx_h, ly_off in [(0.25, 0.115, 0.16), (0.75, 0.125, 0.14), (1.75, 0.64, 0.14)]:
        y_hyp = C / x_hyp
        ax_c.plot(x_hyp, y_hyp, color="#E6E9EF", lw=0.75, ls="--", zorder=1)
        ax_c.text(lx_h, C / lx_h + ly_off, f"{C:.2f}", fontsize=6.0, color="#9CA3AF",
                  ha="left" if lx_h < 0.3 else "right", va="bottom")

    # Plot equal-model means (open = No-CoT, filled = CoT) + crisp directional arrow for each strategy!
    c_lbl_offsets = {
        "mfr": ( 0.032,  0.15, "left"),
        "mfc": (-0.015,  0.60, "right"),
        "mbr": ( 0.026,  0.02, "left"),
        "mbc": ( 0.032, -0.34, "left"),
    }
    for sk in ["mfr", "mfc", "mbr", "mbc"]:
        col = STRAT_COLS[sk]
        sub0 = dec_sess[(dec_sess["condition"] == "nocot") & (dec_sess["controller_id"] == sk)]
        sub1 = dec_sess[(dec_sess["condition"] == "cot")   & (dec_sess["controller_id"] == sk)]
        # Equal-model session means
        x0, y0 = sub0.groupby("model_id")["advice_strength"].mean().mean(), sub0.groupby("model_id")["advice_weighted_gain"].mean().mean()
        x1, y1 = sub1.groupby("model_id")["advice_strength"].mean().mean(), sub1.groupby("model_id")["advice_weighted_gain"].mean().mean()

        # Subtle individual CoT family scatter dots behind centroid
        fx1 = sub1.groupby("model_id")["advice_strength"].mean().values
        fy1 = sub1.groupby("model_id")["advice_weighted_gain"].mean().values
        ax_c.scatter(fx1, fy1, s=10, color=col, alpha=0.35, edgecolor="none", zorder=3)

        # Clean arrow from No-CoT (open) -> CoT (filled)
        ax_c.annotate("", xy=(x1, y1), xytext=(x0, y0),
                      arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.13", color=col, lw=1.05, alpha=0.75, shrinkA=3.5, shrinkB=4),
                      zorder=4)
        ax_c.scatter(x0, y0, s=22, facecolor="white", edgecolor=col, lw=1.0, zorder=5)
        ax_c.scatter(x1, y1, s=34, facecolor=col, edgecolor="white", lw=0.65, zorder=6)

        dx, dy, ha = c_lbl_offsets[sk]
        ax_c.text(x1 + dx, y1 + dy, STRAT_SHORT[sk], fontsize=6.7,
                  fontweight="bold" if sk in ("mbr", "mfr") else "normal",
                  color=col, ha=ha, va="center", zorder=7)

    # Vertical dotted line showing MBr and MFr sit at the EXACT same signal strength (~0.255)!
    ax_c.plot([0.255, 0.255], [1.05, 6.65], color="#D1D5DB", lw=0.7, ls=":", zorder=2)
    ax_c.text(0.272, 3.85, "6.3×", fontsize=6.8, fontweight="bold", color=INK_MID, ha="left", va="center")

    leg_c = [
        plt.Line2D([0], [0], marker="o", color="none", mfc="white", mec=INK_MID, mew=0.9, ms=4.2, label="No-CoT"),
        plt.Line2D([0], [0], marker="o", color="none", mfc=INK_MID, mec="white", ms=4.5, label="CoT"),
    ]
    ax_c.legend(handles=leg_c, loc="upper right", bbox_to_anchor=(1.03, 1.07), ncol=2, handletextpad=0.15, columnspacing=0.55, fontsize=6.8)

    ax_c.set_xlim(0.08, 0.66); ax_c.set_xticks([0.2, 0.4, 0.6])
    ax_c.set_ylim(0.0, 8.2); ax_c.set_yticks([0, 2, 4, 6, 8])
    ax_c.tick_params(labelsize=7.1)
    ax_c.set_xlabel("Signal strength (|advice|)", fontsize=7.7)
    ax_c.set_ylabel("Decision sensitivity (|β|)", fontsize=7.7)

    # =========================================================================
    # PANEL d: 400-Session Ternary Strategy Simplex (0 / 400!)
    # =========================================================================
    h_tri = np.sqrt(3.0) / 2.0
    ax_d.set_xlim(-0.12, 1.12); ax_d.set_ylim(-0.14, h_tri + 0.13)
    ax_d.set_aspect("equal"); ax_d.axis("off")

    top_x, top_y = ternary_xy(np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.5, 0.0]), np.array([0.5, 0.5, 1.0]))
    ax_d.add_patch(patches.Polygon(np.column_stack([top_x, top_y]), closed=True, facecolor=PLUM_PALE, edgecolor="none", alpha=0.55, zorder=1))

    for frac in (0.25, 0.50, 0.75):
        x_l, y_l = ternary_xy(np.array([1.0 - frac, 0.0]), np.array([0.0, 1.0 - frac]), np.array([frac, frac]))
        ax_d.plot(x_l, y_l, color="#DCE0E7" if frac != 0.50 else PLUM_LIGHT, lw=0.5 if frac != 0.50 else 0.7,
                  ls="--" if frac == 0.50 else "-", alpha=0.8, zorder=2)
        x_r, y_r = ternary_xy(np.array([1.0 - frac, 0.0]), np.array([frac, frac]), np.array([0.0, 1.0 - frac]))
        ax_d.plot(x_r, y_r, color="#E4E7EC", lw=0.45, zorder=2)
        x_h, y_h = ternary_xy(np.array([frac, frac]), np.array([1.0 - frac, 0.0]), np.array([0.0, 1.0 - frac]))
        ax_d.plot(x_h, y_h, color="#E4E7EC", lw=0.45, zorder=2)

    ax_d.add_patch(patches.Polygon(np.array([[0.0, 0.0], [1.0, 0.0], [0.5, h_tri]]), closed=True, facecolor="none", edgecolor=INK, lw=0.85, zorder=5))

    piv = dec_sess.pivot_table(index=["model_id", "condition", "global_session_index"],
                               columns="controller_id", values="realized_influence").reset_index()
    tot = piv[["mbr", "mfr", "mfc", "mbc"]].sum(axis=1)
    for col_k in ["mbr", "mfr", "mfc", "mbc"]:
        piv[f"p_{col_k}"] = piv[col_k] / tot
    piv["p_hab"] = piv["p_mfc"] + piv["p_mbc"]

    centroids = {}
    for cond, col, zo in [("nocot", GREY_MID, 3), ("cot", PLUM, 4)]:
        sub = piv[piv["condition"] == cond]
        xs, ys = ternary_xy(sub["p_hab"].values, sub["p_mfr"].values, sub["p_mbr"].values)
        ax_d.scatter(xs, ys, s=8, color=col, alpha=0.35 if cond == "nocot" else 0.44, edgecolors="none", zorder=zo)
        centroids[cond] = (xs.mean(), ys.mean())

    c0, c1 = centroids["nocot"], centroids["cot"]
    ax_d.annotate("", xy=c1, xytext=c0,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.16", color=INK, lw=1.25, shrinkA=4, shrinkB=4), zorder=7)
    ax_d.scatter([c0[0]], [c0[1]], s=34, facecolors="white", edgecolors=INK, linewidths=1.1, zorder=8)
    ax_d.scatter([c1[0]], [c1[1]], s=40, facecolors=PLUM, edgecolors="white", linewidths=0.85, zorder=9)

    ax_d.text(0.50, h_tri + 0.045, "Planning", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PLUM)
    ax_d.text(-0.02, -0.05, "Habits", ha="left", va="top", fontsize=7.3, fontweight="bold", color=SLATE)
    ax_d.text(1.02, -0.05, "Recent-outc.", ha="right", va="top", fontsize=7.3, fontweight="bold", color=ROSE)
    ax_d.text(0.50, h_tri * 0.66, "0 / 400", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PLUM, zorder=6)
    ax_d.text(0.21, h_tri * 0.50 + 0.015, "50%", ha="right", va="center", fontsize=6.0, color=PLUM, zorder=6)

    # =========================================================================
    # PANEL e: 400-Session Strategy Composition Barcode Atlas (200 CoT vs 200 No-CoT)
    # =========================================================================
    fam_seq = ["qwen3_14b", "gemma4_12b", "glm47_flash", "qwen35_35b_a3b"]
    stack_order = ["mbr", "mfr", "mfc", "mbc"]
    stack_lbls  = ["Plan", "Recent outc.", "Action rep.", "State hist."]

    for ax_bar, cond, ylbl, show_top in [
        (ax_e1, "cot",   "CoT\n(200)",    True),
        (ax_e2, "nocot", "No-CoT\n(200)", False),
    ]:
        blocks, cursor, gap_w = [], 0, 5
        for mk in fam_seq:
            sub = piv[(piv["condition"] == cond) & (piv["model_id"] == mk)].sort_values("p_mbr", ascending=False)
            n = len(sub)
            x_idx = np.arange(cursor, cursor + n)
            bottom = np.zeros(n)
            for sk in stack_order:
                vals = sub[f"p_{sk}"].values * 100.0
                ax_bar.bar(x_idx, vals, bottom=bottom, width=1.02, color=STRAT_COLS[sk], lw=0, zorder=2)
                bottom += vals
            blocks.append((mk, cursor, cursor + n - 1))
            cursor += n + gap_w

        ax_bar.axhline(50, color="white", ls="--", lw=0.65, alpha=0.85, zorder=4)
        ax_bar.set_xlim(-2, cursor - gap_w + 1); ax_bar.set_ylim(0, 100)
        ax_bar.set_yticks([0, 50, 100]); ax_bar.set_yticklabels(["0%", "50%", "100%"], fontsize=6.6)
        ax_bar.set_ylabel(ylbl, fontsize=7.2, fontweight="bold", color=PLUM if cond == "cot" else GREY_MID, labelpad=3)
        ax_bar.spines["top"].set_visible(False); ax_bar.spines["right"].set_visible(False)
        if show_top:
            ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
            ax_bar.spines["bottom"].set_visible(False)
            e_handles = [patches.Patch(facecolor=STRAT_COLS[sk], edgecolor="none", label=lb)
                         for sk, lb in zip(stack_order, stack_lbls)]
            ax_bar.legend(handles=e_handles, loc="lower left", bbox_to_anchor=(-0.02, 1.06),
                          ncol=4, columnspacing=0.65, handlelength=0.75, handletextpad=0.3, fontsize=6.6)
        else:
            ax_bar.set_xticks([(b[1] + b[2]) / 2.0 for b in blocks])
            ax_bar.set_xticklabels(["Q3-14B", "G4-12B", "GLM-4.7", "Q3.5-35B"], fontsize=7.0)
            ax_bar.tick_params(axis="x", length=0, pad=3)

    # =========================================================================
    # PANEL f: Held-Out Choice-Likelihood Gain from Adding Planning (ΔCVLL %)
    # =========================================================================
    rows_f = ["equal_model", "qwen35_35b_a3b", "gemma4_12b", "glm47_flash", "qwen3_14b"]
    y_f = np.arange(len(rows_f))[::-1]
    bh = 0.34
    ax_f.axvline(0.0, color=INK, lw=0.7, ls="--", zorder=1)

    for cond, dy, col, lbl in [("cot", +bh / 2, PLUM, "CoT"), ("nocot", -bh / 2, ROSE, "No-CoT")]:
        vals, lo, hi = [], [], []
        for mk in rows_f:
            r = plan_sum[(plan_sum["model_id"] == mk) & (plan_sum["condition"] == cond)].iloc[0]
            v = (np.exp(r["estimate"]) - 1.0) * 100.0
            v_lo = (np.exp(r["ci_lower"]) - 1.0) * 100.0
            v_hi = (np.exp(r["ci_upper"]) - 1.0) * 100.0
            vals.append(v); lo.append(max(0.0, v - v_lo)); hi.append(max(0.0, v_hi - v))
        ax_f.barh(y_f + dy, vals, height=bh * 0.90, color=col, edgecolor="none", label=lbl, zorder=2)
        ax_f.errorbar(vals, y_f + dy, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.75, capsize=0, zorder=3)

    ax_f.set_yticks(y_f)
    ax_f.set_yticklabels(["Overall" if m == "equal_model" else MODEL_COMPACT[m] for m in rows_f], fontsize=7.1)
    ax_f.get_yticklabels()[0].set_fontweight("bold")
    ax_f.set_xlim(-0.32, 1.25); ax_f.set_xticks([0.0, 0.4, 0.8, 1.2]); ax_f.set_xticklabels(["0%", "0.4%", "0.8%", "1.2%"], fontsize=7.0)
    ax_f.set_xlabel("Choice likelihood gain", fontsize=7.6, labelpad=2.5)
    ax_f.legend(loc="lower right", bbox_to_anchor=(1.03, 0.02), ncol=1, handlelength=0.85, fontsize=6.8)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
