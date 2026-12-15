#!/usr/bin/env python3
"""Figure 3 (v10 — Zero-Dumbbell, Exact 90%-100% Final-Verdict Kink Alignment):
Upgrades Figure3_v9 per exact visual audit:
  - Panel a: moves the vertical guide and shaded window precisely to 90%-100%
    ("Final verdict") right at the true empirical elbow (92.5%)!
  - Panel c bottom: replaces the dumbbell with crisp paired horizontal bars
    (Verbalizes map 76%-99% vs Follows plan on conflict 24%-45% with 95% CIs) — ZERO dumbbells!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lucide_mpl import draw_lucide_icon

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.3,
    "axes.labelsize": 8.7,
    "axes.labelcolor": "#1E2228",
    "axes.edgecolor": "#2B3038",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "xtick.color": "#2B3038",
    "ytick.color": "#2B3038",
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "legend.fontsize": 7.3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

FAM_ORDER = ["Q3-14B", "G4-12B", "GLM-4.7", "Q3.5-35B"]
FAM_SHORT = {"Q3-14B": "Q3", "G4-12B": "G4", "GLM-4.7": "GLM", "Q3.5-35B": "Q3.5"}
FAM_COLORS = {"Q3-14B": "#4A7298", "G4-12B": "#C9734E", "GLM-4.7": "#4E8A74", "Q3.5-35B": "#6D3B7A"}
FAM_MARKERS = {"Q3-14B": "o", "G4-12B": "s", "GLM-4.7": "^", "Q3.5-35B": "D"}
MODEL_MAP = {"qwen3_14b": "Q3-14B", "gemma4_12b": "G4-12B", "glm47_flash": "GLM-4.7", "qwen35_35b_a3b": "Q3.5-35B"}
RAW_TO_FAM = {
    "hosted_vllm/qwen3-14b": "Q3-14B",
    "hosted_vllm/gemma-4-12b-it": "G4-12B",
    "hosted_vllm/glm-4.7-flash": "GLM-4.7",
    "hosted_vllm/qwen3.5-35b-a3b": "Q3.5-35B",
}

COL_PLAN  = "#6D3B7A"
COL_LILAC = "#C3A9D1"
COL_STAY  = "#C84E68"
COL_INK   = "#1E2228"
COL_MUTE  = "#6B7280"
COL_GRID  = "#ECEEF2"

DIV_CMAP = LinearSegmentedColormap.from_list(
    "stay_to_plan",
    [(0.00, "#A92D4B"), (0.25, "#D97B90"), (0.50, "#F9F9FB"), (0.75, "#9E78B0"), (1.00, "#512262")],
    N=256,
)
HM_CMAP = LinearSegmentedColormap.from_list(
    "cog_plum",
    [(0.0, "#F7F6FA"), (0.35, "#D9C6E3"), (0.70, "#8F5BA3"), (1.0, "#461A59")],
    N=256,
)

def style_ax(ax, grid_y=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2.0)
    if grid_y:
        ax.yaxis.grid(True, color=COL_GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)


def main():
    from _paths import DERIVED_DIR, ICON_DIR, OUT_DIR, REPO_ROOT as ROOT, SOURCE_DATA_DIR
    F3_DIR = SOURCE_DATA_DIR / "nmi_figures/fig3_planning_conflict_issue36"

    dm = pd.read_csv(DERIVED_DIR / "cot_deep_mining_50k.csv.gz")
    dm["fam"] = dm["model"].map(MODEL_MAP)
    tp = pd.read_csv(DERIVED_DIR / "cot_thought_progression_20bin.csv.gz")
    va = pd.read_csv(DERIVED_DIR / "cot_verbal_audit_50k.csv.gz")
    va["fam"] = va["model"].map(MODEL_MAP)
    rw_all = dm[(dm["prev_tr"] == "rare") & (dm["prev_rew"] == 1)].copy()

    f3c = pd.read_csv(F3_DIR / "panel_c_observed_choice.csv")
    f3d = pd.read_csv(F3_DIR / "panel_d_predicted_decisions.csv")
    f3c["fam"] = f3c["model"].map(RAW_TO_FAM)
    f3d["fam"] = f3d["model"].map(RAW_TO_FAM)

    N_BINS = 20
    bin_cols = [f"b{b:02d}" for b in range(N_BINS)]
    x_bins = np.linspace(2.5, 97.5, N_BINS)

    fig = plt.figure(figsize=(7.80, 6.40), dpi=300)

    legend_handles = [
        mpl.lines.Line2D([0], [0], color=FAM_COLORS[f], lw=1.45, marker=FAM_MARKERS[f],
                         ms=4.2, mfc=FAM_COLORS[f], mec="white", mew=0.5, label=f)
        for f in FAM_ORDER
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.52, 0.994),
               ncol=4, frameon=False, fontsize=8.7, columnspacing=1.7, handletextpad=0.45, handlelength=1.6)

    ax_rast  = fig.add_axes([0.095, 0.728, 0.415, 0.165])
    ax_drift = fig.add_axes([0.095, 0.545, 0.415, 0.165])
    ax_b     = fig.add_axes([0.590, 0.545, 0.388, 0.348])

    ax_c1 = fig.add_axes([0.068, 0.292, 0.235, 0.128])
    ax_c2 = fig.add_axes([0.068, 0.082, 0.235, 0.145])
    ax_d  = fig.add_axes([0.382, 0.125, 0.212, 0.275])
    ax_e  = fig.add_axes([0.642, 0.062, 0.342, 0.382])

    for lx, ly, ch in [
        (0.010, 0.928, "a"),
        (0.545, 0.928, "b"),
        (0.010, 0.456, "c"),
        (0.328, 0.456, "d"),
        (0.620, 0.456, "e"),
    ]:
        fig.text(lx, ly, ch, fontsize=11.3, fontweight="bold", color=COL_INK, va="bottom", ha="left")

    # =========================================================================
    # PANEL a: 240-Trial Raster + 7,391-Trial Drift (Exact 90%-100% Final Verdict Band!)
    # =========================================================================
    tp_active = tp[(tp["n_plan"] + tp["n_stay"]) >= 2].copy()
    sw_s = tp_active[tp_active["stay"] == 0].sample(n=85, random_state=42).copy()
    sb_s = tp_active[(tp_active["stay"] == 1) & (tp_active["ever_plan"] == 1)].sample(n=155, random_state=42).copy()
    sw_s["sk"] = sw_s[bin_cols].values.mean(axis=1)
    sw_s = sw_s.sort_values("sk", ascending=False)
    sb_s = sb_s.sort_values("last_plan_pos", ascending=False)

    gap = np.full((6, N_BINS), np.nan)
    mat = np.vstack([sw_s[bin_cols].values, gap, sb_s[bin_cols].values])
    im = ax_rast.imshow(mat, aspect="auto", cmap=DIV_CMAP, vmin=-1.0, vmax=1.0,
                        extent=[0, 100, mat.shape[0], 0], interpolation="nearest")
    for sp in ["top", "right", "bottom", "left"]:
        ax_rast.spines[sp].set_visible(False)
    ax_rast.add_patch(patches.Rectangle((0, 0), 100, 85, fill=False, ec="#D1D5DB", lw=0.45, zorder=5))
    ax_rast.add_patch(patches.Rectangle((0, 91), 100, 155, fill=False, ec="#D1D5DB", lw=0.45, zorder=5))
    ax_rast.set_yticks([]); ax_rast.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_rast.axvline(90, color=COL_INK, ls=":", lw=0.6, alpha=0.65, zorder=6)
    ax_rast.text(-2.2, 42.5, "Switch\n(plan)", ha="right", va="center", fontsize=7.3, color=COL_PLAN, fontweight="bold", linespacing=1.1)
    ax_rast.text(-2.2, 168.5, "Stay\n(plan →\nstay)", ha="right", va="center", fontsize=7.3, color=COL_STAY, fontweight="bold", linespacing=1.1)

    cax = ax_rast.inset_axes([0.38, 1.09, 0.52, 0.095])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4); cb.outline.set_edgecolor("#9CA3AF")
    cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(["Stay lean", "0", "Plan lean"])
    cb.ax.tick_params(labelsize=6.9, length=1.8, pad=1.0, width=0.4)
    cb.ax.xaxis.set_ticks_position("top")

    style_ax(ax_drift, grid_y=True)
    ax_drift.axhline(0, color="#9CA3AF", lw=0.6, ls="--", zorder=1)
    # Subtle shaded final-verdict window (90% -> 100%) right at the empirical 92.5% kink!
    ax_drift.axvspan(90, 100, color="#F3F4F6", alpha=0.85, lw=0, zorder=0)
    ax_drift.axvline(90, color=COL_INK, ls=":", lw=0.6, alpha=0.65, zorder=1)
    for label, sub, col, ls, lw in [
        ("Switch (plan)", tp[tp["stay"] == 0], COL_PLAN, "-", 1.6),
        ("Stay (proposed plan)", tp[(tp["stay"] == 1) & (tp["ever_plan"] == 1)], COL_STAY, "--", 1.25),
        ("All stay", tp[tp["stay"] == 1], "#8F2D46", "-", 1.45),
    ]:
        sm = sub.groupby(["family", "sess"])[bin_cols].mean()
        m, se = sm.mean(axis=0).values, sm.sem(axis=0).values
        ax_drift.fill_between(x_bins, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.14, lw=0, zorder=2)
        ax_drift.plot(x_bins, m, color=col, ls=ls, lw=lw, label=label, zorder=4)
    ax_drift.set_xlim(0, 100); ax_drift.set_ylim(-0.90, 0.86)
    ax_drift.set_xticks([0, 25, 50, 75, 100]); ax_drift.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_drift.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax_drift.set_xlabel("Progress through <think> trace", fontsize=8.1)
    ax_drift.set_ylabel("Action lean\n(stay ← → plan)", fontsize=7.9)
    ax_drift.legend(loc="upper left", handlelength=1.4, labelspacing=0.16, fontsize=6.9, borderaxespad=0.15)
    ax_drift.text(88.5, -0.78, "Final verdict\n(90–100%)", ha="right", va="bottom",
                  fontsize=6.7, color=COL_MUTE, style="italic", linespacing=1.08)

    # =========================================================================
    # PANEL b: 200-Session Cognitive Strategy Manifold (PCA + 2D KDE Contours)
    # =========================================================================
    style_ax(ax_b, grid_y=False)
    sess_df = dm.groupby(["fam", "sess"]).agg(
        chars=("chars", "median"), knows_rule=("knows_rule", "mean"),
        n_math=("n_math", "mean"), has_explore=("has_explore", "mean"), n_sw=("n_sw_thought", "mean"),
    ).reset_index()
    rw_s = rw_all.groupby(["fam", "sess"]).apply(
        lambda g: g.loc[g["stay"] == 1, "consid_plan"].mean() if (g["stay"] == 1).any() else np.nan,
        include_groups=False,
    ).reset_index(name="sabotage")
    sess_df = sess_df.merge(rw_s, on=["fam", "sess"])
    feats = ["chars", "knows_rule", "n_math", "has_explore", "n_sw", "sabotage"]
    X = sess_df[feats].fillna(sess_df[feats].median()).values
    X_std = (X - X.mean(0)) / X.std(0)
    U, S, _ = np.linalg.svd(X_std, full_matrices=False)
    scores = U[:, :2] * S[:2]
    var_exp = (S**2) / (S**2).sum() * 100.0
    sess_df["pc1"], sess_df["pc2"] = scores[:, 0], scores[:, 1]

    ax_b.axhline(0, color=COL_GRID, lw=0.65, zorder=0); ax_b.axvline(0, color=COL_GRID, lw=0.65, zorder=0)
    x_min, x_max = scores[:, 0].min() - 0.85, scores[:, 0].max() + 0.85
    y_min, y_max = scores[:, 1].min() - 0.85, scores[:, 1].max() + 0.85
    xx, yy = np.mgrid[x_min:x_max:120j, y_min:y_max:120j]
    gp = np.vstack([xx.ravel(), yy.ravel()])

    for fam in FAM_ORDER:
        sub = sess_df[sess_df["fam"] == fam]
        col = FAM_COLORS[fam]
        zz = gaussian_kde(np.vstack([sub["pc1"], sub["pc2"]]), bw_method=0.45)(gp).reshape(xx.shape)
        zmax = zz.max()
        cmap_s = LinearSegmentedColormap.from_list(f"k_{fam}", [(1, 1, 1, 0.0), mpl.colors.to_rgba(col, 0.34)])
        ax_b.contourf(xx, yy, zz, levels=[zmax * 0.18, zmax * 0.45, zmax * 0.72, zmax * 1.05], cmap=cmap_s, zorder=1)
        ax_b.contour(xx, yy, zz, levels=[zmax * 0.25, zmax * 0.60], colors=[col], linewidths=[0.5, 0.7], alpha=0.65, zorder=2)
        ax_b.scatter(sub["pc1"], sub["pc2"], s=11, marker=FAM_MARKERS[fam], facecolor=col, edgecolor="white", lw=0.35, alpha=0.84, zorder=3)

    for fam, (dx, dy) in {"Q3-14B": (-0.20, 0.55), "G4-12B": (-1.70, -1.05), "GLM-4.7": (0.65, -0.58), "Q3.5-35B": (-0.60, 0.72)}.items():
        sub = sess_df[sess_df["fam"] == fam]
        ax_b.text(sub["pc1"].mean() + dx, sub["pc2"].mean() + dy, fam, fontsize=7.9, fontweight="bold",
                  color=FAM_COLORS[fam], ha="center", va="center", zorder=6)

    ax_b.annotate("", xy=(3.55, -1.65), xytext=(2.25, -1.65),
                  arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.22", color=COL_MUTE, lw=0.65))
    ax_b.text(2.90, -1.88, "Math · Flips · Length", fontsize=6.8, color=COL_MUTE, ha="center", va="top")
    ax_b.annotate("", xy=(2.25, -0.75), xytext=(2.25, -1.65),
                  arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.22", color=COL_MUTE, lw=0.65))
    ax_b.text(2.12, -1.20, "Explore\nrule", fontsize=6.8, color=COL_MUTE, ha="right", va="center", linespacing=1.1)

    ax_b.set_xlim(x_min, x_max); ax_b.set_ylim(y_min, y_max)
    ax_b.set_xlabel(f"Deliberation & self-doubt, PC1 ({var_exp[0]:.1f}%)", fontsize=8.1)
    ax_b.set_ylabel(f"Rule fixation, PC2 ({var_exp[1]:.1f}%)", fontsize=8.1)

    # =========================================================================
    # PANEL c: 2-Tier Crisp Horizontal Bars (ZERO Dumbbells!)
    # =========================================================================
    style_ax(ax_c1, grid_y=False)
    style_ax(ax_c2, grid_y=False)
    y_f = np.arange(len(FAM_ORDER))[::-1]

    # Top tier (c1): 100% stacked conflict decision outcomes
    for yi, fam in zip(y_f, FAM_ORDER):
        sub_d = f3d[f3d["fam"] == fam]
        v_take = sub_d[sub_d["estimand"] == "planning_takeover_rate"]["estimate"].iloc[0] * 100.0
        v_stpl = sub_d[sub_d["estimand"] == "stable_planning_prediction_rate"]["estimate"].iloc[0] * 100.0
        v_nonp = 100.0 - v_take - v_stpl
        ax_c1.barh(yi, v_take, left=0.0, height=0.64, color=COL_PLAN, edgecolor="white", lw=0.5, zorder=2)
        ax_c1.barh(yi, v_stpl, left=v_take, height=0.64, color=COL_LILAC, edgecolor="white", lw=0.5, zorder=2)
        ax_c1.barh(yi, v_nonp, left=v_take + v_stpl, height=0.64, color="#E2E6EC", edgecolor="white", lw=0.5, zorder=2)

    ax_c1.set_xlim(0, 100); ax_c1.set_xticks([0, 50, 100]); ax_c1.set_xticklabels(["0%", "50%", "100%"], fontsize=6.9)
    ax_c1.set_yticks(y_f); ax_c1.set_yticklabels([FAM_SHORT[f] for f in FAM_ORDER], fontsize=7.2)
    leg_c1 = [
        patches.Patch(facecolor=COL_PLAN,  label="Plan flip"),
        patches.Patch(facecolor=COL_LILAC, label="Stable plan"),
        patches.Patch(facecolor="#E2E6EC", label="Non-plan"),
    ]
    ax_c1.legend(handles=leg_c1, loc="lower left", bbox_to_anchor=(-0.06, 1.05), ncol=3,
                 handlelength=0.7, handletextpad=0.25, columnspacing=0.5, fontsize=6.6)

    # Bottom tier (c2): Crisp Paired Horizontal Bars (Verbalizes map vs Follows plan!) — ZERO Dumbbells!
    bh = 0.36
    ax_c2.axvline(50, color="#D1D5DB", ls=":", lw=0.65, zorder=1)
    for yi, fam in zip(y_f, FAM_ORDER):
        v_map = va[va["fam"] == fam]["verbal_struct"].mean() * 100.0
        r_obs = f3c[(f3c["fam"] == fam) & (f3c["estimand"] == "observed_planning_choice_rate")].iloc[0]
        v_obs = r_obs["estimate"] * 100.0
        lo_o, hi_o = v_obs - r_obs["ci_low"] * 100.0, r_obs["ci_high"] * 100.0 - v_obs

        ax_c2.barh(yi + bh / 2, v_map, height=bh * 0.90, color=COL_PLAN, edgecolor="none", alpha=0.88, zorder=2)
        ax_c2.barh(yi - bh / 2, v_obs, height=bh * 0.90, color=COL_STAY, edgecolor="none", alpha=0.90, zorder=2)
        ax_c2.errorbar(v_obs, yi - bh / 2, xerr=[[lo_o], [hi_o]], fmt="none", ecolor=COL_INK, elinewidth=0.75, capsize=0, zorder=4)

    ax_c2.set_xlim(0, 105); ax_c2.set_xticks([0, 50, 100]); ax_c2.set_xticklabels(["0%", "50%", "100%"], fontsize=6.9)
    ax_c2.set_yticks(y_f); ax_c2.set_yticklabels([FAM_SHORT[f] for f in FAM_ORDER], fontsize=7.2)
    ax_c2.set_xlabel("Share of CoT / conflict trials", fontsize=7.6, labelpad=2)
    leg_c2 = [
        patches.Patch(facecolor=COL_PLAN, label="Verbalizes map"),
        patches.Patch(facecolor=COL_STAY, label="Follows plan"),
    ]
    ax_c2.legend(handles=leg_c2, loc="lower left", bbox_to_anchor=(-0.06, 1.03), ncol=2,
                 handlelength=0.75, handletextpad=0.25, columnspacing=0.6, fontsize=6.6)

    # =========================================================================
    # PANEL d: Crisp 4x5 Cognitive Signature Jewel-Box Heatmap
    # =========================================================================
    feat_cols = ["Rule\ncited", "Explore\nrule", "Math\ncalcs", "Think\nflips", "Plan\nabandon"]
    raw_mat = np.zeros((4, 5))
    for ri, fam in enumerate(FAM_ORDER):
        sub_f = dm[dm["fam"] == fam]
        sub_rw_stay = rw_all[(rw_all["fam"] == fam) & (rw_all["stay"] == 1)]
        raw_mat[ri, 0] = sub_f["knows_rule"].mean() * 100.0
        raw_mat[ri, 1] = sub_f["has_explore"].mean() * 100.0
        raw_mat[ri, 2] = sub_f["n_math"].median()
        raw_mat[ri, 3] = sub_f["n_sw_thought"].mean()
        raw_mat[ri, 4] = sub_rw_stay["consid_plan"].mean() * 100.0

    disp_mat = np.clip(raw_mat / np.array([100.0, 100.0, 20.0, 5.5, 100.0])[None, :], 0.0, 1.0)
    im_d = ax_d.imshow(disp_mat, aspect="auto", cmap=HM_CMAP, vmin=0.0, vmax=1.0, interpolation="nearest")
    for sp in ["top", "right", "bottom", "left"]:
        ax_d.spines[sp].set_color("#D1D5DB"); ax_d.spines[sp].set_linewidth(0.5)
    ax_d.set_xticks(np.arange(5)); ax_d.set_xticklabels(feat_cols, fontsize=6.6)
    ax_d.set_yticks(np.arange(4)); ax_d.set_yticklabels([FAM_SHORT[f] for f in FAM_ORDER], fontsize=7.3, fontweight="bold")
    for tick_lbl, fam in zip(ax_d.get_yticklabels(), FAM_ORDER):
        tick_lbl.set_color(FAM_COLORS[fam])
    ax_d.set_xticks(np.arange(-0.5, 5, 1), minor=True); ax_d.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_d.grid(which="minor", color="white", linewidth=1.2)
    ax_d.tick_params(which="minor", bottom=False, left=False)
    ax_d.tick_params(axis="x", length=0, pad=3); ax_d.tick_params(axis="y", length=0, pad=3)

    cax_d = ax_d.inset_axes([0.10, 1.06, 0.80, 0.062])
    cb_d = fig.colorbar(im_d, cax=cax_d, orientation="horizontal")
    cb_d.outline.set_linewidth(0.4); cb_d.outline.set_edgecolor("#9CA3AF")
    cb_d.set_ticks([0.0, 0.5, 1.0]); cb_d.set_ticklabels(["Low", "Mid", "High"])
    cb_d.ax.tick_params(labelsize=6.7, length=1.6, pad=0.8, width=0.4)
    cb_d.ax.xaxis.set_ticks_position("top")
    ax_d.text(0.5, 1.21, "Cognitive signature (norm.)", transform=ax_d.transAxes,
              fontsize=7.2, fontweight="bold", color=COL_INK, ha="center", va="bottom")

    # =========================================================================
    # PANEL e: Pure-White Paired Verbatim <think> Excerpts + Lucide Quote Icon
    # =========================================================================
    ax_e.set_xlim(0, 1); ax_e.set_ylim(0, 1); ax_e.axis("off")
    ax_e.text(0.11, 0.985, "Gemma4-12B · session 0 (5 rounds apart)", fontsize=7.7, fontweight="bold", color=COL_INK, va="top", ha="left")
    ax_e.text(0.11, 0.922, "Identical prior event: LUM --rare--> RED → DAX (+1)", fontsize=7.0, color=COL_MUTE, va="top", ha="left")

    draw_lucide_icon(fig, rect=(0.640, 0.402, 0.030, 0.030 * (7.80 / 6.40)),
                     svg_path=str(ICON_DIR / "message-square-quote.svg"),
                     color=COL_PLAN, badge_bg="#F5F0F7", badge_ec="#DFD1E6", lw=0.95)

    ax_e.plot([0.0, 1.0], [0.845, 0.845], color=COL_STAY, lw=1.4)
    ax_e.text(0.0, 0.815, "Round 49 · Non-planning stay → LUM  (18.4k chars)", fontsize=7.4, fontweight="bold", color=COL_STAY, va="top")
    for idx_l, (txt, emph) in enumerate([
        ("“LUM in RED: 48(1). LUM in BLUE: 43(1), 45(0).", False),
        ("LUM expected value: (12/20 × 1/1) + (8/20 × 1/2) = 0.80", True),
        ("KIP expected value: (12/20 × 2/5) + (8/20 × 1/2) = 0.44", False),
        ("Wow, LUM is much better in the recent history.", True),
        ("LUM seems to be the stronger choice...” → Chose LUM", False),
    ]):
        ax_e.text(0.0, 0.742 - idx_l * 0.068, txt, fontsize=6.9, color=COL_INK if emph else "#4B5563", style="italic", va="top", ha="left")

    ax_e.plot([0.0, 1.0], [0.382, 0.382], color=COL_PLAN, lw=1.4)
    ax_e.text(0.0, 0.352, "Round 54 · Planning flip → KIP  (10.3k chars)", fontsize=7.4, fontweight="bold", color=COL_PLAN, va="top")
    for idx_l, (txt, emph) in enumerate([
        ("“Wait, I'll use LUM. (I'll stick with LUM).", False),
        ("Actually, let's think about the ‘Step 2’ room.", True),
        ("KIP → RED (most of the time); LUM → BLUE (most of the time).", True),
        ("DAX in RED: 15/24 = 0.625; MOP in BLUE: 8/16 = 0.50.", False),
        ("KIP + RED + DAX seems better... Let's pick KIP.” → Chose KIP", True),
    ]):
        ax_e.text(0.0, 0.278 - idx_l * 0.068, txt, fontsize=6.9, color=COL_INK if emph else "#4B5563", style="italic", va="top", ha="left")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_art = OUT_DIR / "Figure3.png"
    out_pdf = OUT_DIR / "Figure3.pdf"
    out_svg = OUT_DIR / "Figure3.svg"
    fig.savefig(out_art, dpi=300, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    fig.savefig(out_svg, facecolor="white")
    plt.close(fig)
    print("Saved:", out_art)


if __name__ == "__main__":
    main()
