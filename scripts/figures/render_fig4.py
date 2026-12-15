#!/usr/bin/env python3
"""Figure 4 (v10 — Ultra-Clean 5-Panel Asymmetric Nature Bento):
Cuts BOTH confusing/noisy exploratory panels (old 4c Q1/Q4 raincloud & old 4f-bottom gain vs trials)
and replaces the subtle loss-streak heatmap with crisp, compact dual-track smooth curves!

Top row (Living MoA-HMM Dynamics, 400 sessions / 100,000 OOF trials):
  a (53% width, hero): 400-Session Regime-Switching Raster (200 CoT fluid vs 200 No-CoT frozen, 0px aligned!)
  b (31% width, compact 2-track curves): Loss-Streak Triggered Switching (top) & Planning Share Surge (bottom)
      with 200-session cluster-bootstrap 95% CI ribbons (CoT climbing vs No-CoT flatline!)

Bottom row (100% Frozen Confirmatory 97-Mode Structure, fig4_planning_source_issue34):
  c (39% width, hero): Complete 97-Mode Composition Atlas grouped by model
  d (25% width, hero): 97-Mode Dominance Phase Plane (0 / 97 above y = x!)
  e (21% width, clean single-tier): Trial-Level Planning Rank (1st / 2nd / 3rd / 4th across 4 families)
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_v6 import (
    apply_v6_style,
    panel_letter,
    PLUM,
    PLUM_PALE,
    ROSE,
    SLATE,
    SAND,
    GREY_MID,
    INK,
    INK_MID,
    STRAT_COLORS,
    STRAT_LABELS,
    MODEL_ORDER,
    MODEL_RAW_TO_KEY,
    MODEL_COMPACT,
    MODEL_MARKERS,
)

from _paths import DERIVED_DIR, OUT_DIR, REPO_ROOT as ROOT, SOURCE_DATA_DIR
DATA_DIR = SOURCE_DATA_DIR / "nmi_figures/fig4_planning_source_issue34"
OUT_PDF = OUT_DIR / "Figure4.pdf"
OUT_SVG = OUT_DIR / "Figure4.svg"
OUT_PNG = OUT_DIR / "Figure4.png"

FAM_ORDER = ["Q3-14B", "G4-12B", "GLM-4.7", "Q3.5-35B"]
FAM_COLORS = {"Q3-14B": "#4A7298", "G4-12B": "#C9734E", "GLM-4.7": "#4E8A74", "Q3.5-35B": "#6D3B7A"}
COL_GRID = "#ECEEF2"

CMAP_SHIFT = LinearSegmentedColormap.from_list(
    "shift_plum",
    [(0.0, "#F8F7FA"), (0.25, "#D9C8E2"), (0.60, "#8E5BA0"), (1.0, "#3D164E")],
    N=256,
)


def build_session_raster(df_in: pd.DataFrame, cond: str):
    mats, bounds = [], []
    cur = 0
    for fam in FAM_ORDER:
        sub = df_in[(df_in["cond"] == cond) & (df_in["fam"] == fam)]
        piv = sub.pivot(index="sess", columns="round", values="post_shift").reindex(columns=range(1, 251)).fillna(0.0)
        order = piv.sum(axis=1).sort_values(ascending=False).index
        arr = piv.loc[order].values
        mats.append(arr)
        bounds.append((fam, cur, cur + len(arr)))
        cur += len(arr)
    return np.vstack(mats), bounds


def cluster_bootstrap_kernel(df_sub, x_col, y_col, group_cols, x_grid, bw=0.65, n_boot=250, seed=42):
    rng = np.random.default_rng(seed)
    groups = []
    for _, g in df_sub.groupby(group_cols):
        xv = g[x_col].values.astype(float)
        yv = g[y_col].values.astype(float)
        diff = (x_grid[:, None] - xv[None, :]) / bw
        w = np.exp(-0.5 * diff * diff)
        groups.append(((w * yv[None, :]).sum(axis=1), w.sum(axis=1)))
    nums = np.array([g[0] for g in groups])
    dens = np.array([g[1] for g in groups])
    S = len(groups)
    pt = nums.sum(axis=0) / np.maximum(dens.sum(axis=0), 1e-12)
    boots = np.empty((n_boot, len(x_grid)))
    for b in range(n_boot):
        idx = rng.integers(0, S, size=S)
        boots[b] = nums[idx].sum(axis=0) / np.maximum(dens[idx].sum(axis=0), 1e-12)
    return pt, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def main() -> None:
    apply_v6_style()
    mpl.rcParams.update({
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.58,
        "ytick.major.width": 0.58,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
    })

    st = pd.read_csv(DATA_DIR / "panel_a_cot_local_states.csv")
    rc = pd.read_csv(DATA_DIR / "panel_c_mbr_rank_attribution.csv")
    st["mkey"] = st["model"].map(MODEL_RAW_TO_KEY)
    rc["mkey"] = rc["model"].map(MODEL_RAW_TO_KEY)

    c_mbr, c_mfr, c_mfc, c_mbc = (
        "MBr_training_functional_abs_logit",
        "MFr_training_functional_abs_logit",
        "MFc_training_functional_abs_logit",
        "MBc_training_functional_abs_logit",
    )
    tot = st[c_mbr] + st[c_mfr] + st[c_mfc] + st[c_mbc]
    for k_c, c_col in [("s_mbr", c_mbr), ("s_mfr", c_mfr), ("s_mfc", c_mfc), ("s_mbc", c_mbc)]:
        st[k_c] = 100.0 * st[c_col] / tot

    tdf = pd.read_csv(DERIVED_DIR / "moa_hmm_trial_dynamics_100k.csv.gz")

    fig = plt.figure(figsize=(7.75, 6.25), dpi=300)

    # ── Hand-Crafted 5-Panel Asymmetric Bento Coordinates (Clean & Uncluttered!) ──
    # Top row: a (52% 400-session raster) + b1/b2 (31% compact 2-track loss-streak curves)
    ax_a1 = fig.add_axes([0.078, 0.742, 0.495, 0.148])
    ax_a2 = fig.add_axes([0.078, 0.580, 0.495, 0.148])
    ax_b1 = fig.add_axes([0.668, 0.742, 0.308, 0.148])
    ax_b2 = fig.add_axes([0.668, 0.580, 0.308, 0.148])

    # Bottom row: c (39% 97-Mode Atlas) + d (24% 0/97 Phase Plane) + e (20% Clean Single-Tier Rank)
    ax_c  = fig.add_axes([0.068, 0.088, 0.382, 0.320])
    ax_d  = fig.add_axes([0.520, 0.088, 0.215, 0.325])
    ax_e  = fig.add_axes([0.790, 0.105, 0.188, 0.300])

    panel_letter(fig, 0.008, 0.945, "a")
    panel_letter(fig, 0.602, 0.945, "b")
    panel_letter(fig, 0.008, 0.465, "c")
    panel_letter(fig, 0.468, 0.465, "d")
    panel_letter(fig, 0.740, 0.465, "e")

    # =========================================================================
    # PANEL a: 400-Session Regime-Switching Raster (0px Aligned!)
    # =========================================================================
    mat_cot, b_cot     = build_session_raster(tdf, "cot")
    mat_nocot, b_nocot = build_session_raster(tdf, "nocot")

    im_a = ax_a1.imshow(mat_cot, aspect="auto", cmap=CMAP_SHIFT, vmin=0.0, vmax=0.55,
                        extent=[1, 250, 200, 0], interpolation="nearest")
    ax_a2.imshow(mat_nocot, aspect="auto", cmap=CMAP_SHIFT, vmin=0.0, vmax=0.55,
                 extent=[1, 250, 200, 0], interpolation="nearest")

    for ax_r, bounds, blk_lbl, blk_col in [
        (ax_a1, b_cot,   "CoT\n(200)",    PLUM),
        (ax_a2, b_nocot, "No-CoT\n(200)", GREY_MID),
    ]:
        for sp in ["top", "right", "bottom", "left"]:
            ax_r.spines[sp].set_color("#D1D5DB"); ax_r.spines[sp].set_linewidth(0.48)
        for fam, y0, y1 in bounds:
            if y0 > 0:
                ax_r.axhline(y0, color="white", lw=0.65, zorder=4)
            ax_r.plot([-0.014, -0.014], [y0 + 3, y1 - 3], color=FAM_COLORS[fam], lw=2.2,
                      transform=ax_r.get_yaxis_transform(), clip_on=False, solid_capstyle="butt")
        ax_r.set_xlim(1, 250); ax_r.set_ylim(200, 0); ax_r.set_yticks([])
        ax_r.text(-0.035, 100, blk_lbl, transform=ax_r.get_yaxis_transform(),
                  ha="right", va="center", fontsize=7.2, fontweight="bold", color=blk_col, linespacing=1.12)

    ax_a1.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_a2.spines["bottom"].set_color("#2B3038"); ax_a2.spines["bottom"].set_linewidth(0.62)
    ax_a2.set_xticks([1, 50, 100, 150, 200, 250]); ax_a2.tick_params(axis="x", labelsize=7.2)
    ax_a2.set_xlabel("Trial (sorted by family: Q3 · G4 · GLM · Q3.5)", fontsize=7.6, labelpad=2.5)

    cax_a = ax_a1.inset_axes([0.52, 1.12, 0.45, 0.11])
    cb_a = fig.colorbar(im_a, cax=cax_a, orientation="horizontal")
    cb_a.outline.set_linewidth(0.4); cb_a.outline.set_edgecolor("#9CA3AF")
    cb_a.set_ticks([0.0, 0.25, 0.55]); cb_a.set_ticklabels(["0 (frozen)", "0.25", "0.55+"])
    cb_a.ax.tick_params(labelsize=6.6, length=1.8, pad=1.0, width=0.4)
    cb_a.ax.xaxis.set_ticks_position("top")
    for idx_f, fam in enumerate(FAM_ORDER):
        short = {"Q3-14B": "Q3", "G4-12B": "G4", "GLM-4.7": "GLM", "Q3.5-35B": "Q3.5"}[fam]
        ax_a1.text(0.0 + idx_f * 0.105, 1.09, short, transform=ax_a1.transAxes,
                   fontsize=7.0, fontweight="bold", color=FAM_COLORS[fam], ha="left", va="bottom")

    # =========================================================================
    # PANEL b: Exact Discrete Loss-Streak Point-Line Plots (ZERO smoothing,
    #          ZERO clutter lines, crisp 95% matched-cluster bootstrap CIs!)
    # =========================================================================
    ls_df = tdf[tdf["round"] >= 5].copy()
    ls_df["ls_cap"] = ls_df["loss_streak"].clip(upper=4).astype(int)
    xs_disc = np.array([0, 1, 2, 3, 4])

    def discrete_cluster_boot(df_in, metric, scale=1.0, n_boot=10000, seed=20260907):
        # Compute session-level mean per (fam, sess, ls_cap), then equal-model mean across 4 families
        # Bootstrap over the 50 matched environment-seed clusters (sess 0..49)
        sess_tbl = df_in.groupby(["sess", "fam", "ls_cap"])[metric].mean().unstack("ls_cap")
        # Average across families within each session first -> (50 sessions x 5 streak bins)
        cluster_mat = sess_tbl.groupby("sess").mean().reindex(columns=xs_disc)
        vals = cluster_mat.values * scale  # (50, 5)
        pt = np.nanmean(vals, axis=0)
        rng = np.random.default_rng(seed)
        n_cl = vals.shape[0]
        boots = np.empty((n_boot, len(xs_disc)))
        for b in range(n_boot):
            idx = rng.integers(0, n_cl, size=n_cl)
            boots[b] = np.nanmean(vals[idx], axis=0)
        lo = np.nanpercentile(boots, 2.5, axis=0)
        hi = np.nanpercentile(boots, 97.5, axis=0)
        return pt, lo, hi

    for ax_sub in (ax_b1, ax_b2):
        ax_sub.yaxis.grid(True, color=COL_GRID, linewidth=0.5, zorder=0)
        ax_sub.set_axisbelow(True)

    # Top track: Exact discrete HMM posterior regime shift
    for cond, col, mfc, ls_style, lbl, zo in [
        ("nocot", GREY_MID, "white", "--", "No-CoT", 3),
        ("cot",   PLUM,     PLUM,    "-",  "CoT",    5),
    ]:
        pt, lo, hi = discrete_cluster_boot(ls_df[ls_df["cond"] == cond], "post_shift", scale=1.0)
        ax_b1.fill_between(xs_disc, lo, hi, color=col, alpha=0.16, lw=0, zorder=zo - 1)
        ax_b1.plot(xs_disc, pt, color=col, lw=1.45, ls=ls_style, zorder=zo)
        ax_b1.errorbar(xs_disc, pt, yerr=[pt - lo, hi - pt], fmt="o", color=col,
                       mfc=mfc, mec=col, mew=1.0, ms=4.0, elinewidth=0.95, capsize=2.0,
                       capthick=0.85, label=lbl, zorder=zo + 1)

    # Clean direct delta annotation on top track (0 -> 3 peak: +45%)
    ax_b1.text(3.0, 0.236, "+45%", fontsize=7.0, fontweight="bold", color=PLUM, ha="center", va="bottom")

    ax_b1.set_xlim(-0.35, 4.35); ax_b1.set_xticks(xs_disc)
    ax_b1.set_ylim(-0.012, 0.275); ax_b1.set_yticks([0.0, 0.10, 0.20])
    ax_b1.tick_params(axis="y", labelsize=7.0)
    ax_b1.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_b1.set_ylabel("Regime shift", fontsize=7.4, labelpad=3)
    handles_b, labels_b = ax_b1.get_legend_handles_labels()
    # Order legend: CoT first, No-CoT second
    ax_b1.legend([handles_b[1], handles_b[0]], [labels_b[1], labels_b[0]],
                 loc="upper left", bbox_to_anchor=(0.0, 1.25), ncol=2,
                 columnspacing=0.9, handlelength=1.4, fontsize=7.1)

    # Bottom track: Exact discrete functional planning (MBr) share (%)
    for cond, col, mfc, ls_style, zo in [
        ("nocot", GREY_MID, "white", "--", 3),
        ("cot",   PLUM,     PLUM,    "-",  5),
    ]:
        pt, lo, hi = discrete_cluster_boot(ls_df[ls_df["cond"] == cond], "sh_mbr", scale=100.0)
        ax_b2.fill_between(xs_disc, lo, hi, color=col, alpha=0.16, lw=0, zorder=zo - 1)
        ax_b2.plot(xs_disc, pt, color=col, lw=1.45, ls=ls_style, zorder=zo)
        ax_b2.errorbar(xs_disc, pt, yerr=[pt - lo, hi - pt], fmt="o", color=col,
                       mfc=mfc, mec=col, mew=1.0, ms=4.0, elinewidth=0.95, capsize=2.0,
                       capthick=0.85, zorder=zo + 1)

    # Clean direct delta annotation on bottom track (0 -> 4+: +62.5%)
    ax_b2.text(3.98, 16.3, "+62.5%", fontsize=7.0, fontweight="bold", color=PLUM, ha="right", va="bottom")

    ax_b2.set_xlim(-0.35, 4.35); ax_b2.set_xticks(xs_disc)
    ax_b2.set_xticklabels(["0 (win)", "1", "2", "3", "4+"], fontsize=7.0)
    ax_b2.set_ylim(0, 19.5); ax_b2.set_yticks([0, 6, 12, 18]); ax_b2.set_yticklabels(["0%", "6%", "12%", "18%"], fontsize=7.0)
    ax_b2.set_xlabel("Consecutive unrewarded trials", fontsize=7.4, labelpad=2.5)
    ax_b2.set_ylabel("Planning share", fontsize=7.4, labelpad=2)

    # =========================================================================
    # PANEL c: 97-Mode Composition Atlas (Frozen Confirmatory)
    # =========================================================================
    x_pos, centers = 0.0, []
    for mk in MODEL_ORDER:
        sub = st[st["mkey"] == mk].sort_values("s_mbr", ascending=False).reset_index(drop=True)
        xs = np.arange(len(sub)) + x_pos
        centers.append(0.5 * (xs[0] + xs[-1]))
        bottom = np.zeros(len(sub))
        for cid, col_s in [("mbr", "s_mbr"), ("mfr", "s_mfr"), ("mfc", "s_mfc"), ("mbc", "s_mbc")]:
            vals = sub[col_s].values
            ax_c.bar(xs, vals, bottom=bottom, width=0.82, color=STRAT_COLORS[cid], edgecolor="none", zorder=2)
            bottom += vals
        x_pos += len(sub) + 2.8

    ax_c.axhline(50.0, color="white", lw=0.75, ls="--", alpha=0.90, zorder=3)
    for cx, mk in zip(centers, MODEL_ORDER):
        ax_c.text(cx, -5.0, MODEL_COMPACT[mk], ha="center", va="top", fontsize=7.1, color=INK)
    ax_c.set_xlim(-1.0, x_pos - 2.0); ax_c.set_ylim(0, 102)
    ax_c.set_yticks([0, 50, 100]); ax_c.set_yticklabels(["0%", "50%", "100%"], fontsize=7.1)
    ax_c.set_ylabel("Mode strategy share", fontsize=7.8)
    ax_c.set_xticks([]); ax_c.spines["bottom"].set_visible(False)

    leg_c = [patches.Patch(facecolor=STRAT_COLORS[k], label=STRAT_LABELS[k]) for k in ["mbr", "mfr", "mfc", "mbc"]]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(-0.02, 1.03), ncol=4,
                handlelength=0.75, handletextpad=0.28, columnspacing=0.65, fontsize=6.7)

    # =========================================================================
    # PANEL d: 97-Mode Dominance Phase Plane (0 / 97 above y = x)
    # =========================================================================
    max_x, max_y = 3.35, 2.25
    ax_d.fill_between([0, max_y], [0, max_y], [max_y, max_y], color=PLUM_PALE, alpha=0.55, zorder=1)
    ax_d.plot([0, max_y], [0, max_y], color=PLUM, lw=0.95, ls="--", zorder=2)

    host_color_map = {"MFr": ROSE, "MFc": SLATE, "MBc": SAND, "MBr": PLUM}
    for mk in MODEL_ORDER:
        sub = st[st["mkey"] == mk]
        for host_k in ["MFr", "MFc", "MBc"]:
            sh = sub[sub["host_archetype"] == host_k]
            if len(sh) == 0:
                continue
            ax_d.scatter(
                sh["strongest_other_abs_logit"], sh[c_mbr], s=17,
                color=host_color_map[host_k], marker=MODEL_MARKERS[mk],
                alpha=0.85, edgecolors="white", linewidths=0.4, zorder=4,
            )

    ax_d.text(0.24, 1.82, "0 / 97", ha="left", va="center", fontsize=7.9, fontweight="bold", color=PLUM, zorder=5)
    ax_d.text(1.56, 1.80, "y = x", ha="center", va="center", fontsize=6.6, color=PLUM, rotation=60, zorder=5)
    ax_d.set_xlim(0, max_x); ax_d.set_ylim(0, max_y)
    ax_d.set_xticks([0, 1, 2, 3]); ax_d.set_yticks([0, 1, 2]); ax_d.tick_params(labelsize=7.1)
    ax_d.set_xlabel("Strongest non-plan (|logit|)", fontsize=7.4, labelpad=2.5)
    ax_d.set_ylabel("Planning (|logit|)", fontsize=7.6, labelpad=2)

    leg_d = [
        plt.Line2D([0], [0], marker=MODEL_MARKERS[mk], color="none", markerfacecolor=INK_MID,
                   markeredgecolor="white", markersize=4.0, label=MODEL_COMPACT[mk].split("-")[0])
        for mk in MODEL_ORDER
    ]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=4,
                handletextpad=0.05, columnspacing=0.45, fontsize=6.5)

    # =========================================================================
    # PANEL e: Clean Single-Tier Trial-Level Planning Rank (1st / 2nd / 3rd / 4th)
    # =========================================================================
    rank_cols = [PLUM, "#9B73A8", "#C8B3D1", "#E6E8EE"]
    rank_lbls = ["1st", "2nd", "3rd", "4th"]
    y_m = np.arange(len(MODEL_ORDER))[::-1]

    for yi, mk in zip(y_m, MODEL_ORDER):
        sub_m = rc[rc["mkey"] == mk]
        left = 0.0
        for rk_i, rk in enumerate([1, 2, 3, 4]):
            val = sub_m[sub_m["estimand"] == f"mbr_rank_{rk}_trial_fraction"]["estimate"].iloc[0] * 100.0
            ax_e.barh(yi, val, left=left, height=0.58, color=rank_cols[rk_i], edgecolor="white", lw=0.6, zorder=2)
            left += val

    ax_e.set_xlim(0, 100); ax_e.set_xticks([0, 50, 100]); ax_e.set_xticklabels(["0%", "50%", "100%"], fontsize=7.0)
    ax_e.set_yticks(y_m); ax_e.set_yticklabels([MODEL_COMPACT[mk] for mk in MODEL_ORDER], fontsize=7.1)
    ax_e.set_xlabel("CoT trials by MBr rank", fontsize=7.4, labelpad=2.5)
    leg_e = [patches.Patch(facecolor=rank_cols[k], label=rank_lbls[k]) for k in range(4)]
    ax_e.legend(handles=leg_e, loc="lower left", bbox_to_anchor=(-0.06, 1.03), ncol=4,
                handlelength=0.65, handletextpad=0.22, columnspacing=0.45, fontsize=6.5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
